import json
import os
import math
import re
from pathlib import Path
from datetime import datetime
import gradio as gr
from openai import OpenAI
from sentence_transformers import CrossEncoder

# ==========================================
# 1. 로컬 AI 인프라 및 경로 설정
# ==========================================
BASE_DIR = Path(__file__).resolve().parent.parent.parent
EMBEDDED_JSON = BASE_DIR / "guide_step5_embedded_chunk.json"
QA_CACHE_JSON = BASE_DIR / "qa_cache.json"
OVERLAY_KB_JSON = BASE_DIR / "overlay_kb.json"

TOP_K = 5
QA_SIM_THRESHOLD = 0.88
OVERLAY_SIM_THRESHOLD = 0.88

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)

print("🔋 [System] 8번 탭 로컬 Ko-Reranker 모델 구동 중...")
reranker = CrossEncoder("Dongjin-kr/ko-reranker")


# ==========================================
# 2. 핵심 백엔드 비즈니스 로직
# ==========================================
def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b) if (norm_a * norm_b) > 0 else 0.0


def normalize_question(q: str):
    q = q.strip().lower()
    q = re.sub(r'[^\w\s가-힣]', '', q)
    q = re.sub(r'\s+', ' ', q)
    return q.strip()


def embed_query(text: str):
    res = client.embeddings.create(
        model="bge-m3",
        input=text
    )
    return res.data[0].embedding


def load_json(path, default):
    if not os.path.exists(path):
        return default
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def clear_json_file(path):
    save_json(path, [])
    return {"file": str(path), "cleared_at": datetime.now().isoformat()}


def search_chunks(query: str):
    chunks = load_json(EMBEDDED_JSON, [])
    if not chunks: return []
    q_emb = embed_query(normalize_question(query))

    scored = []
    for chunk in chunks:
        score = cosine_similarity(q_emb, chunk["embedding"])
        scored.append((score, chunk))
    scored.sort(key=lambda x: x[0], reverse=True)
    top_15_chunks = scored[:15]

    if not top_15_chunks: return []

    cross_input = [[query, c[1]["content"]] for c in top_15_chunks]
    rerank_scores = reranker.predict(cross_input)
    
    reranked = []
    for i, score in enumerate(rerank_scores):
        reranked.append((float(score), top_15_chunks[i][1]))
    reranked.sort(key=lambda x: x[0], reverse=True)
    
    return reranked[:3]


def build_context(chunks):
    return "\n".join(
        f"{i}.\n제목: {c['title']}\n유형: {c['type']}\n내용:\n{c['content']}\n"
        for i, (_, c) in enumerate(chunks, 1)
    )


def generate_answer(query: str, context: str):
    res = client.chat.completions.create(
        model="llama3",
        messages=[
            {
                "role": "system",
                "content": (
                    "당신은 제공된 문서를 바탕으로 사용자의 질문에 답변하는 전문 AI 도우미입니다.\n"
                    "아래의 [지시사항]을 엄격하게 준수하여 답변하세요.\n\n"
                    "### 지시사항:\n"
                    "1. 반드시 제공된 [문서 컨텍스트]에 있는 정보만 사용하여 답변하세요.\n"
                    "2. 컨텍스트에 질문과 관련된 정보가 아예 없다면, 오직 \"제공된 문서에서는 해당 내용을 찾을 수 없습니다.\" 라고 단 한 번만 말하고 답변을 종료하세요.\n"
                    "3. 모든 대답은 반드시 한국어(Korean)로만 작성하세요."
                )
            },
            {
                "role": "user",
                "content": f"[문서 컨텍스트]\n{context}\n\n[질문]\n{query}"
            }
        ],
        temperature=0.1
    )
    return res.choices[0].message.content


def search_qa_cache(query: str):
    cache = load_json(QA_CACHE_JSON, [])
    if not cache: return None, 0.0
    q_emb = embed_query(normalize_question(query))
    best, best_score = None, 0.0
    for item in cache:
        score = cosine_similarity(q_emb, item["question_embedding"])
        if score > best_score:
            best, best_score = item, score
    if best_score >= QA_SIM_THRESHOLD:
        return best, best_score
    return None, best_score


def add_qa_cache(query: str, answer: str):
    cache = load_json(QA_CACHE_JSON, [])
    cache.append({
        "created_at": datetime.now().isoformat(),
        "question": query,
        "answer": answer,
        "question_embedding": embed_query(normalize_question(query))
    })
    save_json(QA_CACHE_JSON, cache)


def purge_qa_cache(question: str):
    cache = load_json(QA_CACHE_JSON, [])
    q_emb = embed_query(normalize_question(question))
    new_cache, removed = [], []
    for item in cache:
        if cosine_similarity(q_emb, item["question_embedding"]) >= QA_SIM_THRESHOLD:
            removed.append(item["question"])
        else:
            new_cache.append(item)
    save_json(QA_CACHE_JSON, new_cache)
    return removed


def search_overlay_kb(query: str):
    overlay = load_json(OVERLAY_KB_JSON, [])
    if not overlay: return None, 0.0
    q_emb = embed_query(normalize_question(query))
    best, best_score = None, 0.0
    for item in overlay:
        emb = item.get("question_embedding")
        if not emb:
            emb = embed_query(normalize_question(item["question"]))
            item["question_embedding"] = emb
        score = cosine_similarity(q_emb, emb)
        if score > best_score:
            best, best_score = item, score
    if best_score >= OVERLAY_SIM_THRESHOLD:
        save_json(OVERLAY_KB_JSON, overlay)
        return best, best_score
    return None, best_score


def make_trace(question, source, score, rag_titles):
    return {"question": question, "source": source, "score": round(score, 4), "rag_chunks": rag_titles}


# ==========================================
# 3. Gradio 인터페이스 제어 이벤트 로직 (딕셔너리 포맷 적용)
# ==========================================
def chat(query, chat_history, trace_history):
    if not query.strip():
        return chat_history, trace_history, ""

    overlay_item, overlay_score = search_overlay_kb(query)
    if overlay_item:
        chat_history.append({"role": "user", "content": query})
        chat_history.append({"role": "assistant", "content": overlay_item["answer"]})
        trace_history.append(make_trace(query, "overlay", overlay_score, []))
        return chat_history, trace_history, ""

    cache_item, cache_score = search_qa_cache(query)
    if cache_item:
        chat_history.append({"role": "user", "content": query})
        chat_history.append({"role": "assistant", "content": cache_item["answer"]})
        trace_history.append(make_trace(query, "qa_cache", cache_score, []))
        return chat_history, trace_history, ""

    chunks = search_chunks(query)
    context = build_context(chunks)
    answer = generate_answer(query, context)

    overlay_item, overlay_score = search_overlay_kb(query)
    if overlay_item is None:
        add_qa_cache(query, answer)

    chat_history.append({"role": "user", "content": query})
    chat_history.append({"role": "assistant", "content": answer})
    trace_history.append(make_trace(query, "llm", 0.0, [c[1]["title"] for c in chunks]))
    return chat_history, trace_history, ""


def select_chat(evt: gr.SelectData, chat_history):
    idx = evt.index
    if isinstance(idx, list) or isinstance(idx, tuple):
        idx = idx[0]
        
    item = chat_history[idx]

    if item["role"] == "assistant":
        question = chat_history[idx - 1]["content"]
        answer = item["content"]
    elif item["role"] == "user":
        question = item["content"]
        if idx + 1 < len(chat_history) and chat_history[idx + 1]["role"] == "assistant":
            answer = chat_history[idx + 1]["content"]
        else:
            return "", "", "", gr.update()
    else:
        return "", "", "", gr.update()

    return question, answer, answer, gr.update(value="수정")


def save_overlay(user, mode, q, edited_a, original_a):
    overlay = load_json(OVERLAY_KB_JSON, [])
    new_item = {
        "user": user,
        "created_at": datetime.now().isoformat(),
        "mode": mode,
        "question": q,
        "original_answer": None if mode == "새로 생성" else original_a,
        "answer": edited_a,
        "question_embedding": embed_query(normalize_question(q))
    }
    overlay.append(new_item)
    save_json(OVERLAY_KB_JSON, overlay)
    purge_qa_cache(q)

    return {k: v for k, v in new_item.items() if k != "question_embedding"}


def on_overlay_mode_change(mode):
    if mode == "수정":
        return gr.update(label="질문"), gr.update(label="수정 답변")
    return gr.update(label="새로운 정보", value=""), gr.update(label="답변", value="")


# ==========================================
# 4. 기존 MLOps 아키텍처 연동용 빌더 함수
# ==========================================
def build_tab8_assistant():
    with gr.TabItem("8. 지능형 가이드"):
        gr.Markdown("### 🤖 8. 지능형 MLOps 가이드 어시스턴트")
        gr.Markdown("플랫폼 사용법 및 결함 대처 매뉴얼을 로컬 RAG 보안 시스템을 통해 안전하게 검색하세요.")

        chat_state = gr.State([])
        trace_state = gr.State([])
        original_answer_state = gr.State("")

        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(label="💬 MLOps 대화창")
                query_box = gr.Textbox(label="질문 입력")
                send_btn = gr.Button("전송", variant="primary")

        gr.Markdown("---")
        gr.Markdown("### ✍️ 지식 오버레이 제어판 (Overlay Knowledge Base)")

        with gr.Row():
            with gr.Column(scale=2):
                user_box = gr.Textbox(label="수정 담당자", value="Orbit_Leader")
                overlay_mode = gr.Radio(["수정", "새로 생성"], value="수정", label="작업 유형")
                edit_q = gr.Textbox(label="질문")
                edit_a = gr.Textbox(label="수정 답변 내용", lines=5)
                save_btn = gr.Button("Overlay KB 반영", variant="secondary")
            
            with gr.Column(scale=2):
                with gr.Row():
                    clear_overlay_btn = gr.Button("🧹 오버레이 초기화")
                    clear_cache_btn = gr.Button("🧹 응답 캐시 초기화")
                trace_view = gr.JSON(label="🔍 3단계 파이프라인 매칭 결과 (Trace Log)")
                overlay_view = gr.JSON(label="📦 구조화 결과 데이터")

        send_btn.click(chat, [query_box, chat_state, trace_state], [chatbot, trace_view, query_box])
        query_box.submit(chat, [query_box, chat_state, trace_state], [chatbot, trace_view, query_box])
        
        chatbot.select(select_chat, [chat_state], [edit_q, edit_a, original_answer_state, overlay_mode])
        save_btn.click(save_overlay, [user_box, overlay_mode, edit_q, edit_a, original_answer_state], overlay_view)
        
        clear_overlay_btn.click(lambda: clear_json_file(OVERLAY_KB_JSON), outputs=trace_view)
        clear_cache_btn.click(lambda: clear_json_file(QA_CACHE_JSON), outputs=trace_view)
        
        overlay_mode.change(on_overlay_mode_change, inputs=overlay_mode, outputs=[edit_q, edit_a])