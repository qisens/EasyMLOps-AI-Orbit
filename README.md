최종결과보고서는 release 확인
---

# easyMLOps (Gradio-based MLOps Framework)

This repository provides the implementation of a Gradio-based MLOps framework
used in the accompanying paper. The system supports interactive dataset upload,
training monitoring, performance monitoring, and model comparison via a
web-based Gradio interface.

## Requirements
- Python 3.10+ recommended
- See requirements.txt for dependencies

## Installation
pip install -r requirements.txt

## Run (Local)
python app.py

Open your browser at:
http://127.0.0.1:7860

## Directory Structure
core/
- Core backend logic of the easyMLOps framework, including configuration handling,
  training orchestration, evaluation utilities, and file management.

ui/
- Gradio-based user interface components.
- Each submodule corresponds to a functional tab (dataset setup, training monitor,
  performance monitoring, labeling, and model comparison).

json/
- Custom JavaScript assets used to extend and control interactive behaviors
  of the Gradio interface.

tools/
- Utility scripts and helper modules for data processing, debugging,
  and auxiliary workflows.

workspace/datasets_for_labeling/
- User-uploaded datasets during runtime (not tracked in git)

workspace/base_model/
- Directory for YOLO .pt weights provided by the user (not tracked in git)

workspace/configs/
- Configuration examples (e.g., data.example.yaml)

examples/sample_project/
- Minimal example dataset for illustrating the expected data format and
  directory structure

## Weights and Datasets
Pretrained YOLO weights (.pt) and full datasets are not included in this
repository due to size and license considerations.

Please download the appropriate YOLO weights from Ultralytics and place them
under:
workspace/base_model/

Ultralytics YOLO documentation:
https://docs.ultralytics.com/models/yolov8/

## Sample Project Notice
The data provided in examples/sample_project/ is for demonstration purposes
only. It is not intended to reproduce the experimental results reported in the
paper.

Sample images are taken from the COCO dataset for demonstration purposes only.

## Live Demo (Optional)

A live demonstration of the system is available at the time of submission:
http://qisens.iptime.org:7863/

Note that the availability of the demo depends on the server status.

## License
This project is licensed under the MIT License.
변경된 코드 수정
1. app.py
diff+ from ui.tabs.tab8_assistant import build_tab8_assistant
  ...
+ build_tab8_assistant()
8번 탭을 import해서 메인 화면에 추가한 것이 전부입니다.
2. core/config.py
diff- YOLO_CLI = "/home/qisens/anaconda3/envs/gradio/bin/yolo"
+ YOLO_CLI = "yolo"
절대경로 하드코딩을 제거하고, 시스템 PATH에 등록된 yolo 명령어를 그대로 호출하도록 변경. 다른 서버/환경에서도 동작하게 만든 이식성 개선입니다.
3. ui/tabs/tab2_dataset.py (데이터셋 설정 탭)
추가된 것

import random
"데이터 자동 랜덤 분할(Smart Split)" UI 블록 신규 추가 (Train 비율 슬라이더 0~1, 0.8 기본값 + "랜덤 분할 적용" 버튼)
_apply_random_split(new_root, ratio) 함수: random.seed(42)로 고정 시드 셔플 후 비율대로 train/val 자동 배정, 결과를 체크박스 목록에 반영
주요 동작 지점에 gr.Warning() / gr.Info() 팝업 알림 추가 (분할 실패, 분할 성공, 폴더 생성 실패, 폴더 생성 성공)

삭제된 것 (기능 손실 — 중요)

_load_existing_stats() 함수와 그것을 호출하던 existing_dataset_dir.change(...) 이벤트가 통째로 사라졌습니다. UI상 "기존 데이터셋 통계" 표(existing_stats_df)는 그대로 남아있지만, 더 이상 어떤 이벤트도 이 표를 갱신하지 않습니다. 즉 화면엔 보이는데 항상 빈 상태로 고정됩니다.
_update_stats() 함수와 new_list_box.change(...) 이벤트도 사라졌습니다. 즉 사용자가 체크박스를 하나씩 수동으로 클릭해도 하단의 "Train/Val/Total" 통계와 "전체 선택/해제" 버튼 라벨이 더 이상 실시간으로 갱신되지 않습니다. (전체선택 버튼 클릭 or 새 랜덤분할 버튼 클릭 시에만 갱신됨)
"로컬 업로드 → datasets_for_labeling" 섹션 전체(파일 업로드 UI, _upload_to_labeling_root 함수, 버튼 이벤트)가 통째로 삭제되었습니다. upload_files_to_labeling_dataset import문은 남아있지만 더 이상 어디서도 호출되지 않는 죽은 import입니다.

동작이 바뀐 것

_create_out() 내부에서 기존 데이터셋을 복사할 때 제외하던 폴더명 집합이 {"cache", "__cache__", ".cache", "raw"} → {"cache", ".cache"}로 줄었습니다. 즉 이제 raw 폴더와 __cache__ 폴더도 최종 데이터셋에 함께 복사됩니다.

4. ui/tabs/tab3_train_monitor.py (학습 모니터링 탭)
추가된 것

import time
4개 슬라이더/넘버(imgsz, epochs, batch, lr0)에 권장값 안내용 info= 툴팁 추가
"시스템 VRAM 스캔 및 Batch 최적화" 버튼(btn_auto_batch) 신규 추가
auto_recommend_batch(imgsz) 함수: torch.cuda.mem_get_info()로 여유 VRAM을 읽어 imgsz 기준 1배치당 소모량을 추정(0.3GB@640 가정)하고, 안전마진 85%를 적용해 2의 거듭제곱(2~128) 중 권장 batch 산출. GPU가 없으면 8, 예외 발생시 16을 기본값으로 반환
_auto_sanitize_and_start(t, dy, mp, isz, ep, ba, lr0) 함수: 학습 시작 버튼을 누르면 먼저 time.sleep(1.5)로 업로드 파일이 디스크에 완전히 쓰여질 시간을 벌고, 그 다음 trainer.start_train(...)을 호출
sanitize_segmentation_labels() 함수에 방어 로직 대거 보강: data.yaml 미존재, YAML 파싱 결과가 None, 'path' 키 부재, 'train'/'val' 키 부재 각각에 대해 gr.Warning() 후 안전하게 종료하도록 try/except로 전체 래핑

비활성화된 것 (실질적으로 동작하지 않게 됨 — 중요)

기존 "데이터 label에 conf 포함여부 체크" 수동 버튼(btn_check_conf) 생성 자체가 주석 처리되어 화면에서 사라졌습니다.
그 버튼에 연결되어 있던 btn_check_conf.click(fn=sanitize_segmentation_labels, ...) 핸들러도 주석 처리됐습니다(같은 주석 블록이 코드에 중복으로 두 번 들어가 있는 것도 확인했습니다 — 정리가 덜 된 흔적으로 보입니다).
새로 만든 _auto_sanitize_and_start() 안에서도 실제 sanitize_segmentation_labels(dy) 호출 줄은 주석 처리되어 있고, # 자동 전처리 완료 로그만 출력합니다.

→ 결과적으로 라벨 txt에서 conf(신뢰도) 값을 제거해주는 sanitize 로직은, 수동 버튼 경로도 자동 경로도 모두 막혀 있어 현재 코드베이스 어디에서도 실제로 호출되지 않는 상태입니다. 함수 자체는 오히려 이번에 더 견고하게(예외처리 보강) 다시 작성됐는데, 정작 호출부가 모두 막혀 있는 점은 의도된 것인지 확인이 필요해 보입니다.
기타 코드 흔적

has_conf() 함수가 파일에 두 번 정의되어 있습니다. 첫 번째는 if len(parts) < 3: return False 한 줄만 있고 바로 # ... (이하 생략) 주석이 붙은 미완성 스텁이고, 곧이어 완전한 두 번째 정의가 다시 나옵니다. Python은 나중 정의가 덮어쓰므로 실행 자체엔 문제없지만, 명백한 정리 누락(편집 중 잘못 붙여넣은 흔적)입니다.

5. ui/tabs/tab7_inference.py (추론 탭)
추가된 것

import pandas as pd (requirements.txt에 이미 pandas가 있어 의존성 문제는 없습니다)
"추론 통계 리포트 내보내기" UI 섹션 (버튼 + 다운로드 파일 컴포넌트)
export_statistics_csv(state) 함수: 추론 결과 라벨(txt) 폴더를 순회하며 클래스별 탐지객체수/평균·최소·최대 신뢰도를 집계해 tab7_inference/reports/inference_stats_YYMMDD.csv로 저장
btn_export_csv.click(...) 이벤트 연결

동작이 바뀐 것

save_yolo_txt_from_res(): 기존엔 res.masks가 없으면(=Detection 모델 결과) 바로 빈 파일을 만들고 끝났는데, 이제는 res.masks 유무로 분기해서 Segmentation 모델은 기존처럼 폴리곤 좌표를, Detection 모델은 res.boxes.xywhn(중심좌표+너비높이)을 사용해 좌표를 저장하도록 확장됐습니다. 즉 이 탭이 이제 Detect/Segment 두 가지 모델 타입을 모두 지원합니다.

검증된 무변경 부분
viewer_move, on_prev/on_next, mark_bad/unmark_bad, save_bad_images, generate_json_from_img_txt, _refresh_model 등 나머지 모든 함수는 한 글자도 바뀌지 않았음을 줄 단위로 직접 대조해 확인했습니다.
(참고로 이번 변경과 무관하게, viewer_move()는 에러 경로에서 5개 값(state, None, None, "", "")을 반환하는데 이벤트의 outputs는 4개로 선언되어 있는 기존 코드의 잠재적 불일치가 있습니다 — 다만 이는 수정 전 버전부터 동일하게 존재하던 것으로, 이번 diff와는 무관합니다.)

6. 신규 파일 ui/tabs/tab8_assistant.py — "8. 지능형 가이드" 챗봇 탭
로컬 RAG(검색증강생성) 기반 어시스턴트를 처음부터 새로 구현한 파일입니다(315줄). 구조는 다음과 같습니다.
구성내용인프라Ollama(http://localhost:11434/v1)를 OpenAI 호환 클라이언트로 호출. 임베딩은 bge-m3, 답변 생성은 llama3 모델 사용재정렬Dongjin-kr/ko-reranker (CrossEncoder)로 1차 검색된 상위 15개 청크를 재정렬해 상위 3개만 컨텍스트로 사용답변 파이프라인① overlay_kb.json(사람이 직접 수정/등록한 답변, 유사도 ≥0.88) → ② qa_cache.json(과거 캐시된 답변, 유사도 ≥0.88) → ③ 둘 다 없으면 guide_step5_embedded_chunk.json에서 RAG 검색 후 LLM 생성시스템 프롬프트"컨텍스트에 없는 내용이면 정해진 문구만 답하고 답변 종료, 모든 답변은 한국어로" 같은 환각 방지 규칙 명시UI채팅창, 질문 입력창, "지식 오버레이 제어판"(담당자명/수정·신규 모드/질문/답변 입력 후 Overlay KB 반영), 오버레이·캐시 초기화 버튼, 매칭 단계를 보여주는 Trace Log JSON 뷰어부가 로직chatbot.select 이벤트로 과거 대화를 클릭하면 해당 질문/답변이 오버레이 수정 폼에 자동으로 채워짐. 오버레이에 답변을 반영하면 purge_qa_cache()로 관련 캐시 항목도 같이 제거(데이터 일관성 유지)
확인된 이슈

상단에서 from openai import OpenAI, from sentence_transformers import CrossEncoder를 모듈 최상단(import 시점)에서 바로 실행합니다. 그런데 requirements.txt를 직접 열어 확인한 결과 openai와 sentence-transformers 패키지가 등록되어 있지 않습니다. app.py가 무조건 tab8_assistant를 import하므로, 이 두 패키지가 설치되어 있지 않은 환경에서는 앱 전체가 시작 시점에 ImportError로 죽습니다. 보고서에 반드시 명시하시는 게 좋을 것 같습니다.
OVERLAY_KB_JSON(overlay_kb.json)을 코드에서 참조하지만, 이 zip 안에는 해당 파일이 존재하지 않습니다. 다만 load_json()이 "파일 없으면 빈 리스트 반환"하도록 짜여있어 크래시는 나지 않고, 사용자가 처음 "Overlay KB 반영"을 누르는 순간 새로 생성됩니다. (버그는 아니고 정상 동작이지만, 초기 상태 이해를 위해 적어둡니다.)

7. 신규 데이터 파일

guide_step5_embedded_chunk.json: 1~6번 탭 사용법을 FACT/STEP/NOTE/RESULT 타입으로 나눈 청크 44개 + 각 청크의 임베딩 벡터. 챗봇의 지식베이스 원본입니다.
qa_cache.json: 테스트 중 캐시된 Q&A 4건. 그중 하나는 "파클리탁셀 처리 후 삼중음성유방암 세포 생존율 분석법"이라는 플랫폼과 무관한 질문에 "제공된 문서에서는 해당 내용을 찾을 수 없습니다"라고 정상적으로 거절 응답한 사례가 들어있어, 환각 방지 프롬프트가 의도대로 동작함을 보여주는 테스트 흔적으로 보입니다.

llm
1. 실제 버그 수정 (가장 중요한 부분)
① cosine_similarity 0으로 나누기 방지
python# 초기 코드 — norm이 0이면 ZeroDivisionError 발생 가능
return dot / (norm_a * norm_b)

# tab8 — 가드 추가
return dot / (norm_a * norm_b) if (norm_a * norm_b) > 0 else 0.0
② select_chat의 인덱스 타입 처리
python# 초기 코드 — evt.index가 튜플/리스트로 올 경우 그대로 리스트 인덱스로 써서 TypeError 위험
idx = evt.index
item = chat_history[idx]

# tab8 — 튜플/리스트면 첫 값만 꺼내 쓰도록 방어 추가
idx = evt.index
if isinstance(idx, list) or isinstance(idx, tuple):
    idx = idx[0]
item = chat_history[idx]
Gradio의 Chatbot.select 이벤트가 버전에 따라 (row, col) 형태로 index를 줄 수 있는데, 초기 코드는 이를 처리하지 못하고 있었습니다.
③ select_chat의 반환 값 개수 불일치
초기 코드는 이벤트 바인딩에서 출력 4개([edit_q, edit_a, original_answer_state, overlay_mode])를 선언해놓고, 조건을 못 찾는 분기에서는 값을 3개만 반환했습니다.
python# 초기 코드 — 정상 경로는 4개 반환, 예외 경로는 3개만 반환 (불일치)
else:
    return "", "", gr.update()   # 3개
...
return question, answer, answer, gr.update(...)  # 4개

# tab8 — 모든 경로에서 4개로 통일
else:
    return "", "", "", gr.update()
초기 코드 그대로였다면, 시스템 메시지나 아직 답변이 안 달린 사용자 메시지를 클릭하는 순간 Gradio 출력 개수 불일치 에러가 났을 가능성이 큽니다.
2. 동작이 바뀐 부분
항목초기 코드tab8_assistant.py빈 질문 처리가드 없음 → 빈 문자열도 그대로 임베딩 API까지 호출됨chat() 맨 앞에 if not query.strip(): return ... 가드 추가search_chunks 순서청크가 비어있어도 일단 embed_query()부터 호출if not chunks: return []를 임베딩 호출보다 먼저 배치해 불필요한 호출 절약시스템 프롬프트 지시사항4개 항목: 컨텍스트만 사용 / "찾을 수 없음" 1회만 말하고 반복 금지 / 마크다운(글머리·굵게)으로 가독성 있게 정리 / 한국어만3개 항목으로 축소: "반복 금지" 문구 삭제, 마크다운 서식 지시 항목 통째로 삭제
세 번째 항목은 의도한 변경인지 확인이 필요해 보입니다 — 긴 답변을 글머리 기호로 정리하라는 지시가 빠졌기 때문에, 통합 후에는 답변이 평문 단락으로만 나올 가능성이 높습니다.
3. 제거된 코드

from dotenv import load_dotenv + load_dotenv() 호출 — .env 파일 로딩 자체가 빠졌습니다. 초기 코드가 .env로 어떤 값을 관리했는지(API 키 등 민감정보였다면 더더욱) 확인이 필요합니다. 현재 tab8 버전은 client = OpenAI(...) 값들이 코드에 하드코딩되어 있어 .env가 없어도 동작은 하지만, 환경별 설정 분리 기능은 사라진 셈입니다.
purge_overlay_kb() 함수 — 초기 코드에도 정의만 되어 있고 실제로 어디서도 호출되지 않던 죽은 코드였는데, tab8에서 완전히 삭제되어 정리됐습니다(기능 손실 아님).
strip_embedding() 별도 함수 — save_overlay() 안의 return문에 직접 인라인({k: v for k, v in new_item.items() if k != "question_embedding"})으로 합쳐졌습니다. 동작은 동일.
파일 최상단의 개발 메모("""overlay_kb_json 추가해서... 캐시나 overlay kb에서 유사성 좀 더 높일 수 있는 방법? (실제로 비슷한 질문인데 다르게 판단 하는 경우 있음)""") — 이 TODO 메모가 삭제됐는데, 메모가 지적한 문제(유사 질문을 다르게 판단하는 이슈) 자체는 해결되지 않았습니다. QA_SIM_THRESHOLD/OVERLAY_SIM_THRESHOLD 값(0.88)도 그대로고, 유사도 계산 방식도 그대로입니다. 즉 알려진 한계점이 메모만 사라진 채 미해결로 남아있는 상태입니다.

4. 경로 처리 변경
python# 초기 코드 — 프로젝트 루트에서 실행한다는 전제의 상대경로 문자열
EMBEDDED_JSON = "guide_step5_embedded_chunk.json"

# tab8 — 파일 위치 기준 절대경로
BASE_DIR = Path(__file__).resolve().parent.parent.parent
EMBEDDED_JSON = BASE_DIR / "guide_step5_embedded_chunk.json"
초기 코드는 단독 스크립트로 프로젝트 루트에 두고 실행하는 걸 전제로 한 상대경로였습니다. ui/tabs/ 폴더 안으로 들어가면서, 어디서 실행하든 항상 프로젝트 루트의 json 파일을 찾도록 __file__ 기준 3단계 상위 경로로 바꾼 것 — 통합 시 반드시 필요했던 수정입니다.

5. 구조적 변화
초기 코드는 with gr.Blocks(title="Test Bot") as demo: + demo.launch(server_port=7860)로 끝나는 독립 실행 스크립트였고, tab8은 def build_tab8_assistant(): with gr.TabItem("8. 지능형 가이드"):로 감싸 app.py가 다른 7개 탭과 함께 마운트하는 컴포넌트 함수로 바뀌었습니다. demo.launch() 호출은 당연히 제거됐습니다. RAG/캐시/오버레이 관련 함수들(cosine_similarity부터 on_overlay_mode_change까지)은 모듈 최상단에 그대로 남고, UI를 그리는 부분만 함수 안으로 들어간 형태입니다.
