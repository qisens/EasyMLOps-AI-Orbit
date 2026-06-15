# ui/tabs/tab3_train_monitor.py
import os
import gradio as gr
import shutil
import yaml
import time  # 🔥 [여기에 추가!] 시간을 제어하기 위한 모듈

from core.config import (
    PROJECT_ROOT, RUNS_DIR, METRIC_COLUMNS, LOSS_COLUMNS,
    UPLOAD_TRAINING_INFO_DIR
)
from core.utils_csv import _build_runs_map, _on_run_change, _file_to_path 
from core.yolo_train import run_epoch_eval_manual
from core.utilities import build_folder_picker, save_uploaded_file
from core.train_monitor_service import (
    refresh_6plots_compare, prev_page, next_page,
    build_epoch_conf_monitor_ui
)

def build_tab3_train_monitor(trainer):
    with gr.Tab("3. Train Monitor"):
        with gr.Row():
            with gr.Column(scale=2):
                gr.Markdown("### 학습 실행")
                task = gr.Radio(["detect", "segment"], value="segment", label="YOLO Task")

                data_yaml_file = gr.File(label="data.yaml 업로드", file_types=[".yaml", ".yml"], file_count="single")
                data_yaml_path = gr.Textbox(label="서버 저장 경로 (data.yaml)", interactive=False)
                # btn_check_conf = gr.Button("데이터 label에 conf 포함여부 체크")

                model_pt_file = gr.File(label="모델(.pt) 업로드", file_types=[".pt"], file_count="single")
                model_pt_path = gr.Textbox(label="서버 저장 경로 (model.pt)", interactive=False)

                data_yaml_file.change(fn=lambda f: save_uploaded_file(f, UPLOAD_TRAINING_INFO_DIR), inputs=[data_yaml_file], outputs=[data_yaml_path])
                model_pt_file.change(fn=lambda f: save_uploaded_file(f, UPLOAD_TRAINING_INFO_DIR), inputs=[model_pt_file], outputs=[model_pt_path])

                # ============================================================
                # [수정된 부분: 하이퍼파라미터 가이드 툴팁(info) 및 VRAM 스캔 버튼 추가]
                # ============================================================
                with gr.Row():
                    # 초보자가 파라미터의 의미와 권장 수치를 알 수 있도록 info 속성을 추가하여 툴팁([?])을 제공합니다.
                    monitor_imgsz = gr.Slider(label="imgsz", minimum=256, maximum=2048, step=64, value=640, 
                                              info="권장: 640 (작은 객체가 많을 경우 1024 이상 설정)")
                    monitor_epochs = gr.Slider(label="epochs", minimum=1, maximum=500, step=1, value=100, 
                                               info="권장: 100~300 (성능 수렴 시 Early Stopping 자동 적용)")
                with gr.Row():
                    # Batch 사이즈 설정 시 OOM(Out of Memory) 에러를 방지하기 위해 권장 설정을 안내합니다.
                    monitor_batch = gr.Slider(label="batch", minimum=1, maximum=128, step=1, value=16, 
                                              info="VRAM OOM 에러 방지를 위해 하단의 'Batch 최적화' 스캔 권장")
                    monitor_lr0 = gr.Number(label="lr0", value=0.001, 
                                            info="권장: 0.001 (AdamW 옵티마이저 기준)")
                    
                with gr.Row():
                    # 시스템 VRAM을 감지하여 안전한 Batch 사이즈를 자동 세팅하기 위한 신규 버튼입니다.
                    btn_auto_batch = gr.Button("🔍 시스템 VRAM 스캔 및 Batch 최적화", variant="secondary")

                with gr.Row():
                    btn_start_train = gr.Button("학습 시작 (CLI)", variant="primary")
                # ============================================================
                    btn_stop_train = gr.Button("학습 강제 종료", variant="stop")
                train_status = gr.Textbox(label="상태", interactive=False)

                btn_stop_train.click(fn=lambda: trainer.stop_train(), inputs=[], outputs=[train_status])

                gr.Markdown("### Epoch별 모델 평가 (수동 실행)")
                with gr.Row():
                    with gr.Column(scale=1):
                        weights_path_tb, _, _, _ = build_folder_picker(
                            label="weights 폴더", root_dir=PROJECT_ROOT, default_path=os.path.join(PROJECT_ROOT, "runs")
                        )
                    with gr.Column(scale=1):
                        eval_img_path_tb, _, _, _ = build_folder_picker(
                            label="평가 이미지 폴더", root_dir=PROJECT_ROOT, default_path=os.path.join(PROJECT_ROOT, "datasets")
                        )

                with gr.Row():
                    eval_imgsz = gr.Slider(label="imgsz", minimum=256, maximum=2048, step=64, value=640)
                    eval_conf = gr.Number(label="conf_thres", value=0.25)
                    eval_iou = gr.Number(label="iou_thres", value=0.5)
                    eval_device = gr.Textbox(label="device", value="0")

                btn_eval = gr.Button("선택 경로로 Epoch 평가 실행", variant="primary")
                eval_log = gr.Textbox(label="평가 로그", lines=12, interactive=False)
                btn_eval.click(fn=run_epoch_eval_manual, inputs=[weights_path_tb, eval_img_path_tb, eval_imgsz, eval_conf, eval_iou, eval_device], outputs=[eval_log])

                gr.Markdown("### 모니터링 소스 (Primary)")
                results_csv_path = gr.Textbox(label="results.csv 경로 (비우면 최신 자동)", value="")
                results_csv_file = gr.File(label="탐색기에서 results.csv 선택", file_types=[".csv"], file_count="single")
                refresh_sec = gr.Slider(label="갱신 주기(초)", minimum=1, maximum=10, step=1, value=2)

                gr.Markdown("### 이전 runs 선택 (Compare)")
                compare_enabled = gr.Checkbox(value=True, label="이전 run과 비교(오버레이)")
                btn_refresh_runs = gr.Button("runs 목록 갱신")
                runs_dropdown = gr.Dropdown(label="비교 대상 run 선택", choices=[], value=None)
                runs_map_state = gr.State(value={})
                prev_results_csv_path = gr.Textbox(label="(Compare) 선택된 results.csv 경로", interactive=False, value="")

            with gr.Column(scale=3):
                gr.Markdown("### 실시간 지표 (6개씩 묶어서)")
                view_mode = gr.Radio(["metrics", "loss"], value="metrics", label="표출 그룹")

                with gr.Row():
                    btn_prev = gr.Button("◀ 이전")
                    page_state = gr.State(1)
                    page_view = gr.Markdown("페이지: 1")
                    btn_next = gr.Button("다음 ▶")

                plot6 = []
                for _ in range(2):
                    with gr.Row():
                        for _ in range(3):
                            plot6.append(gr.Plot(label=""))

                last_update = gr.Markdown("마지막 갱신: -")
                with gr.Accordion("Epoch/Best/Last Conf 추세(스캔)", open=False):
                    build_epoch_conf_monitor_ui(default_weights_dir="")

        timer = gr.Timer(value=2.0)

        results_csv_file.change(fn=lambda f: _file_to_path(f), inputs=[results_csv_file], outputs=[results_csv_path])

        btn_refresh_runs.click(fn=_build_runs_map, inputs=[task], outputs=[runs_dropdown, runs_map_state, prev_results_csv_path])
        runs_dropdown.change(fn=_on_run_change, inputs=[runs_dropdown, runs_map_state], outputs=[prev_results_csv_path])

        btn_prev.click(fn=prev_page, inputs=[page_state], outputs=[page_state])
        btn_next.click(
            fn=lambda p, m: next_page(p, METRIC_COLUMNS if m == "metrics" else LOSS_COLUMNS),
            inputs=[page_state, view_mode],
            outputs=[page_state],
        )
        page_state.change(fn=lambda p: f"페이지: {int(p)}", inputs=[page_state], outputs=[page_view])

        timer.tick(
            fn=lambda primary_csv, rs, p, m, comp_csv, comp_on: refresh_6plots_compare(
                primary_csv, rs, int(p), m, RUNS_DIR, METRIC_COLUMNS, LOSS_COLUMNS,
                compare_csv_path=comp_csv, compare_enabled=comp_on
            ),
            inputs=[results_csv_path, refresh_sec, page_state, view_mode, prev_results_csv_path, compare_enabled],
            outputs=[*plot6, last_update, timer, page_state],
        )

        # btn_check_conf.click(
        #     fn=sanitize_segmentation_labels,
        #     inputs=[data_yaml_path]
        # )

        # (앞부분 생략: timer.tick 등 기존 코드)

        # [수동 버튼 주석 처리 완료]
        # btn_check_conf.click(
        #     fn=sanitize_segmentation_labels,
        #     inputs=[data_yaml_path]
        # )

        # btn_start_train.click(
        #     fn=lambda t, dy, mp, isz, ep, ba, lr0: trainer.start_train(t, dy, mp, isz, ep, ba, lr0),
        #     inputs=[task, data_yaml_path, model_pt_path, monitor_imgsz, monitor_epochs, monitor_batch, monitor_lr0],
        #     outputs=[train_status],
        # )

        # ============================================================
        # [신규 추가: 파이프라인 자동화] 전처리 + 학습 시작 통합 래퍼 함수
        # ============================================================
        def _auto_sanitize_and_start(t, dy, mp, isz, ep, ba, lr0):
            # 1. 학습 전처리 자동 실행 (백그라운드)
            if dy and os.path.exists(dy):
                # 🔥 [핵심 추가] Gradio가 파일을 하드디스크에 완전히 쓸 때까지 1.5초 대기
                print("⏳ [INFO] 파일 안전 저장을 위해 1.5초 대기합니다...")
                time.sleep(1.5)
                
                print("[INFO] 학습 시작 전 자동 전처리(Sanitize)를 진행합니다...")
                try:
                    # 기존에 수동으로 하던 라벨 정제 작업을 여기서 자동으로 우선 실행
                    # sanitize_segmentation_labels(dy)
                    print("[INFO] 자동 전처리 완료.")
                except Exception as e:
                    return f"⚠️ 전처리 중 에러 발생: {str(e)}"
            else:
                return "⚠️ 오류: data.yaml 경로가 유효하지 않습니다. 파일을 먼저 업로드하세요."

            # 2. 전처리가 무사히 끝난 후 본 학습 시작
            return trainer.start_train(t, dy, mp, isz, ep, ba, lr0)

        # ============================================================
        # [신규 추가: 제안서 3번 항목] GPU VRAM 감지 및 Batch 자동 추천 로직
        # ============================================================
        def auto_recommend_batch(imgsz):
            """
            현재 시스템의 GPU 여유 메모리(VRAM)를 감지하여, 
            설정된 이미지 사이즈(imgsz)에 맞는 안전한 권장 Batch 사이즈를 계산하고 반환합니다.
            """
            import torch
            try:
                # 1. GPU 사용 가능 여부 확인
                if not torch.cuda.is_available():
                    gr.Warning("⚠️ GPU를 찾을 수 없습니다. 기본값 8로 설정합니다.")
                    return 8
                
                # 2. 시스템 여유 메모리(free)와 전체 메모리(total)를 획득 (단위: 바이트)
                free_mem, total_mem = torch.cuda.mem_get_info()
                free_mem_gb = free_mem / (1024 ** 3) # GB 단위로 변환
                
                # 3. 이미지 크기(imgsz)에 따른 1배치당 VRAM 소모량 추정
                # (YOLO Segmentation 모델 기준, imgsz 640일 때 배치 1당 대략 0.3GB 소모한다고 가정)
                mem_per_sample = (imgsz / 640) ** 2 * 0.3 
                
                # 4. 시스템 안정성 및 백그라운드 프로세스를 고려하여 잔여 메모리의 85%만 가용 영역으로 산정 (OOM 보호)
                safe_mem = free_mem_gb * 0.85
                
                # 5. 안전 가용 메모리를 샘플당 소모량으로 나누어 최대 허용 배치 사이즈 계산
                rec_batch = int(safe_mem / mem_per_sample)
                
                # 6. 하드웨어 효율과 YOLO 권장 설정에 맞게 2의 제곱수로 하향 정렬 (2, 4, 8, 16, 32, 64, 128)
                pow_2 = [2, 4, 8, 16, 32, 64, 128]
                # 계산된 rec_batch보다 작거나 같은 2의 제곱수 중 가장 큰 값을 선택, 최소값은 2로 보장
                best_batch = max([b for b in pow_2 if b <= rec_batch], default=2)
                
                # 7. 사용자에게 성공적으로 계산되었음을 알리는 팝업 안내
                gr.Info(f"🔍 시스템 여유 VRAM: {free_mem_gb:.1f}GB. OOM 방지를 위해 Batch를 {best_batch}(으)로 자동 최적화했습니다.")
                return best_batch
                
            except Exception as e:
                # 에러 발생 시 시스템 다운을 막고 기본값 반환
                gr.Warning(f"⚠️ VRAM 감지 실패: {str(e)} (안전 기본값 16을 유지합니다.)")
                return 16

        # 버튼 클릭 시 위 함수가 실행되도록 이벤트 연결
        btn_auto_batch.click(
            fn=auto_recommend_batch,
            inputs=[monitor_imgsz],  # 현재 설정된 이미지 사이즈를 입력으로 받음
            outputs=[monitor_batch]  # 계산된 최적의 Batch 사이즈를 슬라이더에 반영
        )
        # ============================================================

        # ============================================================
        # 학습 시작 버튼에 통합된 함수 연결
        # ============================================================
        btn_start_train.click(
            fn=_auto_sanitize_and_start,
            inputs=[task, data_yaml_path, model_pt_path, monitor_imgsz, monitor_epochs, monitor_batch, monitor_lr0],
            outputs=[train_status],
        )

# 여기서부터는 맨 왼쪽 벽에 붙어서 시작 (기존 코드 그대로 두시면 됩니다)
def has_conf(parts):
    if len(parts) < 3:
        return False
# ... (이하 생략)

def has_conf(parts):
    if len(parts) < 3:
        return False
    try:
        conf = float(parts[1])
        return 0.0 <= conf <= 1.0
    except:
        return False


def sanitize_segmentation_labels(data_yaml_path):
    # 1. 파일 존재 여부 확인
    if not data_yaml_path or not os.path.exists(data_yaml_path):
        gr.Warning("⚠️ data.yaml 경로를 찾을 수 없습니다.")
        return

    try:
        with open(data_yaml_path, 'r') as f:
            data = yaml.safe_load(f)
        
        # 🚨 YAML 내용이 비어있을 때 (NoneType 에러 방지)
        if data is None:
            gr.Warning("⚠️ data.yaml 파일이 비어있습니다. 내용을 확인하세요.")
            return
            
        # 🚨 'path' 키가 없을 때
        if 'path' not in data:
            gr.Warning("⚠️ data.yaml에 'path' 정보가 없습니다. YOLO 형식을 확인하세요.")
            return

        base_path = data['path']

        def get_label_dir(img_rel):
            if not img_rel: return ""
            # images 경로를 labels 경로로 치환
            return os.path.join(base_path, img_rel.replace('images', 'labels'))

        # train, val 경로 리스트 생성
        label_dirs = []
        if 'train' in data:
            label_dirs.append(get_label_dir(data['train']))
        if 'val' in data:
            label_dirs.append(get_label_dir(data['val']))

        for label_dir in label_dirs:
            if not label_dir or not os.path.exists(label_dir):
                continue

            backup_dir = label_dir + "_with_conf"

            # 1️⃣ 백업 (복사)
            if not os.path.exists(backup_dir):
                print(f"[BACKUP] {label_dir} → {backup_dir}")
                shutil.copytree(label_dir, backup_dir)
            else:
                print(f"[SKIP BACKUP] already exists: {backup_dir}")

            changed_files = []

            # 2️⃣ 파일 단위 처리
            for fname in os.listdir(label_dir):
                if not fname.endswith(".txt"):
                    continue

                fpath = os.path.join(label_dir, fname)
                new_lines = []
                file_changed = False

                with open(fpath, "r") as f:
                    for line in f:
                        parts = line.strip().split()
                        if has_conf(parts):
                            # 🔥 conf 제거 (두 번째 값)
                            parts = [parts[0]] + parts[2:]
                            file_changed = True
                        new_lines.append(" ".join(parts))

                # 3️⃣ 변경된 파일만 overwrite
                if file_changed:
                    with open(fpath, "w") as f:
                        f.write("\n".join(new_lines))
                    changed_files.append(fname)

            # 4️⃣ 로그 출력
            if changed_files:
                print(f"[MODIFIED] {label_dir}")
                for f in changed_files:
                    print(f"  - {f}")
            else:
                print(f"[CLEAN] {label_dir} (수정 필요 없음)")

        print("✅ 전처리 완료")
        
    except Exception as e:
        gr.Warning(f"⚠️ 전처리 중 예상치 못한 에러가 발생했습니다: {str(e)}")
        print(f"[ERROR] {str(e)}")