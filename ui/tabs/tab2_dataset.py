import gradio as gr
import pandas as pd
import random  # [추가] 데이터 셔플링(뒤섞기)을 위한 라이브러리

from core.config import PROJECT_ROOT
from core.dataset_service import (
    build_existing_dataset_stats_df,
    list_new_images_for_checkbox_onelevel,
    ensure_out_dataset_root,
    split_new_dataset_by_selection_onelevel,
    copy_existing_dataset_into_final,
    upload_files_to_labeling_dataset
)

def build_tab2_dataset():
    with gr.Tab("2. Dataset 설정"):
        final_out_root_state = gr.State("")
        all_selected_state = gr.State(False)

        with gr.Row():
            # =========================
            # LEFT: 설정 및 경로 선택
            # =========================
            with gr.Column(scale=2):
                use_existing = gr.Radio(
                    ["Yes", "No"], value="No", label="기존 데이터셋 활용 여부 체크"
                )

                existing_dataset_dir = gr.FileExplorer(
                    label="기존 데이터셋 경로 선택 (폴더)",
                    root_dir=PROJECT_ROOT,
                    file_count="single",
                )

                new_dataset_dir = gr.FileExplorer(
                    label="이번 데이터셋 경로 선택 (images/, labels/ 한 레벨)",
                    root_dir=PROJECT_ROOT,
                    file_count="single",
                )

                out_dataset_dir = gr.FileExplorer(
                    label="신규 데이터셋 저장 상위 경로",
                    root_dir=PROJECT_ROOT,
                    file_count="single",
                )

                dataset_name = gr.Textbox(
                    label="신규 데이터셋 폴더명",
                    placeholder="예) dataset_20251231_v1",
                )

                create_out_btn = gr.Button("📁 신규 데이터셋 저장 폴더 생성/확인")

            # =========================
            # RIGHT: 목록 확인 및 랜덤 분할
            # =========================
            with gr.Column(scale=3):
                log_box = gr.Textbox(label="검증/실행 로그", lines=8)

                # --- [신규 기능: 랜덤 분할 컨트롤러] ---
                with gr.Group():
                    gr.Markdown("### 🎲 데이터 자동 랜덤 분할 (Smart Split)")
                    with gr.Row():
                        # Train 데이터의 비율을 정하는 슬라이더 (0.0 ~ 1.0)
                        train_ratio = gr.Slider(
                            minimum=0.0, maximum=1.0, value=0.8, step=0.05, 
                            label="Train 비율 설정 (나머지는 Val)"
                        )
                        # 버튼 하나로 체크박스를 자동 조작
                        random_split_btn = gr.Button("🪄 랜덤 분할 적용", variant="secondary")
                # ---------------------------------------

                existing_stats_df = gr.Dataframe(
                    label="기존 데이터셋 통계", interactive=False
                )

                gr.Markdown("⭐ 신규 이미지 목록 ⭐")

                select_all_btn = gr.Button("✅ 전체 선택")

                new_list_box = gr.CheckboxGroup(
                    label="(체크=Train / 미체크=Val)",
                    choices=[],
                    value=[],
                )

                selection_stats = gr.Markdown(
                    "**Train:** 0 | **Val:** 0 | **Total:** 0"
                )

                out_root_view = gr.Textbox(
                    label="최종 저장 루트", interactive=False
                )

                split_btn = gr.Button("✅ train/val 분할 복사 실행")

                split_result_df = gr.Dataframe(
                    label="분할/복사 결과", interactive=False
                )

        # ============================================================
        # UTIL: 통계 텍스트 생성
        # ============================================================
        def _make_stats_text(train_cnt, total_cnt):
            val_cnt = total_cnt - train_cnt
            if total_cnt == 0:
                return "**Train:** 0 | **Val:** 0 | **Total:** 0"
            return (
                f"**Train:** {train_cnt} ({train_cnt/total_cnt*100:.1f}%) | "
                f"**Val:** {val_cnt} ({val_cnt/total_cnt*100:.1f}%) | "
                f"**Total:** {total_cnt}"
            )

        # ============================================================
        # [신규 추가 로직] 랜덤 분할 실행 함수
        # ============================================================
        def _apply_random_split(new_root, ratio):
            # 1. 현재 선택된 경로에서 이미지 목록을 새로 가져옴
            choices, msg = list_new_images_for_checkbox_onelevel(new_root)

            # [추가된 부분] 데이터가 없을 때 경고 팝업 띄우기
            if not choices:
                gr.Warning("⚠️ 분할할 이미지가 없습니다! 왼쪽에서 '이번 데이터셋 경로'를 먼저 선택해주세요.")
                return gr.update(), "⚠️ 분할할 이미지가 없습니다. 경로를 먼저 선택하세요.", _make_stats_text(0, 0)
            
            # 2. 리스트를 복사하여 무작위로 섞음
            # random.seed(42): 매번 같은 결과를 얻기 위한 고정값 (재현성 확보)
            random.seed(42) 
            shuffled_list = list(choices)
            random.shuffle(shuffled_list)
            
            # 3. 비율(ratio)에 따라 자를 위치 계산
            split_point = int(len(shuffled_list) * ratio)
            
            # 4. 앞부분은 Train(체크 대상), 뒷부분은 Val(미체크 대상)
            train_selected = shuffled_list[:split_point]
            
            # UI 업데이트: 체크박스 값 변경, 로그 출력, 하단 통계 갱신
            log_msg = f"[INFO] 전체 {len(shuffled_list)}개 데이터 중 {len(train_selected)}개를 Train으로 자동 배정했습니다. (비율: {ratio*100}%)"

            # [추가된 부분] 성공했을 때 기분 좋은 안내 팝업 띄우기
            gr.Info(f" 성공! {len(train_selected)}개의 이미지가 Train으로 배정되었습니다.")

            return (
                gr.update(value=train_selected), 
                log_msg,
                _make_stats_text(len(train_selected), len(shuffled_list))
            )

        # 랜덤 분할 버튼 이벤트 연결
        random_split_btn.click(
            _apply_random_split,
            inputs=[new_dataset_dir, train_ratio],
            outputs=[new_list_box, log_box, selection_stats]
        )

        # ============================================================
        # (이하 기존 이벤트 로직 유지)
        # ============================================================
        
        # [기존] 사용 여부 토글
        def _toggle_existing(v):
            return gr.update(interactive=(v == "Yes")), f"[INFO] use_existing={v}"

        use_existing.change(_toggle_existing, [use_existing], [existing_dataset_dir, log_box])

        # [기존] 신규 목록 로드
        def _load_new_list(new_root):
            choices, msg = list_new_images_for_checkbox_onelevel(new_root)
            return (
                gr.update(choices=choices, value=[]),
                "✅ 전체 선택",
                False,
                _make_stats_text(0, len(choices)),
                msg
            )

        new_dataset_dir.change(
            _load_new_list, [new_dataset_dir],
            [new_list_box, select_all_btn, all_selected_state, selection_stats, log_box]
        )

        # [기존] 전체 선택/해제
        def _toggle_all(new_root, all_selected):
            choices, _ = list_new_images_for_checkbox_onelevel(new_root)
            total = len(choices)
            if not all_selected:
                return gr.update(value=choices), "🧹 전체 해제", True, _make_stats_text(total, total)
            else:
                return gr.update(value=[]), "✅ 전체 선택", False, _make_stats_text(0, total)

        select_all_btn.click(_toggle_all, [new_dataset_dir, all_selected_state], [new_list_box, select_all_btn, all_selected_state, selection_stats])

        # [기존] 저장 폴더 생성
        def _create_out(use, ex_root, out_root, name):
            msg, final_root = ensure_out_dataset_root(out_root, name)
            # [추가된 부분] 상위 폴더 선택 안 했을 때 경고 팝업
            if not final_root:
                gr.Warning(f"⚠️ 폴더 생성 실패: {msg}")
                gr.Warning("💡 팁: 왼쪽 탐색기에서 폴더명 앞의 [체크박스]를 클릭했는지 확인하세요!")
                return msg, "", ""

            if use == "Yes":
                copy_msg = copy_existing_dataset_into_final(ex_root, final_root, overwrite=True, exclude_names={"cache", ".cache"})
                msg += "\n" + copy_msg
            
            # [추가된 부분] 폴더 생성 성공 팝업
            gr.Info("📁 신규 데이터셋 저장 폴더가 준비되었습니다!")
            return msg, final_root, final_root

        create_out_btn.click(_create_out, [use_existing, existing_dataset_dir, out_dataset_dir, dataset_name], [log_box, final_out_root_state, out_root_view])

        # [기존] 분할 복사 실행
        def _split(selected_train, new_root, final_out_root):
            msg, df = split_new_dataset_by_selection_onelevel(new_root, final_out_root, selected_train, overwrite=True)
            return msg, df

        split_btn.click(_split, [new_list_box, new_dataset_dir, final_out_root_state], [log_box, split_result_df])