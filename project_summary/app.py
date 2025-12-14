# project_summary/app.py
import os
import tempfile
from pathlib import Path

import streamlit as st
from pdf2image import pdfinfo_from_path

from src import extract, sections, llm
from src.exporters import save_md_out_to_docx
from config import (
    RESNET_PATH,
    DPI, MIN_AREA, PAD, PAD_TOP_MULT,
    MAX_INPUT_TOKENS, MAX_OUTPUT_TOKENS, TEMPERATURE, SHOW_COST,
)


# ---------- Utils ----------
def parse_pages(pages_str: str) -> list[int]:
    """ "73" / "73,74,80-82" -> [73,74,80,81,82] """
    s = (pages_str or "").strip()
    if not s:
        return []
    out: list[int] = []
    for part in [p.strip() for p in s.split(",") if p.strip()]:
        if "-" in part:
            a, b = part.split("-", 1)
            a, b = int(a.strip()), int(b.strip())
            if a > b:
                a, b = b, a
            out.extend(range(a, b + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def safe_total_pages(pdf_path: str) -> int | None:
    try:
        info = pdfinfo_from_path(pdf_path)
        return int(info.get("Pages", 0) or 0) or None
    except Exception:
        return None


def ensure_uploaded_pdf_temp(uploaded) -> str | None:
    """Store uploaded PDF to a stable temp path in session_state."""
    if uploaded is None:
        old = st.session_state.get("pdf_tmp_path")
        if old and os.path.exists(old):
            try:
                os.remove(old)
            except Exception:
                pass
        st.session_state.pop("pdf_tmp_path", None)
        st.session_state.pop("pdf_file_id", None)
        st.session_state.pop("pdf_total_pages", None)
        return None

    file_id = (uploaded.name, uploaded.size)
    if st.session_state.get("pdf_file_id") != file_id:
        old = st.session_state.get("pdf_tmp_path")
        if old and os.path.exists(old):
            try:
                os.remove(old)
            except Exception:
                pass

        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
        tmp.write(uploaded.getbuffer())
        tmp.flush()
        tmp.close()

        st.session_state["pdf_tmp_path"] = tmp.name
        st.session_state["pdf_file_id"] = file_id
        st.session_state["pdf_total_pages"] = safe_total_pages(tmp.name)

    return st.session_state.get("pdf_tmp_path")


# ---------- Cached resources ----------
@st.cache_resource
def load_models():
    device = extract.get_device()
    paddle, easy_reader = extract.init_ocr()
    resnet_model, shape_tf, idx_to_class = extract.init_shape_classifier(str(RESNET_PATH), device)
    return device, paddle, easy_reader, resnet_model, shape_tf, idx_to_class


@st.cache_resource
def load_llm_client():
    return llm.init_client()


# ---------- App ----------
def main():
    st.set_page_config(page_title="Highlight-only Summarizer", layout="wide")
    st.title("PDF 하이라이트 요약 → DOCX")

    # ---- Sidebar ----
    with st.sidebar:
        st.header("입력")

        uploaded = st.file_uploader("PDF 업로드", type=["pdf"])
        pdf_path = ensure_uploaded_pdf_temp(uploaded)

        st.caption("ResNet 모델(고정 경로)")
        st.code(str(RESNET_PATH))
        if not RESNET_PATH.exists():
            st.error(
                "ResNet 모델 파일이 없음.\n"
                f"- 기대 경로: {RESNET_PATH}\n"
                "- 해결: project_summary/models/ 아래에 .pth 배치 또는 Docker에서 volume mount"
            )
            st.stop()

        st.divider()
        st.header("페이지 선택")

        total_pages = st.session_state.get("pdf_total_pages") if pdf_path else None
        if uploaded is not None and total_pages is None:
            st.error(
                "PDF 페이지 수를 못 가져옴.\n"
                "- Windows면 Poppler 설치/Path 필요(pdfinfo)\n"
                "- Docker면 poppler-utils 설치 필요"
            )

        pages_mode = st.radio("방식", ["범위/목록 입력", "슬라이더(연속 범위)"], horizontal=False)

        page_list = []
        if pdf_path:
            all_pages = st.checkbox("전체 페이지", value=False)
            if all_pages:
                page_list = None  # sections.py가 None을 전체로 처리
            else:
                if pages_mode == "범위/목록 입력":
                    pages_text = st.text_input('페이지(1-index): 예) "73,74,80-82"', value="73")
                    page_list = parse_pages(pages_text)
                else:
                    if total_pages:
                        a, b = st.slider(
                            "페이지 범위(연속)",
                            min_value=1,
                            max_value=total_pages,
                            value=(1, min(2, total_pages)),
                        )
                        page_list = list(range(a, b + 1))
                    else:
                        st.error("총 페이지 수를 못 가져와서 슬라이더 사용 불가. 범위/목록 입력 사용 필요.")
                        page_list = []

        st.divider()
        debug = st.checkbox("디버그 보기(final_output)", value=False)
        run_btn = st.button("요약 생성", type="primary", use_container_width=True)

    # ---- Main UI ----
    col1, col2 = st.columns([1, 1], gap="large")
    with col1:
        st.subheader("결과(Markdown)")
        status_box = st.empty()
        md_box = st.empty()

    with col2:
        st.subheader("다운로드")
        dl_box = st.empty()
        debug_box = st.empty()

    if not run_btn:
        return

    # ---- Validation ----
    if not pdf_path:
        st.error("PDF 업로드 필요")
        return

    if page_list is not None and not page_list:
        st.error("페이지 지정 필요(전체 페이지 체크 또는 범위/목록 입력).")
        return

    # 키는 환경변수로만
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        st.error("환경변수 GEMINI_API_KEY 또는 GOOGLE_API_KEY 설정 필요")
        return

    pages_dir = tempfile.mkdtemp(prefix="pages_tmp_")

    try:
        status_box.info("모델 로딩 중…")
        device, paddle, easy_reader, resnet_model, shape_tf, idx_to_class = load_models()

        def _proc(**kwargs):
            return extract.process_single_page_group(
                paddle=paddle,
                easy_reader=easy_reader,
                resnet_model=resnet_model,
                shape_tf=shape_tf,
                idx_to_class=idx_to_class,
                device=device,
                **kwargs,
            )

        status_box.info("하이라이트 추출/섹션 구성 중…")
        final_output = sections.process_pdf_with_page_groups(
            pdf_path=pdf_path,
            pages_dir=pages_dir,
            page_list=page_list,
            process_single_page_group_fn=_proc,
            dpi=DPI,
            min_area=MIN_AREA,
            pad=PAD,
            pad_top_mult=PAD_TOP_MULT,
        )

        if debug:
            debug_box.json(final_output)

        status_box.info("LLM 요약 중…")
        client = load_llm_client()
        md_out = llm.summarize_final_output_highlight_only(
            client=client,
            final_output=final_output,
            max_input_tokens=MAX_INPUT_TOKENS,
            max_output_tokens=MAX_OUTPUT_TOKENS,
            temperature=TEMPERATURE,
            show_cost=SHOW_COST,
        )

        md_box.markdown(md_out if md_out.strip() else "(빈 결과)")

        status_box.info("DOCX 생성 중…")
        tmp_docx = tempfile.NamedTemporaryFile(delete=False, suffix=".docx")
        tmp_docx.close()
        save_md_out_to_docx(md_out, tmp_docx.name)
        docx_bytes = Path(tmp_docx.name).read_bytes()

        dl_box.download_button(
            "DOCX 다운로드",
            data=docx_bytes,
            file_name="summary.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            use_container_width=True,
        )

        status_box.success("완료")

    except Exception as e:
        status_box.error(f"에러: {e}")
        raise


if __name__ == "__main__":
    main()
