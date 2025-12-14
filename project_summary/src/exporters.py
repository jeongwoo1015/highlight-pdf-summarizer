# exporters.py
import os
import re
from docx import Document
from docx.shared import Pt


_HEADING2_SIZE_PT = 13  
_BULLET_SIZE_PT   = 11   
_SPACE_AFTER_PT   = 3    


def save_md_out_to_docx(md_out: str, out_path: str) -> str:
    """
    md_out(마크다운) -> DOCX 저장

    규칙:
      - '## ' 로 시작 -> Heading 2
      - '- ' 로 시작  -> 불릿(List Bullet)
      - '---'         -> 빈 줄 1개
      - 연속 빈 줄은 1개로 압축
    스타일:
      - Heading 2: 14pt
      - 불릿: 11pt
      - 불릿 단락 뒤 간격: 3pt
    """
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    doc = Document()

    # 스타일 기본 세팅(문서 전체에 적용)
    _apply_styles(doc)

    # 파싱
    lines = (md_out or "").splitlines()
    last_blank = False

    for raw in lines:
        line = (raw or "").rstrip()

        # --- 는 빈 줄 1개로 처리
        if line.strip() == "---":
            if not last_blank:
                doc.add_paragraph("")  # 빈 줄 1개
                last_blank = True
            continue

        # 완전 빈 줄 처리(연속 빈 줄 압축)
        if not line.strip():
            if not last_blank:
                doc.add_paragraph("")
                last_blank = True
            continue

        last_blank = False

        # Heading 2
        m_h2 = re.match(r"^\s*##\s+(.*)$", line)
        if m_h2:
            text = m_h2.group(1).strip()
            p = doc.add_paragraph(text, style="Heading 2")
            _set_paragraph_font_size(p, _HEADING2_SIZE_PT)
            # Heading은 너무 벌어지지 않게(원하면 조절)
            p.paragraph_format.space_after = Pt(_SPACE_AFTER_PT)
            continue

        # Bullet
        m_b = re.match(r"^\s*-\s+(.*)$", line)
        if m_b:
            text = m_b.group(1).strip()
            p = doc.add_paragraph(text, style="List Bullet")
            _set_paragraph_font_size(p, _BULLET_SIZE_PT)
            p.paragraph_format.space_after = Pt(_SPACE_AFTER_PT)
            continue

        # 그 외 라인(예외적으로 들어오면 일반 문단으로 처리)
        p = doc.add_paragraph(line)
        _set_paragraph_font_size(p, _BULLET_SIZE_PT)
        p.paragraph_format.space_after = Pt(_SPACE_AFTER_PT)

    doc.save(out_path)
    return out_path


def _apply_styles(doc: Document) -> None:
    # Heading 2 폰트 크기
    try:
        h2 = doc.styles["Heading 2"]
        h2.font.size = Pt(_HEADING2_SIZE_PT)
    except Exception:
        pass

    # List Bullet 폰트 크기(스타일 레벨에서 세팅 시도)
    try:
        lb = doc.styles["List Bullet"]
        lb.font.size = Pt(_BULLET_SIZE_PT)
    except Exception:
        pass


def _set_paragraph_font_size(paragraph, size_pt: int) -> None:
    """
    스타일로도 적용되지만, Word/환경에 따라 스타일이 무시되는 케이스가 있어서
    실제 run에도 폰트 크기를 강제로 넣어줌.
    """
    for run in paragraph.runs:
        run.font.size = Pt(size_pt)
