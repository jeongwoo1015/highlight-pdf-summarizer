# project_summary/src/sections.py
from pdf2image import pdfinfo_from_path


def split_pages_into_groups(page_list):
    """
    페이지 번호 리스트를 받아 연속된 페이지끼리 그룹화하여 반환합니다.
    page_list: List[int] (1-index), 빈 리스트면 []
    예: [73, 74, 80, 81] -> [[73, 74], [80, 81]]
    """
    if not page_list:
        return []
    page_list = sorted(page_list)
    groups = [[page_list[0]]]
    for p in page_list[1:]:
        last = groups[-1][-1]
        # 현재 페이지가 이전 페이지와 연속되면 같은 그룹에 추가
        if p == last + 1:
            groups[-1].append(p)
        # 연속되지 않으면 새로운 그룹 생성
        else:
            groups.append([p])
    return groups


def _normalize_page_list(pdf_path: str, page_list):
    """
    사용자가 요청한 페이지 리스트를 PDF의 실제 페이지 범위에 맞춰 정규화합니다.
    - None  -> 전체 페이지로 확장
    - []    -> [] (처리 안 함)
    - [..]  -> 유효 범위(1..total)로 클램프 + 정렬
    """
    info = pdfinfo_from_path(pdf_path)
    total = int(info.get("Pages", 0) or 0)
    if total <= 0:
        return []

    # None이면 전체 페이지 반환
    if page_list is None:
        return list(range(1, total + 1))

    if not page_list:
        return []

    # 유효한 페이지 번호만 필터링하고 정렬
    return sorted([p for p in page_list if isinstance(p, int) and 1 <= p <= total])


def build_sections_v2(lines):
    """
    추출된 라인 정보(도형 모양 포함)를 바탕으로 계층적인 섹션을 구성합니다.
    - Circle: 섹션의 제목(Title)으로 인식하여 새 섹션 시작
    - Line: 섹션의 내용(Content)으로 인식하여 현재 섹션에 추가
    """
    sections = []
    current_section = None

    for entry in lines:
        items = entry["items"]
        # 해당 라인에 포함된 도형들 분류
        circle_items = [it for it in items if it["shape"] == "circle"]
        line_items = [it for it in items if it["shape"] == "line"]

        # 1. 동그라미(제목)가 있는 경우: 새로운 섹션 시작
        if circle_items:
            # 이전 섹션이 있으면 저장
            if current_section:
                sections.append(current_section)
            
            # 새 섹션 초기화 (제목 설정)
            current_section = {
                "title": circle_items[0]["highlight_text"],
                "page_num": entry["page_num"],
                "lines": [],
            }
            # 같은 라인에 있는 밑줄(내용)들도 이 섹션에 추가
            for it in line_items:
                current_section["lines"].append({"text": it["highlight_text"]})
            continue

        # 2. 밑줄(내용)만 있는 경우
        if line_items:
            # 현재 열린 섹션이 없으면 임시 섹션(line-only) 생성
            if current_section is None:
                for it in line_items:
                    sections.append(
                        {
                            "title": "(line-only)",
                            "page_num": entry["page_num"],
                            "lines": [{"text": it["highlight_text"]}],
                        }
                    )
                continue
            # 현재 섹션에 내용 추가
            for it in line_items:
                current_section["lines"].append({"text": it["highlight_text"]})

    # 마지막 섹션 저장
    if current_section:
        sections.append(current_section)
    return sections


def process_pdf_with_page_groups(
    pdf_path,
    pages_dir,
    page_list,
    process_single_page_group_fn,
    dpi=300,
    min_area=1500,
    pad=5,
    pad_top_mult=2,
):
    """
    PDF 처리의 메인 진입점 함수입니다.
    페이지 리스트를 정규화하고 그룹화한 뒤, 각 그룹별로 처리를 수행하고 결과를 취합합니다.
    """
    # 1. 페이지 리스트 정규화 (None이면 전체 페이지 등)
    page_list = _normalize_page_list(pdf_path, page_list)

    # page_list가 비었으면 빈 결과 반환
    if not page_list:
        return []

    # 2. 연속된 페이지끼리 그룹화
    groups = split_pages_into_groups(page_list)
    final_output = []

    # 3. 각 그룹별 처리 수행
    for group in groups:
        # 외부에서 주입받은 처리 함수(process_single_page_group_fn) 실행
        lines = process_single_page_group_fn(
            pdf_path=pdf_path,
            pages_dir=pages_dir,
            page_group=group,
            dpi=dpi,
            min_area=min_area,
            pad=pad,
            pad_top_mult=pad_top_mult,
        )
        # 결과 라인들을 섹션 구조로 변환
        secs = build_sections_v2(lines)
        final_output.append({"pages": group, "sections": secs})
        
    return final_output