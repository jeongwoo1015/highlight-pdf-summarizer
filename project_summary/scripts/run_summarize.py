# project_summary/scripts/run_summarize.py
import argparse
import os
import tempfile
from pathlib import Path

from src import extract, sections, llm
from src.exporters import save_md_out_to_docx


def parse_pages(pages_str: str | None):
    """
    "73" / "73,74,80-82" / "73-78" -> [73,74,80,81,82]
    None -> None (전체 페이지 처리로 해석)
    """
    if not pages_str:
        return None

    out = []
    parts = [p.strip() for p in pages_str.split(",") if p.strip()]
    for p in parts:
        if "-" in p:
            a, b = p.split("-", 1)
            a, b = int(a.strip()), int(b.strip())
            if a > b:
                a, b = b, a
            out.extend(range(a, b + 1))
        else:
            out.append(int(p))

    # 중복 제거 + 정렬
    return sorted(set(out))


def build_argparser():
    ap = argparse.ArgumentParser(description="PDF highlight-only summarizer")
    ap.add_argument("--pdf", required=True, help="Input PDF path")
    ap.add_argument("--pages", default=None, help='Pages like "73,74,80-82" (1-index). Omit for all pages.')
    ap.add_argument("--out-docx", default=None, help="Output DOCX path. If omitted, only prints markdown.")
    ap.add_argument("--pages-dir", default=None, help="Directory to store rendered page images (optional).")
    ap.add_argument("--resnet", required=True, help="ResNet18 shape classifier .pth path")

    # 튜닝 파라미터(필요하면 노출)
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--min-area", type=int, default=1500)
    ap.add_argument("--pad", type=int, default=5)
    ap.add_argument("--pad-top-mult", type=int, default=2)

    ap.add_argument("--max-input-tokens", type=int, default=12000)
    ap.add_argument("--max-output-tokens", type=int, default=700)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--show-cost", action="store_true")
    return ap


def main():
    args = build_argparser().parse_args()

    pdf_path = args.pdf
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    page_list = parse_pages(args.pages)

    # pages_dir: 지정 안 하면 임시폴더 사용(실행 끝나면 유지 원하면 --pages-dir 주기)
    if args.pages_dir:
        pages_dir = args.pages_dir
        Path(pages_dir).mkdir(parents=True, exist_ok=True)
    else:
        pages_dir = tempfile.mkdtemp(prefix="pages_tmp_")

    # ====== init ======
    device = extract.get_device()
    print("Device:", device)

    paddle, easy_reader = extract.init_ocr()
    resnet_model, shape_tf, idx_to_class = extract.init_shape_classifier(args.resnet, device)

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

    # ====== extract -> final_output ======
    final_output = sections.process_pdf_with_page_groups(
        pdf_path=pdf_path,
        pages_dir=pages_dir,
        page_list=page_list,  # None이면 내부에서 전체 처리하게 되어 있으면 그대로 동작
        process_single_page_group_fn=_proc,
        dpi=args.dpi,
        min_area=args.min_area,
        pad=args.pad,
        pad_top_mult=args.pad_top_mult,
    )

    # ====== LLM summarize ======
    client = llm.init_client()
    md_out = llm.summarize_final_output_highlight_only(
        client=client,
        final_output=final_output,
        max_input_tokens=args.max_input_tokens,
        max_output_tokens=args.max_output_tokens,
        temperature=args.temperature,
        show_cost=args.show_cost,
    )

    print("\n===== MARKDOWN OUTPUT =====\n")
    print(md_out)

    # ====== DOCX export (선택) ======
    if args.out_docx:
        save_md_out_to_docx(md_out, args.out_docx)
        print(f"\nSaved DOCX: {args.out_docx}")


if __name__ == "__main__":
    main()
