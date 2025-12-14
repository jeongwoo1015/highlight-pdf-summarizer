# project_summary/src/llm.py
import os, re, json, time, math
from typing import List, Dict

from google import genai
from google.genai import types
from google.genai.errors import ClientError


MODEL = "gemini-2.5-flash-lite"
PRICE_IN_PER_TOKEN  = 0.10 / 1_000_000
PRICE_OUT_PER_TOKEN = 0.40 / 1_000_000


def init_client():
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY(또는 GOOGLE_API_KEY) 환경변수가 필요합니다.")
    return genai.Client(api_key=api_key)


def count_tokens(client, text: str) -> int:
    contents = [types.Content(role="user", parts=[types.Part(text=text)])]
    tok = client.models.count_tokens(model=MODEL, contents=contents)
    return int(getattr(tok, "total_tokens", 0) or 0)


def call_gemini(client, prompt: str, max_output_tokens: int = 700, temperature: float = 0.0) -> str:
    contents = [types.Content(role="user", parts=[types.Part(text=prompt)])]
    resp = client.models.generate_content(
        model=MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        ),
    )
    return (resp.text or "").strip()


def normalize_title(t: str) -> str:
    t = (t or "").strip()
    if not t:
        return t
    t = re.sub(r"\s+", " ", t)
    trail = ("의","와","과","은","는","이","가","을","를","에","에서","으로","로","및","도","만")
    if len(t) > 2 and t[-1] in trail:
        t = t[:-1].rstrip()
    return t


def build_prompt_highlight_only(section_title: str, lines: List[Dict], continuation: bool = False) -> str:
    title = normalize_title(section_title) or "(no-title)"

    payload = {
        "sections": [
            {
                "title": title,
                "lines": [{"text": (x.get("text") or "").strip()} for x in lines if (x.get("text") or "").strip()]
            }
        ]
    }
    if not payload["sections"][0]["lines"]:
        return ""

    header = (
        f'출력 형식:\n- 섹션마다 "## {title}" 한 줄\n- 그 아래 "- " 불릿'
        if not continuation else
        '출력 형식:\n- "##" 금지\n- "- " 불릿만'
    )

    return (
        "너는 한국어 교재/강의자료(PPT 기반 PDF, eBook PDF)에서 “하이라이트된 텍스트 조각”만을 이용해 요약을 만든다.\n\n"
        "입력 JSON 구조:\n"
        "- sections[].title : 섹션 제목(원문 하이라이트)\n"
        "- sections[].lines[] : 하이라이트 조각의 순서열\n"
        "  - text : 하이라이트 원문 조각(가능한 그대로 유지)\n\n"
        f"{header}\n"
        "- 불릿 수는 입력 분량에 맞춰 정하되, 입력 lines 개수보다 불릿을 더 많이 만들지 말 것.\n\n"
        "가장 중요한 규칙(엄격):\n"
        "1) 원문 조각(text)의 핵심 단어를 삭제하거나 의미를 바꾸지 말 것.\n"
        "2) 허용되는 편집은 최소한만: 띄어쓰기 보정, 조사/어미 최소 추가, 구두점 정리(·, ,), 동사 활용 정리.\n"
        "3) 존댓말 금지: \"~입니다/~합니다/~됩니다\" 금지. \"~이다/~한다/~됨/~임/~함\" 또는 명사형으로 끝낼 것.\n"
        "4) 불릿은 가능하면 원문 조각들을 병합한 1문장으로 작성한다.\n"
        "5) 병합은 반드시 같은 의미 흐름이라고 판단될 때만 한다. 애매하면 병합하지 말고 분리한다.\n"
        "6) 병합은 sections[].lines의 순서를 유지한 채로, 인접한 조각끼리만 한다(멀리 떨어진 조각끼리 섞지 말 것).\n"
        "7) 중복되는 조각은 의미 손상 없이 한 번만 사용하도록 정리한다.\n"
        "8) 병합했을때 너무 길어지면 병합하지 말고 분리한다.\n\n"
        "입력 JSON:\n"
        f"{json.dumps(payload, ensure_ascii=False)}"
    )


def approx_tokens(text: str, bytes_per_token: float = 3.2) -> int:
    b = len((text or "").encode("utf-8"))
    return int(math.ceil(b / bytes_per_token))


def chunk_lines_by_budget(section_title: str, lines: List[Dict], max_input_tokens: int = 12000, safety_ratio: float = 0.85):
    chunks = []
    cur = []
    for it in lines:
        trial = cur + [it]
        prompt = build_prompt_highlight_only(section_title, trial, continuation=False)
        est = approx_tokens(prompt)
        if est <= int(max_input_tokens * safety_ratio):
            cur = trial
        else:
            if cur:
                chunks.append(cur)
                cur = [it]
            else:
                chunks.append([it])
                cur = []
    if cur:
        chunks.append(cur)
    return chunks


def summarize_final_output_highlight_only(
    client,
    final_output: List[Dict],
    max_input_tokens: int = 12000,
    max_output_tokens: int = 700,
    temperature: float = 0.0,
    retry_on_429: bool = True,
    max_retries: int = 3,
    show_cost: bool = True,
) -> str:
    md_parts = []

    for gi, group in enumerate(final_output):
        sections = group.get("sections", []) or []
        for si, sec in enumerate(sections):
            title = (sec.get("title") or "").strip() or "(no-title)"
            lines = sec.get("lines", []) or []
            if not lines:
                continue

            chunks = chunk_lines_by_budget(title, lines, max_input_tokens=max_input_tokens, safety_ratio=0.85)

            sec_chunks_md = []
            for ci, ch in enumerate(chunks):
                continuation = (ci > 0)
                prompt = build_prompt_highlight_only(title, ch, continuation=continuation)
                if not prompt:
                    continue

                in_tokens = count_tokens(client, prompt)
                if show_cost:
                    est_in = in_tokens * PRICE_IN_PER_TOKEN
                    print(f"[G{gi} S{si} C{ci}] in_tokens={in_tokens}  est_in=${est_in:.6f}  max_out={max_output_tokens}")

                attempt = 0
                while True:
                    try:
                        text = call_gemini(client, prompt, max_output_tokens=max_output_tokens, temperature=temperature)
                        out_tokens = count_tokens(client, text) if (show_cost and text) else 0
                        if show_cost and text:
                            est_out = out_tokens * PRICE_OUT_PER_TOKEN
                            print(f"[G{gi} S{si} C{ci}] out_tokens≈{out_tokens}  est_out≈${est_out:.6f}")

                        if continuation and text:
                            text = re.sub(r"^\s*##\s+.*\n+", "", text.strip())

                        if text:
                            sec_chunks_md.append(text.strip())
                        break

                    except ClientError as e:
                        msg = str(e)
                        if ("429" in msg or "RESOURCE_EXHAUSTED" in msg) and retry_on_429 and attempt < max_retries:
                            attempt += 1
                            wait_s = 2.0 * attempt
                            print(f"[G{gi} S{si} C{ci}] 429 → {wait_s:.1f}s 후 재시도 ({attempt}/{max_retries})")
                            time.sleep(wait_s)
                            continue
                        raise

            if sec_chunks_md:
                md_parts.append("\n\n".join(sec_chunks_md))

    return "\n\n---\n\n".join([p for p in md_parts if p.strip()])
