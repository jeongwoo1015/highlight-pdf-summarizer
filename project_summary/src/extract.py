# project_summary/src/extract.py
import os
import re
import cv2
import numpy as np
from PIL import Image
from pdf2image import convert_from_path, pdfinfo_from_path

import torch
from torchvision import transforms, models
import torch.nn as nn

from paddleocr import PaddleOCR
import easyocr


# =========================
# device + cache
# =========================
def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"

_cache_clear_tick = 0
def maybe_empty_cache(device, free_ratio_threshold=0.08, cooldown_calls=30):
    global _cache_clear_tick
    if device != "cuda":
        return
    _cache_clear_tick += 1
    if _cache_clear_tick < cooldown_calls:
        return
    free, total = torch.cuda.mem_get_info()
    if (free / total) < free_ratio_threshold:
        torch.cuda.empty_cache()
    _cache_clear_tick = 0


def has_korean(s: str) -> bool:
    return bool(re.search(r"[가-힣]", s or ""))


# =========================
# OCR init
# =========================
def init_ocr():
    """
    너가 쓰던 방식 그대로:
    - orientation/warping 계열 OFF 시도
    - 안 되면 최소 옵션 fallback
    """
    try:
        paddle = PaddleOCR(
            lang="korean",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )
    except Exception:
        paddle = PaddleOCR(lang="korean")

    easy_reader = easyocr.Reader(['ko', 'en'], gpu=False)
    return paddle, easy_reader


# =========================
# Shape classifier init
# =========================
def init_shape_classifier(resnet_path: str, device: str):
    resnet_model = models.resnet18(weights=None)
    resnet_model.fc = nn.Linear(resnet_model.fc.in_features, 2)
    resnet_model.load_state_dict(torch.load(resnet_path, map_location=device))
    resnet_model.to(device)
    resnet_model.eval()

    idx_to_class = {0: "circle", 1: "line"}
    shape_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    return resnet_model, shape_tf, idx_to_class


def extract_yellow_mask(img_bgr):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lower_y = np.array([20, 80, 150])
    upper_y = np.array([40, 255, 255])
    mask = cv2.inRange(hsv, lower_y, upper_y)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    return mask


def classify_shape_from_crop_bgr(crop_bgr, resnet_model, shape_tf, idx_to_class, device):
    mask = extract_yellow_mask(crop_bgr)
    mask3 = np.stack([mask, mask, mask], axis=-1).astype(np.uint8)
    pil_mask = Image.fromarray(mask3)

    x = shape_tf(pil_mask).unsqueeze(0).to(device, non_blocking=True)
    with torch.no_grad():
        logits = resnet_model(x)
        pred = logits.argmax(dim=1).item()
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()

    del x, logits
    maybe_empty_cache(device)
    return idx_to_class[pred], probs


# =========================
# PDF -> page images
# =========================
def pdf_to_pages(pdf_path, pages_dir, dpi=300, page_list=None):
    os.makedirs(pages_dir, exist_ok=True)
    info = pdfinfo_from_path(pdf_path)
    total = info["Pages"]

    if page_list is None:
        page_list = list(range(1, total + 1))
    else:
        page_list = sorted([p for p in page_list if 1 <= p <= total])

    page_paths = []
    for p in page_list:
        img = convert_from_path(pdf_path, dpi=dpi, first_page=p, last_page=p)[0]
        page_path = os.path.join(pages_dir, f"page_{p:03d}.png")
        img.save(page_path)
        page_paths.append((p, page_path))
    return page_paths


# =========================
# highlight bbox detect + line grouping
# =========================
def detect_highlight_bboxes(page_path, min_area=1500):
    img = cv2.imread(page_path)
    if img is None:
        return None, []
    mask = extract_yellow_mask(img)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bboxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w * h >= min_area:
            bboxes.append((x, y, w, h))
    return img, bboxes


def group_bboxes_by_line(bboxes):
    if not bboxes:
        return []
    bboxes_sorted = sorted(bboxes, key=lambda b: b[1])
    heights = [h for (_, _, _, h) in bboxes]
    avg_h = float(np.mean(heights))
    y_threshold = max(10, int(avg_h * 0.4))

    groups = []
    current_group = [bboxes_sorted[0]]
    current_y = bboxes_sorted[0][1]

    for b in bboxes_sorted[1:]:
        x, y, w, h = b
        if abs(y - current_y) <= y_threshold:
            current_group.append(b)
        else:
            groups.append(current_group)
            current_group = [b]
            current_y = y

    if current_group:
        groups.append(current_group)
    return groups


# =========================
# crop utils
# =========================
def crop_high_only(img, bbox, pad=5, pad_top_mult=2):
    x, y, w, h = bbox
    H, W, _ = img.shape
    x0 = max(int(x - pad), 0)
    y0 = max(int(y - pad * pad_top_mult), 0)
    x1 = min(int(x + w + pad), W)
    y1 = min(int(y + h + pad), H)
    return img[y0:y1, x0:x1]


def crop_full_strip_for_group(img, group_sorted, pad=5, pad_top_mult=2):
    H, W, _ = img.shape
    y_min = min([y for (x, y, w, h) in group_sorted])
    y_max = max([y + h for (x, y, w, h) in group_sorted])

    y2 = max(int(y_min - pad * pad_top_mult), 0)
    y3 = min(int(y_max + pad), H)

    crop_full = img[y2:y3, 0:W]
    return crop_full, y2, y3


def highlight_bbox_to_cropfull_rect(bbox, y2, crop_full_h):
    x, y, w, h = bbox
    x0, x1 = int(x), int(x + w)
    y0, y1 = int(y - y2), int(y + h - y2)
    y0 = max(y0, 0)
    y1 = min(y1, crop_full_h)
    return (x0, y0, x1, y1)


# =========================
# OCR tokens + highlight extraction (너 코드 그대로)
# =========================
def paddle_ocr_tokens(img_bgr, paddle):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    res = paddle.ocr(img_rgb)

    tokens = []
    if res is None:
        return tokens

    if isinstance(res, list) and len(res) == 1 and isinstance(res[0], dict):
        d = res[0]
        texts = d.get("rec_texts") or []
        scores = d.get("rec_scores") or []
        polys = d.get("rec_polys") or d.get("dt_polys") or []

        n = min(len(texts), len(polys))
        for i in range(n):
            text = str(texts[i]).strip()
            if not text:
                continue
            score = float(scores[i]) if i < len(scores) and isinstance(scores[i], (int, float)) else 0.0

            poly = polys[i]
            xs = [int(p[0]) for p in poly]
            ys = [int(p[1]) for p in poly]
            x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)

            tokens.append({"text": text, "rect": (x0, y0, x1, y1), "score": score})

        tokens.sort(key=lambda t: (t["rect"][0], t["rect"][1]))
        return tokens

    return tokens


def _area(rect):
    x0, y0, x1, y1 = rect
    return max(0, x1 - x0) * max(0, y1 - y0)


def _intersect(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    x0 = max(ax0, bx0)
    y0 = max(ay0, by0)
    x1 = min(ax1, bx1)
    y1 = min(ay1, by1)
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def extract_highlight_text_from_tokens(tokens, hrect, coverage_th=0.25, use_center=True):
    hx0, hy0, hx1, hy1 = hrect
    picked = []
    for t in tokens:
        tx0, ty0, tx1, ty1 = t["rect"]

        if use_center:
            cx = (tx0 + tx1) / 2.0
            cy = (ty0 + ty1) / 2.0
            if (hx0 <= cx <= hx1) and (hy0 <= cy <= hy1):
                picked.append(t)
                continue

        inter = _intersect(t["rect"], hrect)
        if inter is None:
            continue
        cov = _area(inter) / max(1, _area(t["rect"]))
        if cov >= coverage_th:
            picked.append(t)

    picked.sort(key=lambda t: (t["rect"][0], t["rect"][1]))
    return " ".join([p["text"] for p in picked]).strip()


def ocr_high_fallback(img_bgr, paddle, easy_reader):
    try:
        toks = paddle_ocr_tokens(img_bgr, paddle)
        txt = " ".join([t["text"] for t in toks]).strip()
        if has_korean(txt):
            return txt
    except:
        pass

    try:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        res = easy_reader.readtext(img_rgb, detail=0)
        return " ".join(res).strip()
    except:
        return ""


# =========================
# 핵심: process_single_page_group
# =========================
def process_single_page_group(
    pdf_path, pages_dir, page_group,
    paddle, easy_reader,
    resnet_model, shape_tf, idx_to_class,
    device,
    dpi=300, min_area=1500, pad=5, pad_top_mult=2
):
    lines = []
    page_info_list = pdf_to_pages(pdf_path, pages_dir, dpi, page_group)

    for page_num, page_path in page_info_list:
        img, bboxes = detect_highlight_bboxes(page_path, min_area)
        if img is None or not bboxes:
            if img is not None:
                del img
            maybe_empty_cache(device)
            continue

        line_groups = group_bboxes_by_line(bboxes)

        for line_id, group in enumerate(line_groups):
            group_sorted = sorted(group, key=lambda b: (b[0], b[1]))

            crop_full, y2, y3 = crop_full_strip_for_group(img, group_sorted, pad=pad, pad_top_mult=pad_top_mult)

            tokens = paddle_ocr_tokens(crop_full, paddle)
            full_text = " ".join([t["text"] for t in tokens]).strip()

            entry = {"page_num": page_num, "line_id": line_id, "full_text": full_text, "items": []}
            crop_full_h = crop_full.shape[0]

            for bbox in group_sorted:
                crop_high = crop_high_only(img, bbox, pad=pad, pad_top_mult=pad_top_mult)
                if crop_high.size == 0:
                    continue

                shape, _ = classify_shape_from_crop_bgr(crop_high, resnet_model, shape_tf, idx_to_class, device)

                hrect = highlight_bbox_to_cropfull_rect(bbox, y2=y2, crop_full_h=crop_full_h)
                highlight_text = extract_highlight_text_from_tokens(tokens, hrect, coverage_th=0.25, use_center=True)

                if (not has_korean(highlight_text)) or (len(highlight_text) < 2):
                    fb = ocr_high_fallback(crop_high, paddle, easy_reader)
                    if has_korean(fb):
                        highlight_text = fb

                if (not has_korean(highlight_text)) or (len(highlight_text) < 2):
                    highlight_text = full_text

                entry["items"].append({"shape": shape, "bbox_raw": bbox, "highlight_text": highlight_text})

                del crop_high
                maybe_empty_cache(device)

            if entry["items"]:
                lines.append(entry)

            del crop_full
            if (line_id + 1) % 8 == 0:
                maybe_empty_cache(device)

        del img
        maybe_empty_cache(device)

    return lines
