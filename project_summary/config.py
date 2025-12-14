# project_summary/config.py
from pathlib import Path

# ---------- Paths ----------
APP_DIR = Path(__file__).resolve().parent  # .../project_summary
RESNET_PATH = APP_DIR / "models" / "shape_classifier_resnet18_mask.pth"

# ---------- Extract config ----------
DPI = 300
MIN_AREA = 1500
PAD = 5
PAD_TOP_MULT = 2

# ---------- LLM config ----------
MAX_INPUT_TOKENS = 12000
MAX_OUTPUT_TOKENS = 700
TEMPERATURE = 0.0
SHOW_COST = False
