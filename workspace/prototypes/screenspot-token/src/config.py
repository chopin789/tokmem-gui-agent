"""
Phase 1 configuration: 6-token TokMem for GUI grounding.

Token design follows ScreenSpot's natural categorization:
  platform (web / mobile / desktop) × element_type (text / icon) = 6 tokens
"""

# ── Memory tokens ─────────────────────────────────────────────────────────
# 4 tokens: platform(web/mobile) × element_type(text/icon)
# Desktop excluded: no SeeClick training data available.
PROCEDURE_TOKENS = [
    "<MEM_web_text>",
    "<MEM_web_icon>",
    "<MEM_mobile_text>",
    "<MEM_mobile_icon>",
]

# ScreenSpot data_source → canonical platform
PLATFORM_MAP = {
    "web":     "web",
    "ios":     "mobile",
    "android": "mobile",
    "windows": "desktop",
    "macos":   "desktop",
}

# ScreenSpot data_type → canonical element_type
ELEMENT_TYPE_MAP = {
    "text": "text",
    "icon": "icon",
}


def get_token(platform: str, element_type: str) -> str:
    """Return the procedure token for (platform, element_type) pair."""
    return f"<MEM_{platform}_{element_type}>"


# ── Model ─────────────────────────────────────────────────────────────────
MODEL_NAME = "Qwen/Qwen2.5-VL-3B-Instruct"

# Image resolution limits (controls VRAM)
MIN_PIXELS = 28 * 28
MAX_PIXELS = 512 * 512   # ~512px side; grounding needs reasonable resolution

# ── Training ──────────────────────────────────────────────────────────────
TRAIN_N_SAMPLES = 20_000   # samples to draw from SeeClick
TRAIN_SEED = 42

LR = 5e-3                  # TokMem default
WEIGHT_DECAY = 0.0
NUM_EPOCHS = 3
BATCH_SIZE = 1             # per-GPU; use gradient_accumulation for effective batch
GRAD_ACCUM = 8             # effective batch = 8
WARMUP_RATIO = 0.1
LOG_INTERVAL = 50
VAL_INTERVAL = 500

# ── Data paths ────────────────────────────────────────────────────────────
import os
_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR       = os.path.join(_BASE, "data")
SEECLICK_DIR   = os.path.join(DATA_DIR, "seeclick")    # local SeeClick cache
SCREENSPOT_DIR = os.path.join(DATA_DIR, "screenspot")  # ScreenSpot parquet files
OUTPUTS_DIR    = os.path.join(_BASE, "outputs")
