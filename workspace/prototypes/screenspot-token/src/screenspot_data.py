"""
SeeClick data loading for TokMem Phase 1 (grounding experiment).

Data sources and their platform/element_type mapping:
  widget_captioning.json  → mobile / text
  ricosca.json            → mobile / icon  (heuristic from instruction)
  web_annotations.json    → web   / text or icon  (from data_type field)

Output format per sample:
  {image_path, instruction, center_x, center_y (0-1), platform, element_type, mem_token}
"""

import json
import math
import os
import random
import re
from typing import List, Dict, Optional

import torch
from PIL import Image
from torch.utils.data import Dataset

# ── Native Qwen2.5-VL grounding format ─────────────────────────────────────

# Max pixels for training — must match eval setting in run_screenspot.py.
# 1280 × 28 × 28 ≈ 1 M pixels.  Keeps large web/mobile screenshots at a
# resolution where the model outputs accurate pixel coords.
MAX_PIXELS_NATIVE = 1280 * 28 * 28

# Native grounding prompt (no system prompt — matches base model pretraining).
NATIVE_GROUNDING_TEMPLATE = (
    "Please provide the bounding box coordinate of the region this sentence describes: {instruction}"
)


def _smart_resize(height: int, width: int, factor: int = 28,
                  min_pixels: int = 784, max_pixels: int = MAX_PIXELS_NATIVE) -> tuple:
    """Replicate Qwen2.5-VL processor image-resize logic.

    Returns (proc_h, proc_w) in pixels, both multiples of `factor` (28).
    Multiply by 14/28 to get ViT patch counts (image_grid_thw units × 14).
    """
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar  # (proc_h, proc_w) in pixels

# ── Constants ──────────────────────────────────────────────────────────────

PROCEDURE_TOKENS = [
    "<MEM_web_text>",
    "<MEM_web_icon>",
    "<MEM_mobile_text>",
    "<MEM_mobile_icon>",
]

# ScreenSpot data_source → platform
SCREENSPOT_PLATFORM_MAP = {
    "web":     "web",
    "tool":    "web",
    "shop":    "web",
    "gitlab":  "web",
    "forum":   "web",
    "ios":     "mobile",
    "android": "mobile",
    "macos":   "desktop",
    "windows": "desktop",
}

# Keywords that suggest icon element (applied to RICOSCA which has no explicit type)
_ICON_KEYWORDS = re.compile(
    r"\b(icon|image|logo|photo|picture|thumbnail|avatar|button|checkbox|radio|toggle|star|heart|flag)\b",
    re.IGNORECASE,
)


def _infer_element_type_from_instruction(instruction: str) -> str:
    """Heuristic: if instruction mentions visual/interactive icon elements → 'icon', else 'text'."""
    return "icon" if _ICON_KEYWORDS.search(instruction) else "text"


def _bbox_to_center(bbox: List[float]):
    """Convert [left, top, right, bottom] (0-1) to (cx, cy) (0-1)."""
    cx = (bbox[0] + bbox[2]) / 2.0
    cy = (bbox[1] + bbox[3]) / 2.0
    return cx, cy


def _load_widget_captioning(json_path: str, image_dir: str) -> List[Dict]:
    """101k mobile text samples from Widget Captioning dataset."""
    with open(json_path) as f:
        data = json.load(f)

    samples = []
    for item in data:
        img_path = os.path.join(image_dir, item["img_filename"])
        if not os.path.exists(img_path):
            continue
        bbox = list(item["bbox"])  # [x1, y1, x2, y2] in 0-1
        cx, cy = _bbox_to_center(bbox)
        samples.append({
            "image_path": img_path,
            "instruction": item["instruction"],
            "bbox":        bbox,
            "center_x":    cx,
            "center_y":    cy,
            "platform":    "mobile",
            "element_type": "text",
            "mem_token":   "<MEM_mobile_text>",
        })
    return samples


def _load_ricosca(json_path: str, image_dir: str) -> List[Dict]:
    """173k mobile samples from RICOSCA. element_type inferred from instruction."""
    with open(json_path) as f:
        data = json.load(f)

    samples = []
    for item in data:
        img_path = os.path.join(image_dir, item["img_filename"])
        if not os.path.exists(img_path):
            continue
        bbox = list(item["bbox"])
        cx, cy = _bbox_to_center(bbox)
        etype = _infer_element_type_from_instruction(item["instruction"])
        samples.append({
            "image_path": img_path,
            "instruction": item["instruction"],
            "bbox":        bbox,
            "center_x":    cx,
            "center_y":    cy,
            "platform":    "mobile",
            "element_type": etype,
            "mem_token":   f"<MEM_mobile_{etype}>",
        })
    return samples


def _load_web_annotations(json_path: str, image_dir: str) -> List[Dict]:
    """271k web samples. Each JSON item may have multiple elements."""
    with open(json_path) as f:
        data = json.load(f)

    samples = []
    for item in data:
        img_path = os.path.join(image_dir, item["img_filename"])
        if not os.path.exists(img_path):
            continue
        for elem in item.get("elements", []):
            raw_type = elem.get("data_type", "text")
            # SeeClick uses "hover" for interactive/icon elements
            etype = "icon" if raw_type == "hover" else "text"
            bbox = list(elem["bbox"])
            cx, cy = _bbox_to_center(bbox)
            samples.append({
                "image_path": img_path,
                "instruction": elem["instruction"],
                "bbox":        bbox,
                "center_x":    cx,
                "center_y":    cy,
                "platform":    "web",
                "element_type": etype,
                "mem_token":   f"<MEM_web_{etype}>",
            })
    return samples


def load_seeclick_samples(
    data_dir: str,
    n_total: int = 2000,
    seed: int = 42,
) -> List[Dict]:
    """Load SeeClick samples, balanced across 4 categories (500 each by default).

    Desktop has no SeeClick data; only web + mobile are included.
    If any pool has fewer than n_per_cat samples, all categories are capped
    to the smallest pool and a warning is printed.
    """
    rng = random.Random(seed)

    # Actual subdirectory layout after unzip
    rico_dir = os.path.join(data_dir, "rico_images", "combined")
    web_dir  = os.path.join(data_dir, "web_images", "cpfs01", "user",
                            "chengkanzhi", "seeclick_web_imgs_part")

    wc_path   = os.path.join(data_dir, "widget_captioning.json")
    rico_path = os.path.join(data_dir, "ricosca.json")
    web_path  = os.path.join(data_dir, "web_annotations.json")

    n_per_cat = n_total // 4  # 4 categories

    # --- Mobile text (Widget Captioning) ---
    print("Loading Widget Captioning (mobile text)...")
    mobile_text = _load_widget_captioning(wc_path, rico_dir)
    print(f"  {len(mobile_text)} samples found")

    # --- Mobile icon (RICOSCA, filter by heuristic) ---
    print("Loading RICOSCA (mobile icon)...")
    ricosca_all = _load_ricosca(rico_path, rico_dir)
    mobile_icon = [s for s in ricosca_all if s["element_type"] == "icon"]
    print(f"  {len(mobile_icon)} icon samples found")

    # --- Web text + icon ---
    print("Loading Web Annotations (web text + icon)...")
    web_all  = _load_web_annotations(web_path, web_dir)
    web_text = [s for s in web_all if s["element_type"] == "text"]
    web_icon = [s for s in web_all if s["element_type"] == "icon"]
    print(f"  {len(web_text)} web_text, {len(web_icon)} web_icon samples found")

    # --- Pool size safety check ---
    pools = {
        "mobile_text": mobile_text,
        "mobile_icon": mobile_icon,
        "web_text":    web_text,
        "web_icon":    web_icon,
    }
    print("\nPool sizes:")
    for name, pool in pools.items():
        print(f"  {name}: {len(pool)}")

    min_pool = min(len(p) for p in pools.values())
    if min_pool < n_per_cat:
        print(f"WARNING: smallest pool has {min_pool} samples (< {n_per_cat}). "
              f"Capping all categories to {min_pool}.")
        n_per_cat = min_pool

    # --- Sample each category ---
    def sample(pool, n):
        rng.shuffle(pool)
        return pool[:n]

    selected = (
        sample(mobile_text, n_per_cat)
        + sample(mobile_icon, n_per_cat)
        + sample(web_text,   n_per_cat)
        + sample(web_icon,   n_per_cat)
    )
    rng.shuffle(selected)

    # Print final distribution
    from collections import Counter
    dist = Counter(s["mem_token"] for s in selected)
    print(f"\nFinal training set ({len(selected)} samples):")
    for tok in PROCEDURE_TOKENS:
        print(f"  {tok}: {dist.get(tok, 0)}")

    return selected


# ── PyTorch Dataset ────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a GUI agent. Given a screenshot and a task instruction, "
    "output ONLY the center coordinates of the target UI element as (x, y) "
    "where x and y are integers in the range 0-1000. "
    "Do not output any other text."
)

USER_TEMPLATE = (
    'In the screenshot, find the UI element for the task: "{instruction}". '
    "Output only its center as (x, y) in 0-1000 scale."
)


class GroundingDataset(Dataset):
    """Training dataset for TokMem grounding.

    Each sample produces:
      input_ids, attention_mask, labels, pixel_values, image_grid_thw

    Loss mask: only assistant turn is unmasked (mem_token + coords + im_end).
    """

    def __init__(self, samples: List[Dict], processor, max_length: int = 1024):
        self.samples = samples
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]

        # Build conversation
        cx_str = f"{s['center_x'] * 1000:.0f}"
        cy_str = f"{s['center_y'] * 1000:.0f}"
        assistant_text = f"{s['mem_token']}({cx_str}, {cy_str})"

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": s["image_path"]},
                    {"type": "text", "text": USER_TEMPLATE.format(instruction=s["instruction"])},
                ],
            },
            {"role": "assistant", "content": assistant_text},
        ]

        # Apply chat template (without generation prompt — we include the full answer)
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )

        try:
            image = Image.open(s["image_path"]).convert("RGB")
        except Exception:
            # Return None to be filtered by collate_fn
            return None

        inputs = self.processor(
            text=[text],
            images=[image],
            return_tensors="pt",
            padding=False,
        )

        input_ids      = inputs["input_ids"][0]
        attention_mask = inputs["attention_mask"][0]
        pixel_values   = inputs.get("pixel_values")
        image_grid_thw = inputs.get("image_grid_thw")

        # Truncate
        if len(input_ids) > self.max_length:
            input_ids      = input_ids[: self.max_length]
            attention_mask = attention_mask[: self.max_length]

        # Build labels: mask everything except assistant turn
        # The assistant turn is the last segment after <|im_start|>assistant\n
        labels = input_ids.clone()
        assistant_start_id = self.tokenizer.convert_tokens_to_ids("<|im_start|>")
        assistant_token_id = self.tokenizer.encode("assistant", add_special_tokens=False)[0]

        # Find last occurrence of <|im_start|>assistant
        mask_up_to = len(input_ids)  # default: mask all (safety fallback)
        for i in range(len(input_ids) - 1, 0, -1):
            if (input_ids[i - 1] == assistant_start_id
                    and input_ids[i] == assistant_token_id):
                # The assistant content starts after "\n" (one more token)
                mask_up_to = i + 2  # skip "assistant" + "\n"
                break

        labels[:mask_up_to] = -100

        return {
            "input_ids":      input_ids,
            "attention_mask": attention_mask,
            "labels":         labels,
            "pixel_values":   pixel_values,
            "image_grid_thw": image_grid_thw,
        }


def collate_fn(batch):
    """Pad a batch of variable-length grounding samples.

    Note: batch_size=1 is assumed for vision tensors (pixel_values / image_grid_thw).
    Qwen2.5-VL encodes each image independently so multi-image batching requires
    special handling not needed here.
    """
    batch = [b for b in batch if b is not None]
    if not batch:
        return None

    from torch.nn.utils.rnn import pad_sequence

    # Qwen2.5-VL pad_token_id = 151643 (<|endoftext|>), not 0
    PAD_ID = 151643
    input_ids      = pad_sequence([b["input_ids"] for b in batch],      batch_first=True, padding_value=PAD_ID)
    attention_mask = pad_sequence([b["attention_mask"] for b in batch], batch_first=True, padding_value=0)
    labels         = pad_sequence([b["labels"] for b in batch],         batch_first=True, padding_value=-100)

    # Vision tensors: valid only for batch_size=1 (current training config)
    pixel_values   = batch[0].get("pixel_values")
    image_grid_thw = batch[0].get("image_grid_thw")

    return {
        "input_ids":      input_ids,
        "attention_mask": attention_mask,
        "labels":         labels,
        "pixel_values":   pixel_values,
        "image_grid_thw": image_grid_thw,
    }


# ── Native-format dataset ─────────────────────────────────────────────────

class NativeGroundingDataset(GroundingDataset):
    """Training dataset using Qwen2.5-VL native bbox_2d grounding format.

    User prompt  : NATIVE_GROUNDING_TEMPLATE  (no system prompt)
    Assistant out: [{"bbox_2d":[x1,y1,x2,y2],"label":"..."}]  (JSON, pixel coords)
                   For TokMem: <MEM_token> prepended before JSON.

    Coordinates are in processed-image pixel space (proc_h, proc_w from
    _smart_resize), matching what the base model natively outputs and what
    run_inference(use_native_format=True) normalises by image_grid_thw × 14.

    Uses the full bbox [x1,y1,x2,y2] (not degenerate point) to match the
    base model's pretrained output distribution.  The JSON is wrapped in
    markdown ```json fences and pretty-printed with tab indentation to match
    the exact token sequence the base model was pretrained to emit.
    """

    def __init__(self, samples: List[Dict], processor, max_length: int = 1024,
                 use_mem_token: bool = True, max_pixels: int = MAX_PIXELS_NATIVE):
        super().__init__(samples, processor, max_length)
        self.use_mem_token = use_mem_token
        self.max_pixels    = max_pixels

    @staticmethod
    def _open_image(s):
        """Load PIL image from either a file path or in-memory ScreenSpot record."""
        import io
        if s.get("image_path"):
            return Image.open(s["image_path"]).convert("RGB")
        raw = s["image"]
        if isinstance(raw, dict):
            return Image.open(io.BytesIO(raw["bytes"])).convert("RGB")
        if isinstance(raw, (bytes, bytearray)):
            return Image.open(io.BytesIO(raw)).convert("RGB")
        if hasattr(raw, "convert"):
            return raw.convert("RGB")
        return raw

    def __getitem__(self, idx):
        s = self.samples[idx]

        try:
            image = self._open_image(s)
        except Exception:
            return None

        # Processed image pixel dimensions (mirrors processor internals)
        proc_h, proc_w = _smart_resize(
            image.height, image.width, factor=28,
            min_pixels=28 * 28, max_pixels=self.max_pixels,
        )

        # Convert full bbox (0-1) to pixel coords in processed image space
        bbox = s["bbox"]  # [x1, y1, x2, y2] in 0-1 normalised
        x1 = max(0, round(bbox[0] * proc_w))
        y1 = max(0, round(bbox[1] * proc_h))
        x2 = min(proc_w - 1, round(bbox[2] * proc_w))
        y2 = min(proc_h - 1, round(bbox[3] * proc_h))
        # Guarantee x2 >= x1, y2 >= y1
        x2 = max(x1, x2); y2 = max(y1, y2)

        item = {"bbox_2d": [x1, y1, x2, y2], "label": s["instruction"]}
        inner = json.dumps(item, ensure_ascii=False)
        # Native Qwen2.5-VL grounding format: markdown-fenced, tab-indented JSON.
        bbox_json = f"```json\n[\n\t{inner}\n]\n```"

        # Assistant text (mem_token optional, then native JSON)
        prefix = s["mem_token"] if self.use_mem_token else ""
        assistant_text = f"{prefix}{bbox_json}"

        # Build messages — pass PIL image directly so processor can handle both
        # file-path and in-memory (ScreenSpot parquet) sources uniformly.
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text",  "text":  NATIVE_GROUNDING_TEMPLATE.format(
                        instruction=s["instruction"])},
                ],
            },
            {"role": "assistant", "content": assistant_text},
        ]

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )

        inputs = self.processor(
            text=[text],
            images=[image],
            return_tensors="pt",
            padding=False,
        )

        input_ids      = inputs["input_ids"][0]
        attention_mask = inputs["attention_mask"][0]
        pixel_values   = inputs.get("pixel_values")
        image_grid_thw = inputs.get("image_grid_thw")

        if len(input_ids) > self.max_length:
            input_ids      = input_ids[: self.max_length]
            attention_mask = attention_mask[: self.max_length]

        # Loss mask: only assistant turn
        labels = input_ids.clone()
        assistant_start_id = self.tokenizer.convert_tokens_to_ids("<|im_start|>")
        assistant_token_id = self.tokenizer.encode("assistant", add_special_tokens=False)[0]
        mask_up_to = len(input_ids)
        for i in range(len(input_ids) - 1, 0, -1):
            if (input_ids[i - 1] == assistant_start_id
                    and input_ids[i] == assistant_token_id):
                mask_up_to = i + 2  # skip "assistant" + "\n"
                break
        labels[:mask_up_to] = -100

        return {
            "input_ids":      input_ids,
            "attention_mask": attention_mask,
            "labels":         labels,
            "pixel_values":   pixel_values,
            "image_grid_thw": image_grid_thw,
        }
