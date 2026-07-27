#!/usr/bin/env python3
"""Data helpers for OS-Genesis Android Control experiments."""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
BACKBONE_PATH = Path(
    os.environ.get(
        "TOKMEM_BACKBONE",
        ROOT / "workspace/models/Qwen3-VL-4B-Instruct",
    )
)
BASE_TRAIN_JSONL = ROOT / "OS-Genesis-mobile-data/os_genesis_ac_training_data.jsonl"
TOKMEM_TRAIN_JSONL = ROOT / "OS-Genesis-mobile-data/train_ac_tokmem.jsonl"
TRAIN_IMAGE_DIR = ROOT / "OS-Genesis-mobile-data/os_genesis_mobile_screenshots"
EVAL_ROOT = ROOT / "OS-Genesis/evaluation"
EVAL_JSON_DIR = EVAL_ROOT / "eval_json_files"
AC_HIGH_JSONL = EVAL_JSON_DIR / "ac_high_processing.jsonl"
AC_LOW_JSONL = EVAL_JSON_DIR / "ac_low_processing.jsonl"
AC_GT_JSONL = EVAL_JSON_DIR / "android_control_test_data.jsonl"
AC_SUBSPLITS_JSON = EVAL_JSON_DIR / "android_control_test_subsplits.json"
EVAL_IMAGE_DIR = EVAL_ROOT / "android_control/screenshots"
AC_EVAL_SCRIPT = EVAL_ROOT / "android_control/ac_eval.py"
EXPERIMENTS_DIR = ROOT / "experiments"

AC_ACTION_TYPES = (
    "click",
    "type",
    "scroll",
    "open_app",
    "navigate_back",
    "long_press",
    "wait",
)
TOKMEM_TOKENS = tuple(f"<MEM_{name}>" for name in AC_ACTION_TYPES)
FLAT12_TOKENS = (
    "<MEM_click_select>",
    "<MEM_click_confirm>",
    "<MEM_click_focus_input>",
    "<MEM_click_navigate>",
    "<MEM_type_search>",
    "<MEM_type_form>",
    "<MEM_scroll_explore>",
    "<MEM_scroll_navigate>",
    "<MEM_open_app>",
    "<MEM_navigate_back>",
    "<MEM_wait>",
    "<MEM_long_press>",
)
BANK_ACT_TOKENS = tuple(f"<ACT_{name}>" for name in AC_ACTION_TYPES)
# The requested bank schema says "7 ACT + 5 ROLE", but the requested
# rules contain 6 distinct roles. Keep the semantic roles explicit.
BANK_ROLE_TOKENS = (
    "<ROLE_select>",
    "<ROLE_confirm>",
    "<ROLE_enter>",
    "<ROLE_navigate>",
    "<ROLE_search>",
    "<ROLE_explore>",
)
BANK12_TOKENS = BANK_ACT_TOKENS + BANK_ROLE_TOKENS
TOKEN_SCHEMES = {
    "tokmem": TOKMEM_TOKENS,
    "flat12": FLAT12_TOKENS,
    "bank12": BANK12_TOKENS,
}

MEM_TOKEN_RE = re.compile(r"<(?:MEM|ACT|ROLE)_[^>]+>")
MEM_PREFIX_RE = re.compile(r"^(?:(?:<(?:MEM|ACT|ROLE)_[^>]+>))+")
MEM_RE = re.compile(r"^(<MEM_([^>]+)>)")
ACTION_JSON_RE = re.compile(r"action:\s*(\{.*?\})\s*$", re.S)
ACTION_TYPE_RE = re.compile(r'"action_type"\s*:\s*"([^"]+)"')


@dataclass(frozen=True)
class ACSample:
    """A single AC training or evaluation item."""

    item_id: Any
    image: str
    image_path: Path
    prompt: str
    target: Optional[str]
    task_variant: str
    raw: Dict[str, Any]

    @property
    def has_target(self) -> bool:
        return self.target is not None


def read_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, records: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def resolve_train_image(image: str) -> Path:
    return TRAIN_IMAGE_DIR / Path(image).name


def resolve_eval_image(image: str) -> Path:
    # Eval JSONL stores android_control/screenshots/episode_*.png.
    return EVAL_IMAGE_DIR / Path(image).name


def task_variant_from_record(record: Dict[str, Any]) -> str:
    rec_id = str(record.get("id", ""))
    prompt = record.get("conversations", [{}])[0].get("value", "")
    if "task1" in rec_id:
        return "task1_hl"
    if "task3" in rec_id:
        return "task3_ll"
    if "low-level thought" in prompt.lower():
        return "task3_ll"
    return "task1_hl"


def tokmem_tokens_for_mode(mode: str) -> Tuple[str, ...]:
    if mode not in TOKEN_SCHEMES:
        raise ValueError(f"unknown token scheme: {mode}")
    return TOKEN_SCHEMES[mode]


def extract_mem_tokens(text: str) -> List[str]:
    match = MEM_PREFIX_RE.match(text or "")
    if not match:
        return []
    return MEM_TOKEN_RE.findall(match.group(0))


def strip_mem_token(text: str) -> str:
    return MEM_PREFIX_RE.sub("", text or "", count=1)


def extract_mem_token(text: str) -> Optional[str]:
    match = MEM_RE.match(text or "")
    return match.group(1) if match else None


def extract_mem_action(text: str) -> Optional[str]:
    tokens = extract_mem_tokens(text)
    if not tokens:
        return None
    first = tokens[0]
    if first.startswith("<MEM_"):
        body = first[len("<MEM_") : -1]
        for action_type in AC_ACTION_TYPES:
            if body == action_type or body.startswith(action_type + "_"):
                return action_type
        return body
    if first.startswith("<ACT_"):
        return first[len("<ACT_") : -1]
    return None


def extract_mem_role(text: str) -> Optional[str]:
    tokens = extract_mem_tokens(text)
    for token in tokens:
        if token.startswith("<ROLE_"):
            return token[len("<ROLE_") : -1]
        if token.startswith("<MEM_"):
            body = token[len("<MEM_") : -1]
            for action_type in AC_ACTION_TYPES:
                prefix = action_type + "_"
                if body.startswith(prefix):
                    role = body[len(prefix) :]
                    if action_type == "click" and role == "focus_input":
                        return "enter"
                    if action_type == "type" and role == "form":
                        return "enter"
                    return role
    return None


def extract_action_json(text: str) -> Tuple[Optional[Dict[str, Any]], str]:
    """Best-effort action JSON extraction.

    Returns (action_dict, parse_method). The regex fallback is deliberately
    limited to action_type; it keeps known malformed quote examples usable for
    routing statistics without pretending the full action payload is valid.
    """

    text = text or ""
    match = ACTION_JSON_RE.search(text)
    raw = match.group(1) if match else None
    if raw is None:
        json_match = re.search(r"\{.*?\}", text, flags=re.S)
        raw = json_match.group(0) if json_match else ""
    for strict in (True, False):
        try:
            obj = json.loads(raw, strict=strict)
            if isinstance(obj, dict):
                return obj, "json"
        except Exception:
            pass
    try:
        obj = ast.literal_eval(raw)
        if isinstance(obj, dict):
            return obj, "ast"
    except Exception:
        pass
    action_type = ACTION_TYPE_RE.search(raw)
    if action_type:
        return {"action_type": action_type.group(1)}, "regex_action_type"
    return None, "fail"


def parse_record(record: Dict[str, Any], image_root: str = "train") -> ACSample:
    conversations = record.get("conversations") or []
    if len(conversations) < 1:
        raise ValueError(f"record has no conversations: {record.get('id')}")
    prompt = conversations[0].get("value", "")
    target = None
    if len(conversations) > 1:
        target = conversations[1].get("value")
    image = record.get("image", "")
    if image_root == "train":
        image_path = resolve_train_image(image)
    elif image_root == "eval":
        image_path = resolve_eval_image(image)
    else:
        image_path = Path(image)
    return ACSample(
        item_id=record.get("id"),
        image=image,
        image_path=image_path,
        prompt=prompt,
        target=target,
        task_variant=task_variant_from_record(record),
        raw=record,
    )


def load_ac_samples(
    jsonl_path: Path,
    image_root: str,
    limit: Optional[int] = None,
    drop_non_ac_actions: bool = False,
    require_images: bool = True,
) -> List[ACSample]:
    samples: List[ACSample] = []
    for record in read_jsonl(Path(jsonl_path)):
        sample = parse_record(record, image_root=image_root)
        if drop_non_ac_actions and sample.target:
            action, _ = extract_action_json(sample.target)
            if not action or action.get("action_type") not in AC_ACTION_TYPES:
                continue
        if require_images and not sample.image_path.exists():
            raise FileNotFoundError(f"missing image for {sample.item_id}: {sample.image_path}")
        samples.append(sample)
        if limit is not None and len(samples) >= limit:
            break
    return samples


def split_image_prompt(prompt: str) -> Tuple[str, str]:
    if "<image>" not in prompt:
        return "", prompt
    before, after = prompt.split("<image>", 1)
    return before, after


def build_user_content(prompt: str, image_path: Path) -> List[Dict[str, Any]]:
    before, after = split_image_prompt(prompt)
    content: List[Dict[str, Any]] = []
    if before:
        content.append({"type": "text", "text": before})
    content.append({"type": "image", "image": str(image_path)})
    if after:
        content.append({"type": "text", "text": after})
    return content


def build_messages(sample: ACSample, include_assistant: bool) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = [
        {"role": "user", "content": build_user_content(sample.prompt, sample.image_path)}
    ]
    if include_assistant:
        if sample.target is None:
            raise ValueError("include_assistant=True requires sample.target")
        messages.append({"role": "assistant", "content": [{"type": "text", "text": sample.target}]})
    return messages


def build_generation_messages(prompt: str, image_path: Path) -> List[Dict[str, Any]]:
    return [{"role": "user", "content": build_user_content(prompt, image_path)}]


def image_size(path: Path) -> Tuple[int, int]:
    with Image.open(path) as image:
        return image.size


class QwenACDataset:
    def __init__(self, samples: Sequence[ACSample]):
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> ACSample:
        return self.samples[index]


class QwenVLDataCollator:
    """Builds Qwen-VL batches with labels masked to assistant tokens only."""

    def __init__(self, processor: Any):
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)

    def _vision_inputs(self, messages: List[Dict[str, Any]]) -> Tuple[List[Any], List[Any]]:
        from qwen_vl_utils import process_vision_info

        image_inputs, video_inputs = process_vision_info(messages)
        return image_inputs or [], video_inputs or []

    def __call__(self, features: Sequence[ACSample]) -> Dict[str, Any]:
        full_texts: List[str] = []
        all_images: List[Any] = []
        all_videos: List[Any] = []
        prompt_lens: List[int] = []

        for sample in features:
            prompt_messages = build_messages(sample, include_assistant=False)
            full_messages = build_messages(sample, include_assistant=True)
            prompt_text = self.processor.apply_chat_template(
                prompt_messages, tokenize=False, add_generation_prompt=True
            )
            full_text = self.processor.apply_chat_template(
                full_messages, tokenize=False, add_generation_prompt=False
            )
            images, videos = self._vision_inputs(prompt_messages)
            prompt_inputs = self.processor(
                text=[prompt_text],
                images=images or None,
                videos=videos or None,
                padding=False,
                return_tensors="pt",
            )
            prompt_lens.append(int(prompt_inputs["input_ids"].shape[-1]))
            full_texts.append(full_text)
            all_images.extend(images)
            all_videos.extend(videos)

        batch = self.processor(
            text=full_texts,
            images=all_images or None,
            videos=all_videos or None,
            padding=True,
            return_tensors="pt",
        )
        labels = batch["input_ids"].clone()
        labels[batch["attention_mask"] == 0] = -100

        padding_side = getattr(self.tokenizer, "padding_side", "right")
        seq_width = int(labels.shape[-1])
        for row, prompt_len in enumerate(prompt_lens):
            actual_len = int(batch["attention_mask"][row].sum().item())
            start = seq_width - actual_len if padding_side == "left" else 0
            end = min(start + prompt_len, seq_width)
            labels[row, start:end] = -100
        batch["labels"] = labels
        return batch


def build_generation_inputs(processor: Any, sample: ACSample) -> Dict[str, Any]:
    from qwen_vl_utils import process_vision_info

    messages = build_generation_messages(sample.prompt, sample.image_path)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    return processor(
        text=[text],
        images=image_inputs or None,
        videos=video_inputs or None,
        padding=True,
        return_tensors="pt",
    )


def normalize_pred_for_ac_eval(text: str) -> Tuple[str, Optional[Dict[str, Any]]]:
    stripped = strip_mem_token(text or "").strip()
    action, _ = extract_action_json(stripped)
    if action and "action_type" in action:
        action_type = action.get("action_type")
        if action_type in {"type", "input_text"}:
            action.setdefault("text", "")
        elif action_type == "scroll":
            action.setdefault("direction", "")
        elif action_type in {"click", "long_press", "dismiss", "get_text"}:
            action.setdefault("x", -100)
            action.setdefault("y", -100)
        return "action: " + json.dumps(action, ensure_ascii=False, separators=(",", ":")), action
    return stripped, None


def describe_first_records() -> None:
    for label, path in [("tokmem", TOKMEM_TRAIN_JSONL), ("base", BASE_TRAIN_JSONL)]:
        print("=" * 100)
        print(label, path)
        for i, record in zip(range(2), read_jsonl(path)):
            print("-" * 100)
            print(f"sample {i + 1}")
            print(json.dumps(record, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl", type=Path, default=TOKMEM_TRAIN_JSONL)
    parser.add_argument("--image-root", choices=["train", "eval"], default="train")
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    samples = load_ac_samples(args.jsonl, args.image_root, limit=args.limit, require_images=True)
    for sample in samples:
        action, method = extract_action_json(sample.target or "")
        print(
            json.dumps(
                {
                    "id": sample.item_id,
                    "variant": sample.task_variant,
                    "image": str(sample.image_path),
                    "target_prefix": (sample.target or "")[:80],
                    "mem": extract_mem_token(sample.target or ""),
                    "action": action,
                    "parse_method": method,
                    "image_size": image_size(sample.image_path),
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
