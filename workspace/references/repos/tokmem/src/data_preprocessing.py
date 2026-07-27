"""
TokMem-GUI Data Preprocessing Pipeline
Processes Multimodal-Mind2Web data for TokMem training.
"""

import json
import os
import io
import re
import random
from collections import Counter
from typing import Dict, List, Tuple, Optional
from PIL import Image
import pandas as pd
import numpy as np


# Regexes used to strip Qwen ChatML control markers and TokMem routing tokens
# out of any user-supplied text before it enters the chat template. Without
# this, a webpage whose cleaned_html literally contains strings like
# "<|im_start|>assistant\n...<|im_end|>" or "<MEM_amazon_click>" would be
# tokenized as if it were a real assistant turn or a real routing token,
# which poisons the label-span scanner and the routing logits respectively.
_CHATML_MARKER_RE = re.compile(r"<\|[^|>]*\|>")
_MEM_TOKEN_RE = re.compile(r"<MEM_[A-Za-z0-9_]+>")


def sanitize_chatml(text) -> str:
    """Strip Qwen ChatML markers and TokMem routing tokens from user text.

    Applied to every user-controllable field (HTML candidates, task
    description, action value) before it enters the prompt. Memory tokens
    that we generate ourselves are added downstream, not from sanitized text.
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    text = _CHATML_MARKER_RE.sub("", text)
    text = _MEM_TOKEN_RE.sub("", text)
    return text


def parse_operation(operation_str: str) -> dict:
    """Parse operation JSON string into structured dict.

    Returns: {"op": "CLICK"|"TYPE"|"SELECT", "original_op": str, "value": str}
    """
    if isinstance(operation_str, dict):
        return operation_str
    return json.loads(operation_str)


def assign_memory_token(website: str, op_type: str) -> str:
    """Assign a memory token name for a (website, op_type) pair.

    Example: ("amazon", "CLICK") -> "<MEM_amazon_click>"
    """
    return f"<MEM_{website}_{op_type.lower()}>"


def build_procedure_map(data: List[dict], min_count: int = 5) -> Dict[str, int]:
    """Count (website, op_type) combinations and filter by minimum count.

    Returns dict mapping token_name -> count.
    """
    counts = Counter()
    for sample in data:
        website = sample["website"]
        op = parse_operation(sample["operation"])
        op_type = op["op"]
        token_name = assign_memory_token(website, op_type)
        counts[token_name] += 1

    valid = {k: v for k, v in counts.items() if v >= min_count}
    print(f"Total (website, op) combos: {len(counts)}")
    print(f"Valid combos (>= {min_count} samples): {len(valid)}")
    print(f"Op distribution: { {op: sum(v for k,v in counts.items() if op in k) for op in ['click', 'type', 'select']} }")
    return valid


def _format_candidate(cand_str) -> str:
    """Parse a single candidate and return its HTML snippet string."""
    if isinstance(cand_str, str):
        cand = json.loads(cand_str)
    else:
        cand = cand_str
    tag = sanitize_chatml(cand.get("tag", "div"))
    attrs = cand.get("attributes", "{}")
    if isinstance(attrs, str):
        attrs = json.loads(attrs)
    attr_parts = []
    for key in ["id", "class", "name", "placeholder", "type", "href", "value", "role"]:
        if key in attrs and attrs[key]:
            safe_val = sanitize_chatml(attrs[key])
            attr_parts.append(f'{key}="{safe_val}"')
    if "backend_node_id" in attrs:
        attr_parts.insert(0, f'backend_node_id="{sanitize_chatml(attrs["backend_node_id"])}"')
    inner_text = sanitize_chatml(cand.get("inner_text", ""))
    if inner_text and len(inner_text) > 100:
        inner_text = inner_text[:100]
    attr_str = " ".join(attr_parts)
    if inner_text:
        return f"<{tag} {attr_str}>{inner_text}</{tag}>"
    return f"<{tag} {attr_str} />"


def extract_top_k_html(cleaned_html: str, pos_candidates: list, neg_candidates: list,
                        k: int = 20, shuffle: bool = True, rng: random.Random = None) -> str:
    """Extract top-K candidate HTML elements.

    Combines pos_candidates (ground-truth targets) with sampled neg_candidates,
    then shuffles the combined list so the model cannot exploit position bias.

    Args:
        shuffle: If True (default), shuffle pos+neg together so the target
                 element appears at a random position. Set to False only for
                 debugging / backward-compat checks.
        rng: Optional seeded Random instance for reproducible shuffles.
    """
    if rng is None:
        rng = random.Random()

    # Collect positive HTML snippets (cap at k)
    pos_snippets = [_format_candidate(c) for c in pos_candidates[:k]]

    # Sample negative HTML snippets to fill up to k total
    remaining = k - len(pos_snippets)
    neg_snippets = []
    if remaining > 0 and neg_candidates is not None:
        neg_list = list(neg_candidates)
        step = max(1, len(neg_list) // remaining)
        selected_neg = neg_list[::step][:remaining]
        neg_snippets = [_format_candidate(c) for c in selected_neg]

    combined = pos_snippets + neg_snippets
    if shuffle:
        rng.shuffle(combined)

    return "\n".join(combined)


def format_action_output(operation: dict, pos_candidates: list) -> str:
    """Format the action output as JSON string.

    Example: {"element": "twotabsearchtextbox", "value": "wireless headphones under $50"}
    """
    op = parse_operation(operation)
    op_type = op["op"]
    value = op.get("value", "")

    # Get target element identifier from first positive candidate
    element_id = ""
    if pos_candidates is not None and len(pos_candidates) > 0:
        cand_str = pos_candidates[0]
        if isinstance(cand_str, str):
            cand = json.loads(cand_str)
        else:
            cand = cand_str
        attrs = cand.get("attributes", "{}")
        if isinstance(attrs, str):
            attrs = json.loads(attrs)
        # Use id, name, or backend_node_id as element identifier
        element_id = attrs.get("id", "") or attrs.get("name", "") or \
                     attrs.get("backend_node_id", "") or cand.get("backend_node_id", "")

    # Sanitize: strip ChatML / MEM tokens from any user-controllable fields
    # before they enter the assistant content. Otherwise a webpage that
    # contains a literal "<|im_end|>" in an element id or input value would
    # prematurely close the assistant turn when the string is tokenized.
    result = {"element": sanitize_chatml(element_id)}
    if op_type in ("TYPE", "SELECT") and value:
        result["value"] = sanitize_chatml(value)

    return json.dumps(result)


def validate_screenshot(screenshot_data) -> bool:
    """Check if screenshot is valid (not corrupted, non-zero size)."""
    try:
        if screenshot_data is None:
            return False
        if isinstance(screenshot_data, dict):
            img_bytes = screenshot_data.get("bytes", b"")
        elif isinstance(screenshot_data, bytes):
            img_bytes = screenshot_data
        else:
            return False

        if len(img_bytes) < 100:
            return False

        # Try to open the image
        img = Image.open(io.BytesIO(img_bytes))
        w, h = img.size
        if w == 0 or h == 0:
            return False
        return True
    except Exception:
        return False


def load_multimodal_mind2web(data_dir: str, split: str = "train") -> List[dict]:
    """Load Multimodal-Mind2Web data from parquet files.

    Args:
        data_dir: Root directory (may contain a 'data/' subdirectory with parquets)
        split: One of "train", "test_task", "test_website", "test_domain"

    Returns: List of action-level samples
    """
    pattern = f"{split}-" if split != "train" else "train-"

    # Prefer data_dir/data/ (canonical HuggingFace layout). Only fall back
    # to data_dir itself if the data/ subdirectory does not exist.
    # NOTE: Searching BOTH locations causes duplicate loading when the same
    # parquet files exist in root and data/, which silently doubled the
    # size of test_task / test_website / test_domain splits.
    sub = os.path.join(data_dir, "data")
    primary = sub if os.path.isdir(sub) else data_dir

    parquet_files = sorted([
        os.path.join(primary, f) for f in os.listdir(primary)
        if f.startswith(pattern) and f.endswith(".parquet")
    ])

    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found for split '{split}' in {primary}")

    print(f"Loading {len(parquet_files)} parquet files for split '{split}'...")

    all_samples = []
    for pf in parquet_files:
        df = pd.read_parquet(pf)
        for _, row in df.iterrows():
            sample = {
                "action_uid": row["action_uid"],
                "raw_html": row.get("raw_html", ""),
                "cleaned_html": row.get("cleaned_html", ""),
                "operation": row["operation"],
                "pos_candidates": list(row["pos_candidates"]) if row["pos_candidates"] is not None else [],
                "neg_candidates": list(row["neg_candidates"]) if row["neg_candidates"] is not None else [],
                "website": row["website"],
                "domain": row["domain"],
                "subdomain": row.get("subdomain", ""),
                "annotation_id": row["annotation_id"],
                "confirmed_task": row["confirmed_task"],
                "screenshot": row.get("screenshot", None),
                "action_reprs": list(row.get("action_reprs", [])) if row.get("action_reprs") is not None else [],
                "target_action_index": row.get("target_action_index", "0"),
                "target_action_reprs": row.get("target_action_reprs", ""),
            }
            all_samples.append(sample)

    print(f"Loaded {len(all_samples)} samples from {split}")
    return all_samples


def group_by_annotation(samples: List[dict]) -> Dict[str, List[dict]]:
    """Group action-level samples by annotation_id (task trajectory)."""
    groups = {}
    for s in samples:
        aid = s["annotation_id"]
        if aid not in groups:
            groups[aid] = []
        groups[aid].append(s)

    # Sort actions within each group by target_action_index
    for aid in groups:
        groups[aid].sort(key=lambda x: int(x.get("target_action_index", 0)))

    return groups


def prepare_single_step_samples(
    samples: List[dict],
    procedure_map: Dict[str, int],
    k_candidates: int = 20,
    validate_screenshots: bool = True,
    shuffle_candidates: bool = True,
    seed: int = 42,
) -> List[dict]:
    """Prepare single-step (atomic) training samples.

    Each sample: {
        "screenshot": PIL.Image or bytes,
        "task_description": str,
        "html_candidates": str,
        "memory_token": str,
        "action_output": str,
        "website": str,
        "op_type": str,
    }
    """
    prepared = []
    skipped_screenshot = 0
    skipped_procedure = 0
    rng = random.Random(seed)

    for sample in samples:
        op = parse_operation(sample["operation"])
        op_type = op["op"]
        token_name = assign_memory_token(sample["website"], op_type)

        # Skip if this procedure is not in our map
        if token_name not in procedure_map:
            skipped_procedure += 1
            continue

        # Validate screenshot
        if validate_screenshots and not validate_screenshot(sample.get("screenshot")):
            skipped_screenshot += 1
            continue

        # Extract HTML candidates (shuffled so target position is random)
        html_candidates = extract_top_k_html(
            sample.get("cleaned_html", ""),
            sample["pos_candidates"],
            sample["neg_candidates"],
            k=k_candidates,
            shuffle=shuffle_candidates,
            rng=rng,
        )

        # Format action output
        action_output = format_action_output(sample["operation"], sample["pos_candidates"])

        prepared.append({
            "screenshot": sample.get("screenshot"),
            "task_description": sanitize_chatml(sample["confirmed_task"]),
            "html_candidates": html_candidates,
            "memory_token": token_name,
            "action_output": action_output,
            "website": sample["website"],
            "op_type": op_type,
            "annotation_id": sample["annotation_id"],
            "action_uid": sample["action_uid"],
            "target_action_index": sample.get("target_action_index", 0),
        })

    print(f"Prepared {len(prepared)} single-step samples "
          f"(skipped: {skipped_screenshot} bad screenshots, {skipped_procedure} unknown procedures)")
    return prepared


def prepare_multi_step_samples(
    samples: List[dict],
    procedure_map: Dict[str, int],
    k_candidates: int = 20,
    validate_screenshots: bool = True,
    shuffle_candidates: bool = True,
    seed: int = 42,
) -> List[dict]:
    """Prepare multi-step (compositional) training samples.

    Groups actions by annotation_id and chains them into trajectories.
    Each sample contains a list of steps.
    """
    groups = group_by_annotation(samples)
    prepared = []
    skipped = 0
    rng = random.Random(seed)

    for annotation_id, actions in groups.items():
        steps = []
        valid = True

        for action in actions:
            op = parse_operation(action["operation"])
            op_type = op["op"]
            token_name = assign_memory_token(action["website"], op_type)

            if token_name not in procedure_map:
                valid = False
                break

            if validate_screenshots and not validate_screenshot(action.get("screenshot")):
                valid = False
                break

            html_candidates = extract_top_k_html(
                action.get("cleaned_html", ""),
                action["pos_candidates"],
                action["neg_candidates"],
                k=k_candidates,
                shuffle=shuffle_candidates,
                rng=rng,
            )
            action_output = format_action_output(action["operation"], action["pos_candidates"])

            steps.append({
                "screenshot": action.get("screenshot"),
                "html_candidates": html_candidates,
                "memory_token": token_name,
                "action_output": action_output,
                "op_type": op_type,
            })

        if not valid or len(steps) == 0:
            skipped += 1
            continue

        prepared.append({
            "annotation_id": annotation_id,
            "task_description": sanitize_chatml(actions[0]["confirmed_task"]),
            "website": actions[0]["website"],
            "steps": steps,
            "num_steps": len(steps),
        })

    print(f"Prepared {len(prepared)} multi-step samples ({skipped} skipped)")
    step_counts = Counter(s["num_steps"] for s in prepared)
    print(f"Step distribution: {dict(sorted(step_counts.items()))}")
    return prepared


def save_procedure_map(procedure_map: Dict[str, int], output_path: str):
    """Save procedure map to JSON file."""
    sorted_map = dict(sorted(procedure_map.items(), key=lambda x: -x[1]))
    with open(output_path, "w") as f:
        json.dump(sorted_map, f, indent=2)
    print(f"Saved procedure map ({len(sorted_map)} procedures) to {output_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Directory containing Multimodal-Mind2Web parquet files")
    parser.add_argument("--output_dir", type=str, default="./data/processed")
    parser.add_argument("--min_count", type=int, default=5)
    parser.add_argument("--k_candidates", type=int, default=20)
    parser.add_argument("--skip_screenshot_validation", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load training data
    train_data = load_multimodal_mind2web(args.data_dir, split="train")

    # Build procedure map
    procedure_map = build_procedure_map(train_data, min_count=args.min_count)
    save_procedure_map(procedure_map, os.path.join(args.output_dir, "procedure_map.json"))

    # Prepare single-step samples
    single_step = prepare_single_step_samples(
        train_data, procedure_map,
        k_candidates=args.k_candidates,
        validate_screenshots=not args.skip_screenshot_validation,
    )

    # Prepare multi-step samples
    multi_step = prepare_multi_step_samples(
        train_data, procedure_map,
        k_candidates=args.k_candidates,
        validate_screenshots=not args.skip_screenshot_validation,
    )

    # Save metadata (not the actual data, since screenshots are large)
    meta = {
        "num_procedures": len(procedure_map),
        "num_single_step": len(single_step),
        "num_multi_step": len(multi_step),
        "procedure_tokens": list(procedure_map.keys()),
    }
    with open(os.path.join(args.output_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nDone! {len(procedure_map)} procedures, {len(single_step)} single-step, {len(multi_step)} multi-step samples")
