"""
Shared configuration and helpers for fair Base / LoRA / Exp1 comparison.
"""

import json
import os
import random
from typing import Dict, List, Tuple

from data_preprocessing import (
    build_procedure_map,
    load_multimodal_mind2web,
    prepare_single_step_samples,
)


SEED = 42
MIN_COUNT = 5
K_CANDIDATES = 20
MAX_LENGTH = 2048
VAL_RATIO = 0.10
VAL_CAP = 500
TEST_SPLIT = "test_task"
SCHEDULER_NAME = "linear_warmup_linear_decay"
WARMUP_RATIO = 0.10
JSON_ACTION_INSTRUCTION = (
    'Select the target element and output the action as JSON with keys '
    '"element" (the element id) and optionally "value" (for TYPE/SELECT).'
)


def build_action_user_text(task_desc: str, html_candidates: str) -> str:
    return (
        f"Task: {task_desc}\n\n"
        f"HTML Candidates:\n{html_candidates}\n\n"
        f"{JSON_ACTION_INSTRUCTION}"
    )


def _split_train_val(
    all_samples: List[dict],
    seed: int = SEED,
    val_ratio: float = VAL_RATIO,
    val_cap: int = VAL_CAP,
) -> Tuple[List[dict], List[dict]]:
    rng = random.Random(seed)
    indices = list(range(len(all_samples)))
    rng.shuffle(indices)
    val_size = min(val_cap, len(all_samples) // 10)
    val_idx = set(indices[:val_size])
    train_samples = [all_samples[i] for i in range(len(all_samples)) if i not in val_idx]
    val_samples = [all_samples[i] for i in range(len(all_samples)) if i in val_idx]
    return train_samples, val_samples


def load_comparison_splits(
    data_dir: str,
    test_split: str = TEST_SPLIT,
    seed: int = SEED,
    min_count: int = MIN_COUNT,
    k_candidates: int = K_CANDIDATES,
    validate_screenshots: bool = True,
):
    train_data = load_multimodal_mind2web(data_dir, split="train")
    procedure_map = build_procedure_map(train_data, min_count=min_count)
    all_train_samples = prepare_single_step_samples(
        train_data,
        procedure_map,
        k_candidates=k_candidates,
        validate_screenshots=validate_screenshots,
    )
    train_samples, val_samples = _split_train_val(all_train_samples, seed=seed)

    test_data = load_multimodal_mind2web(data_dir, split=test_split)
    test_samples = prepare_single_step_samples(
        test_data,
        procedure_map,
        k_candidates=k_candidates,
        validate_screenshots=validate_screenshots,
    )

    metadata = {
        "seed": seed,
        "min_count": min_count,
        "k_candidates": k_candidates,
        "validate_screenshots": validate_screenshots,
        "scheduler": SCHEDULER_NAME,
        "warmup_ratio": WARMUP_RATIO,
        "loss_masking": "instruction_tokens_masked_-100; supervise_assistant_only",
        "json_instruction_in_prompt": True,
        "candidate_sampling": (
            "keep_all_positives_up_to_k; fill_remaining_with_stride_sampled_negatives; "
            "shuffle_combined_candidates_with_seed_42"
        ),
        "train_raw_count": len(train_data),
        "train_filtered_count": len(all_train_samples),
        "train_split_count": len(train_samples),
        "val_split_count": len(val_samples),
        "test_split_name": test_split,
        "test_raw_count": len(test_data),
        "test_filtered_count": len(test_samples),
        "procedure_count": len(procedure_map),
    }

    return {
        "procedure_map": procedure_map,
        "train_samples": train_samples,
        "val_samples": val_samples,
        "test_samples": test_samples,
        "metadata": metadata,
    }


def save_comparison_metadata(output_dir: str, filename: str, metadata: Dict):
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, filename), "w") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
