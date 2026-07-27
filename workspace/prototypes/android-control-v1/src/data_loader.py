"""
Data loader for Phase B TokMem training.

Reads preprocessed JSONL (mem_tokens already prepended to gpt value), loads
images from os_genesis_mobile_screenshots/, builds Qwen2-VL chat-template
inputs with image, and produces input_ids / attention_mask / labels /
pixel_values / image_grid_thw.

Loss mask strategy (robust to Qwen2-VL chat template):
  1. Tokenize the user turn with add_generation_prompt=True → `prefix_ids`
  2. Tokenize the full conversation (user + assistant) → `full_ids`
  3. Assert that full_ids starts with prefix_ids
  4. Set labels[:len(prefix_ids)] = -100; everything after is assistant content
     (which includes the mem_token, thought, action JSON, and <|im_end|>).

This strategy lets Qwen2-VL's own chat template decide the exact token pattern
for the assistant header, avoiding manual string/regex matching.
"""

import json
import os
import random
import re
from pathlib import Path
from typing import List, Dict, Optional, Iterator

import torch
from torch.utils.data import Dataset, Sampler
from PIL import Image

# Used by LoRA-only baseline to strip mem_token prefix that preprocess_tokmem.py
# inserted. Matches "<MEM_click>", "<MEM_long_press>", etc.
MEM_PREFIX_RE = re.compile(r"^<MEM_[a-z_]+>")


# Defaults (aligned with Phase B plan)
SCREENSHOT_DIR_DEFAULT = Path(
    "/gfs/space/private/xb/gui-agent/OS-Genesis-mobile-data/os_genesis_mobile_screenshots"
)


class OSGenesisDataset(Dataset):
    """Dataset for TokMem training on OS-Genesis AC data."""

    def __init__(
        self,
        jsonl_path: str,
        processor,
        screenshot_dir: str = str(SCREENSHOT_DIR_DEFAULT),
        max_seq_len: int = 8192,
        verbose: bool = True,
        strip_mem_prefix: bool = False,
    ):
        self.jsonl_path       = str(jsonl_path)
        self.processor        = processor
        self.tokenizer        = processor.tokenizer
        self.screenshot_dir   = Path(screenshot_dir)
        self.max_seq_len      = max_seq_len
        self.strip_mem_prefix = strip_mem_prefix

        self.samples: List[Dict] = []
        with open(self.jsonl_path) as f:
            for line in f:
                self.samples.append(json.loads(line))
        # raw_uid → dataset index (for trajectory-aware sampling)
        self.raw_uid_to_index: Dict[int, int] = {}
        for i, s in enumerate(self.samples):
            if "raw_uid" in s:
                self.raw_uid_to_index[s["raw_uid"]] = i
        if verbose:
            print(f"[OSGenesisDataset] loaded {len(self.samples)} samples "
                  f"from {self.jsonl_path}")
            print(f"[OSGenesisDataset] screenshots: {self.screenshot_dir}")
            print(f"[OSGenesisDataset] max_seq_len: {self.max_seq_len}")
            print(f"[OSGenesisDataset] raw_uid→index map size: "
                  f"{len(self.raw_uid_to_index)}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        img_path = self.screenshot_dir / s["image"]

        # Load image (let processor resize via its own pipeline).
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            # Corrupt image or missing file — skip sample.
            return None

        human_value = s["conversations"][0]["value"]
        gpt_value   = s["conversations"][1]["value"]   # already has mem_token prefix
        if self.strip_mem_prefix:
            gpt_value = MEM_PREFIX_RE.sub("", gpt_value, count=1)

        # Strip the leading "<image>\n" placeholder; processor handles the image
        # separately via the "image" content block.
        if human_value.startswith("<image>\n"):
            user_text = human_value[len("<image>\n"):]
        elif human_value.startswith("<image>"):
            user_text = human_value[len("<image>"):].lstrip()
        else:
            user_text = human_value

        # Build chat-template messages.
        user_messages = [
            {"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text",  "text": user_text},
            ]},
        ]
        full_messages = user_messages + [
            {"role": "assistant", "content": gpt_value},
        ]

        # Text for (1) prefix and (2) full; both paired with the same image.
        prefix_text = self.processor.apply_chat_template(
            user_messages, tokenize=False, add_generation_prompt=True,
        )
        full_text = self.processor.apply_chat_template(
            full_messages, tokenize=False, add_generation_prompt=False,
        )

        # Processor does text+image joint preparation (pads image placeholder
        # with the right number of vision tokens).
        try:
            prefix_inputs = self.processor(
                text=[prefix_text], images=[image],
                return_tensors="pt", padding=False,
            )
            full_inputs = self.processor(
                text=[full_text], images=[image],
                return_tensors="pt", padding=False,
            )
        except Exception:
            return None

        prefix_ids = prefix_inputs["input_ids"][0]
        full_ids   = full_inputs["input_ids"][0]

        # Sanity: full must start with prefix (same tokenization + same image
        # expansion). If not, something's off with chat template or processor.
        if full_ids.shape[0] < prefix_ids.shape[0] or \
           not torch.equal(full_ids[:prefix_ids.shape[0]], prefix_ids):
            # Rare divergence; skip this sample rather than contaminate training.
            return None

        input_ids         = full_ids
        attention_mask    = full_inputs["attention_mask"][0]
        pixel_values      = full_inputs.get("pixel_values")       # [n_patches, patch_dim]
        image_grid_thw    = full_inputs.get("image_grid_thw")     # [1, 3]
        mm_token_type_ids = full_inputs.get("mm_token_type_ids")  # [1, seq] (Qwen2-VL MRoPE)
        if mm_token_type_ids is not None:
            mm_token_type_ids = mm_token_type_ids[0]

        # Labels: mask the user turn (and assistant header up to and
        # including "<|im_start|>assistant\n") with -100. EVERYTHING after
        # that is assistant body and carries loss — this is layout-agnostic:
        #   * v1 (mem_first): mem token is the 0-th assistant token, gets loss.
        #   * v2 (mem_before_action): mem token sits mid-body between thought
        #     and "action:", and still gets loss because it is past the
        #     prefix boundary.
        # The insertion position of the mem token is irrelevant to this mask.
        labels = input_ids.clone()
        labels[:prefix_ids.shape[0]] = -100

        # Truncation: drop sample if truncation would cut into the assistant
        # turn. For now, hard-skip samples that exceed max_seq_len (can be
        # revisited during smoke test if rate is non-trivial).
        if input_ids.shape[0] > self.max_seq_len:
            return None

        return {
            "input_ids":         input_ids,
            "attention_mask":    attention_mask,
            "labels":            labels,
            "pixel_values":      pixel_values,
            "image_grid_thw":    image_grid_thw,
            "mm_token_type_ids": mm_token_type_ids,
        }


def collate_fn(batch):
    """Batch collator. Drops None samples (corrupt image / too long / etc.)."""
    batch = [b for b in batch if b is not None]
    if not batch:
        return None

    from torch.nn.utils.rnn import pad_sequence

    # Qwen2-VL pad_token_id = 151643 (<|endoftext|>)
    PAD_ID = 151643

    input_ids      = pad_sequence([b["input_ids"] for b in batch],
                                  batch_first=True, padding_value=PAD_ID)
    attention_mask = pad_sequence([b["attention_mask"] for b in batch],
                                  batch_first=True, padding_value=0)
    labels         = pad_sequence([b["labels"] for b in batch],
                                  batch_first=True, padding_value=-100)
    has_mmtt = all(b.get("mm_token_type_ids") is not None for b in batch)
    mm_token_type_ids = None
    if has_mmtt:
        mm_token_type_ids = pad_sequence(
            [b["mm_token_type_ids"] for b in batch],
            batch_first=True, padding_value=0,
        )

    # Vision tensors: valid only for batch_size=1 (one image per sample,
    # Qwen2-VL encodes each image independently). For multi-image batching
    # we would need to concat along dim 0 — not supported here.
    pixel_values   = batch[0].get("pixel_values")
    image_grid_thw = batch[0].get("image_grid_thw")

    return {
        "input_ids":         input_ids,
        "attention_mask":    attention_mask,
        "labels":            labels,
        "pixel_values":      pixel_values,
        "image_grid_thw":    image_grid_thw,
        "mm_token_type_ids": mm_token_type_ids,
    }


class TrajectoryOrderedSampler(Sampler[int]):
    """Yields dataset indices in trajectory-grouped order.

    Per epoch:
      1. Shuffle the list of trajectory_ids (random order across trajectories).
      2. For each trajectory, yield its member dataset indices in their stored
         step order (NO intra-trajectory shuffle).

    Effect: samples from the same trajectory arrive back-to-back in the DataLoader,
    so several consecutive training steps share trajectory context. Between
    trajectories the order is randomised each epoch.

    Any dataset sample whose raw_uid is not present in trajectories.json is
    treated as a standalone 1-step trajectory (safety fallback).
    """

    def __init__(
        self,
        dataset: OSGenesisDataset,
        trajectories_json: str,
        seed: int = 42,
        verbose: bool = True,
    ):
        self.dataset = dataset
        self.seed = seed
        self.epoch = 0
        self._rng = random.Random(seed)

        with open(trajectories_json) as f:
            meta = json.load(f)

        # Build list of (trajectory_id, [dataset_index, ...]) with dataset
        # indices in step order. Drop samples whose raw_uid is not in the
        # dataset (shouldn't happen if preprocess_tokmem.py wrote raw_uid).
        self.trajectory_indices: List[List[int]] = []
        n_dropped_samples = 0
        missing_traj = 0
        for traj in meta["trajectories"]:
            idx_list = []
            for samp in traj["samples"]:
                ridx = dataset.raw_uid_to_index.get(samp["uid"])
                if ridx is None:
                    n_dropped_samples += 1
                    continue
                idx_list.append(ridx)
            if idx_list:
                self.trajectory_indices.append(idx_list)
            else:
                missing_traj += 1

        covered = set()
        for t in self.trajectory_indices:
            covered.update(t)
        all_ds_idx = set(range(len(dataset)))
        uncovered = all_ds_idx - covered
        for idx in sorted(uncovered):
            self.trajectory_indices.append([idx])    # safety singleton

        self._total = sum(len(t) for t in self.trajectory_indices)
        if verbose:
            print(f"[TrajectoryOrderedSampler] loaded {len(self.trajectory_indices)} "
                  f"trajectories from {trajectories_json}")
            print(f"[TrajectoryOrderedSampler] total sample indices: {self._total} "
                  f"(dataset size: {len(dataset)})")
            print(f"[TrajectoryOrderedSampler] samples with no dataset row: "
                  f"{n_dropped_samples} (expected 0)")
            print(f"[TrajectoryOrderedSampler] trajectories emptied after filter: "
                  f"{missing_traj}")
            print(f"[TrajectoryOrderedSampler] fallback singletons added: "
                  f"{len(uncovered)}")

        assert self._total == len(dataset), (
            f"sampler covers {self._total} but dataset has {len(dataset)}"
        )

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __iter__(self) -> Iterator[int]:
        # Deterministic per-epoch shuffle.
        rng = random.Random(self.seed + self.epoch)
        order = list(range(len(self.trajectory_indices)))
        rng.shuffle(order)
        for tid in order:
            for didx in self.trajectory_indices[tid]:
                yield didx

    def __len__(self) -> int:
        return self._total
