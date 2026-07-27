"""Probe: list every module that LoRA attaches to in the LoRA-only baseline.

Loads Qwen3-VL-4B, applies LoraConfig(target_modules=["q_proj","v_proj"]) the
exact same way train_lora_only.py does, then dumps:
  1. all module names matched (grouped by submodule prefix: vision vs LLM)
  2. PEFT's print_trainable_parameters() output
  3. requires_grad map for vision tower / merger / LLM

Run on CPU to avoid GPU contention; we don't forward, just inspect the graph.
"""

import os
import sys
from pathlib import Path
from collections import defaultdict

# Force CPU and avoid loading vision weights to GPU
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
from peft import LoraConfig, get_peft_model

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_utils import get_vlm_class

MODEL_PATH = "/gfs/space/private/xb/gui-agent/workspace/models/Qwen3-VL-4B-Instruct"

print(f"Loading {MODEL_PATH} (CPU, fp32)...")
ModelCls = get_vlm_class(MODEL_PATH)
backbone = ModelCls.from_pretrained(MODEL_PATH, torch_dtype=torch.float32)

print(f"Model class: {type(backbone).__name__}")
print(f"Top-level children: {[n for n,_ in backbone.named_children()]}")

# Show top-level structure of each major sub-module
print("\n--- Top-level submodules and their direct children ---")
for top_name, top_mod in backbone.named_children():
    children = [n for n, _ in top_mod.named_children()]
    print(f"  {top_name}: {children}")

# Find every Linear named q_proj/v_proj/k_proj/o_proj/gate_proj/up_proj/down_proj/qkv anywhere
print("\n--- Module-name survey (looking for projection layers) ---")
projection_keywords = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
    "qkv", "proj", "merger", "visual", "vision",
]
hits = defaultdict(list)
for name, mod in backbone.named_modules():
    cls = type(mod).__name__
    if cls != "Linear":
        continue
    for kw in projection_keywords:
        if name.endswith(kw) or name.endswith(kw + ".weight"):
            hits[kw].append(name)
            break
        if "." + kw + "." in name or name.endswith("." + kw):
            hits[kw].append(name)
            break

# Categorise q_proj/v_proj by prefix
print("\n--- All Linear layers ending in 'q_proj' or 'v_proj' ---")
qv_by_prefix = defaultdict(list)
for name, mod in backbone.named_modules():
    if type(mod).__name__ != "Linear":
        continue
    if name.endswith("q_proj") or name.endswith("v_proj"):
        # group by top-level prefix (e.g. visual, model.language_model)
        if name.startswith("visual."):
            prefix = "visual (vision tower)"
        elif name.startswith("model.visual."):
            prefix = "model.visual (vision tower)"
        elif "language_model" in name:
            prefix = "language_model (LLM)"
        elif name.startswith("model."):
            prefix = "model.* (likely LLM)"
        else:
            prefix = "other"
        qv_by_prefix[prefix].append(name)

for prefix, names in qv_by_prefix.items():
    print(f"\n  [{prefix}] {len(names)} matches")
    if names:
        print(f"    first: {names[0]}")
        print(f"    last : {names[-1]}")

# Apply LoRA exactly like train_lora_only.py
print("\n" + "=" * 70)
print("Applying LoraConfig(target_modules=['q_proj','v_proj'], r=8, alpha=16)")
print("=" * 70)

lora_cfg = LoraConfig(
    r=8, lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    bias="none", task_type="CAUSAL_LM",
)
peft_model = get_peft_model(backbone, lora_cfg)

# print_trainable_parameters output
peft_model.print_trainable_parameters()

# Enumerate trainable parameters and group by location
print("\n--- Trainable parameters (by submodule prefix) ---")
trainable_by_prefix = defaultdict(lambda: {"count": 0, "params": 0, "examples": []})
for name, p in peft_model.named_parameters():
    if not p.requires_grad:
        continue
    if "visual" in name and "language_model" not in name:
        prefix = "visual (vision tower)"
    elif "language_model" in name:
        prefix = "language_model (LLM)"
    elif "merger" in name:
        prefix = "merger (cross-modal)"
    else:
        prefix = "other"
    trainable_by_prefix[prefix]["count"] += 1
    trainable_by_prefix[prefix]["params"] += p.numel()
    if len(trainable_by_prefix[prefix]["examples"]) < 3:
        trainable_by_prefix[prefix]["examples"].append(name)

for prefix, info in trainable_by_prefix.items():
    print(f"\n  [{prefix}]")
    print(f"    trainable tensors: {info['count']}")
    print(f"    total params:      {info['params']:,}")
    print(f"    examples:")
    for ex in info["examples"]:
        print(f"      {ex}")

# Vision-tower freeze check: verify NO vision-tower param has requires_grad=True
# under the actual frozen-only-q/v condition train_lora_only.py uses.
print("\n--- requires_grad summary by major sub-module ---")
for top_name in ["visual", "model"]:
    if not hasattr(peft_model, top_name):
        # peft_model wraps base_model.model.{top_name}
        try:
            sub = peft_model.base_model.model
            if hasattr(sub, top_name):
                sub = getattr(sub, top_name)
            else:
                continue
        except AttributeError:
            continue
    else:
        sub = getattr(peft_model, top_name)
    n_train = sum(1 for p in sub.parameters() if p.requires_grad)
    n_total = sum(1 for _ in sub.parameters())
    p_train = sum(p.numel() for p in sub.parameters() if p.requires_grad)
    p_total = sum(p.numel() for p in sub.parameters())
    print(f"  {top_name}: trainable_tensors={n_train}/{n_total}, "
          f"trainable_params={p_train:,}/{p_total:,}")

# Check merger / visual.merger specifically
print("\n--- Specific module checks ---")
for path in ["visual", "visual.merger", "model.visual", "model.visual.merger",
             "model.language_model", "model.lm_head", "lm_head",
             "model.visual.patch_embed", "model.visual.blocks.0.attn",
             "model.language_model.layers.0.self_attn"]:
    cur = peft_model.base_model.model
    ok = True
    for part in path.split("."):
        if hasattr(cur, part):
            cur = getattr(cur, part)
        else:
            ok = False
            break
    if not ok:
        print(f"  {path:<45}  (no such submodule)")
        continue
    n_train = sum(p.numel() for p in cur.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in cur.parameters())
    pct = n_train / max(1, n_total) * 100
    print(f"  {path:<45}  trainable={n_train:>11,} / {n_total:>11,}  ({pct:5.2f}%)")

print("\nDone.")
