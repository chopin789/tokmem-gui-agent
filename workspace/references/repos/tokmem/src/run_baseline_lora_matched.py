"""
Construct a parameter-matched LoRA baseline for Qwen2.5-VL-7B.

This script does not train. It loads the base model, searches for a low-rank LoRA
configuration whose trainable parameter count is within 10% of TokMem's 551K,
constructs the PEFT model, and saves the matched config plus parameter stats.
"""

import json
import os

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import Qwen2_5_VLForConditionalGeneration


TARGET_TRAINABLE_PARAMS = 551_000
TOLERANCE = 0.10
ALLOWED_SUFFIXES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def collect_lora_modules(model):
    modules = []
    for name, module in model.named_modules():
        suffix = name.rsplit(".", 1)[-1]
        if suffix not in ALLOWED_SUFFIXES:
            continue
        if not hasattr(module, "in_features") or not hasattr(module, "out_features"):
            continue
        modules.append({
            "name": name,
            "suffix": suffix,
            "base_params": int(module.in_features + module.out_features),
        })
    if not modules:
        raise RuntimeError("No eligible linear modules found for LoRA matching.")
    modules.sort(key=lambda item: (item["base_params"], item["name"]))
    return modules


def beam_search_subset(modules, rank, target, tolerance, beam_size=2048):
    upper_bound = int(target * (1.0 + tolerance))
    states = {0: ()}

    for module in modules:
        item_cost = rank * module["base_params"]
        next_states = dict(states)

        for total, selected in states.items():
            new_total = total + item_cost
            if new_total > upper_bound:
                continue
            new_selected = selected + (module["name"],)
            previous = next_states.get(new_total)
            if previous is None or len(new_selected) < len(previous):
                next_states[new_total] = new_selected

        keep_totals = sorted(
            next_states,
            key=lambda total: (abs(target - total), len(next_states[total]), total),
        )[:beam_size]
        states = {total: next_states[total] for total in keep_totals}

    candidates = [
        (total, selected)
        for total, selected in states.items()
        if abs(total - target) <= target * tolerance
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda item: (abs(target - item[0]), len(item[1]), item[0]))


def build_matched_config(modules):
    best = None

    for rank in (1, 2):
        candidate = beam_search_subset(modules, rank, TARGET_TRAINABLE_PARAMS, TOLERANCE)
        if candidate is None:
            continue
        total_params, selected_modules = candidate
        gap = abs(total_params - TARGET_TRAINABLE_PARAMS)
        if best is None or gap < best["gap"]:
            best = {
                "rank": rank,
                "selected_modules": list(selected_modules),
                "estimated_trainable_params": total_params,
                "gap": gap,
            }

    if best is None:
        raise RuntimeError(
            "Unable to find a LoRA module subset within 10% of 551K trainable parameters."
        )

    lora_alpha = 8 if best["rank"] == 1 else 16
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=best["rank"],
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=best["selected_modules"],
    )
    return config, best


def count_trainable_params(model):
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def main():
    torch.manual_seed(42)
    output_dir = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/baseline_lora_matched"
    model_name = "/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b"
    os.makedirs(output_dir, exist_ok=True)

    print("Loading base model...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )

    print("Searching for matched LoRA config...")
    modules = collect_lora_modules(model)
    lora_config, search_result = build_matched_config(modules)

    peft_model = get_peft_model(model, lora_config)
    trainable_params = count_trainable_params(peft_model)
    delta = abs(trainable_params - TARGET_TRAINABLE_PARAMS)
    delta_pct = delta / TARGET_TRAINABLE_PARAMS

    if delta_pct > TOLERANCE:
        raise RuntimeError(
            f"Matched LoRA config is outside tolerance: {trainable_params} trainable params."
        )

    adapter_dir = os.path.join(output_dir, "lora_adapter_config")
    peft_model.peft_config["default"].save_pretrained(adapter_dir)

    stats = {
        "target_trainable_params": TARGET_TRAINABLE_PARAMS,
        "tolerance": TOLERANCE,
        "trainable_params": trainable_params,
        "delta": delta,
        "delta_pct": delta_pct,
        "rank": lora_config.r,
        "lora_alpha": lora_config.lora_alpha,
        "lora_dropout": lora_config.lora_dropout,
        "target_modules": list(lora_config.target_modules),
        "num_target_modules": len(lora_config.target_modules),
        "estimated_trainable_params": search_result["estimated_trainable_params"],
    }

    with open(os.path.join(output_dir, "matched_lora_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    print(f"Matched trainable params: {trainable_params:,}")
    print(f"Target params:            {TARGET_TRAINABLE_PARAMS:,}")
    print(f"Delta:                    {delta:,} ({delta_pct * 100:.2f}%)")
    print(f"Config saved to:          {adapter_dir}")
    print(f"Stats saved to:           {os.path.join(output_dir, 'matched_lora_stats.json')}")


if __name__ == "__main__":
    main()
