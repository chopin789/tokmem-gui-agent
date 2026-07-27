#!/usr/bin/env python3
"""Model utilities for Qwen3-VL AC experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

from scripts.data_utils import BACKBONE_PATH, TOKMEM_TOKENS


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 8, alpha: int = 16):
        super().__init__()
        self.base = base
        self.rank = int(rank)
        self.alpha = int(alpha)
        self.scaling = self.alpha / self.rank
        for param in self.base.parameters():
            param.requires_grad = False
        self.lora_A = nn.Parameter(torch.empty(self.rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = self.base(x)
        lora_a = self.lora_A.to(device=x.device, dtype=x.dtype)
        lora_b = self.lora_B.to(device=x.device, dtype=x.dtype)
        lora = torch.matmul(torch.matmul(x, lora_a.t()), lora_b.t())
        return result + lora * self.scaling


def import_qwen_model_class() -> Any:
    from transformers import AutoModelForImageTextToText

    try:
        from transformers import Qwen3VLForConditionalGeneration

        return Qwen3VLForConditionalGeneration
    except Exception:
        return AutoModelForImageTextToText


def load_processor(model_path: Path = BACKBONE_PATH, max_pixels: Optional[int] = None) -> Any:
    from transformers import AutoProcessor

    kwargs: Dict[str, Any] = {}
    if max_pixels is not None:
        kwargs["max_pixels"] = max_pixels
    return AutoProcessor.from_pretrained(str(model_path), **kwargs)


def load_base_model(
    model_path: Path = BACKBONE_PATH,
    dtype: torch.dtype = torch.bfloat16,
    device_map: Optional[str] = None,
) -> nn.Module:
    model_cls = import_qwen_model_class()
    kwargs: Dict[str, Any] = {}
    if device_map:
        kwargs["device_map"] = device_map
    try:
        return model_cls.from_pretrained(str(model_path), torch_dtype=dtype, **kwargs)
    except TypeError:
        return model_cls.from_pretrained(str(model_path), dtype=dtype, **kwargs)


def freeze_vision_encoder(model: nn.Module) -> None:
    for name, param in model.named_parameters():
        if ".visual." in f".{name}." or name.startswith("visual") or ".vision_" in f".{name}.":
            param.requires_grad = False


def get_parent_module(model: nn.Module, module_name: str) -> Tuple[nn.Module, str]:
    parts = module_name.split(".")
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def apply_lora_to_language_qv(
    model: nn.Module,
    rank: int = 8,
    alpha: int = 16,
    target_suffixes: Sequence[str] = ("q_proj", "v_proj"),
) -> List[str]:
    replaced: List[str] = []
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if not any(name.endswith(suffix) for suffix in target_suffixes):
            continue
        if "language_model" not in name:
            continue
        parent, attr = get_parent_module(model, name)
        setattr(parent, attr, LoRALinear(module, rank=rank, alpha=alpha))
        replaced.append(name)
    if not replaced:
        raise RuntimeError("no language q_proj/v_proj modules were found for LoRA")
    return replaced


def mark_only_lora_trainable(model: nn.Module) -> None:
    for name, param in model.named_parameters():
        param.requires_grad = "lora_A" in name or "lora_B" in name


def lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {
        name: param.detach().cpu()
        for name, param in model.named_parameters()
        if "lora_A" in name or "lora_B" in name
    }


def save_lora_checkpoint(model: nn.Module, out_dir: Path, config: Dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(lora_state_dict(model), out_dir / "lora_adapter.pt")
    (out_dir / "lora_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


def load_lora_checkpoint(model: nn.Module, checkpoint_dir: Path) -> List[str]:
    config = json.loads((checkpoint_dir / "lora_config.json").read_text(encoding="utf-8"))
    replaced = apply_lora_to_language_qv(
        model,
        rank=int(config.get("rank", 8)),
        alpha=int(config.get("alpha", 16)),
        target_suffixes=tuple(config.get("target_suffixes", ["q_proj", "v_proj"])),
    )
    state = torch.load(checkpoint_dir / "lora_adapter.pt", map_location="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError(f"unexpected LoRA keys: {unexpected}")
    # Missing base-model keys are expected when loading adapter-only state.
    return replaced


def add_tokmem_tokens(processor: Any, model: nn.Module, tokens: Sequence[str] = TOKMEM_TOKENS) -> List[int]:
    tokenizer = getattr(processor, "tokenizer", processor)
    tokenizer.add_special_tokens({"additional_special_tokens": list(tokens)})
    model.resize_token_embeddings(len(tokenizer))
    return list(tokenizer.convert_tokens_to_ids(list(tokens)))


def freeze_all_but_token_embeddings(
    model: nn.Module,
    token_ids: Sequence[int],
) -> None:
    for param in model.parameters():
        param.requires_grad = False

    token_ids_tensor = torch.tensor(list(token_ids), dtype=torch.long)

    def make_hook(weight: torch.Tensor):
        def hook(grad: torch.Tensor) -> torch.Tensor:
            mask = torch.zeros(grad.shape[0], dtype=grad.dtype, device=grad.device)
            ids = token_ids_tensor.to(grad.device)
            mask[ids] = 1
            return grad * mask.view(-1, *([1] * (grad.dim() - 1)))

        return hook

    input_embeddings = model.get_input_embeddings()
    input_embeddings.weight.requires_grad = True
    input_embeddings.weight.register_hook(make_hook(input_embeddings.weight))
    output_embeddings = model.get_output_embeddings()
    if output_embeddings is not None and output_embeddings.weight is not input_embeddings.weight:
        output_embeddings.weight.requires_grad = True
        output_embeddings.weight.register_hook(make_hook(output_embeddings.weight))


def save_tokmem_checkpoint(
    model: nn.Module,
    processor: Any,
    out_dir: Path,
    tokens: Sequence[str] = TOKMEM_TOKENS,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = getattr(processor, "tokenizer", processor)
    token_ids = list(tokenizer.convert_tokens_to_ids(list(tokens)))
    payload: Dict[str, Any] = {
        "tokens": list(tokens),
        "token_ids": token_ids,
        "input_embeddings": model.get_input_embeddings().weight.detach().cpu()[token_ids],
    }
    output_embeddings = model.get_output_embeddings()
    if output_embeddings is not None and output_embeddings.weight is not model.get_input_embeddings().weight:
        payload["output_embeddings"] = output_embeddings.weight.detach().cpu()[token_ids]
    torch.save(payload, out_dir / "tokmem_embeddings.pt")
    processor.save_pretrained(out_dir / "processor")


def load_tokmem_checkpoint(model: nn.Module, processor: Any, checkpoint_dir: Path) -> List[int]:
    payload = torch.load(checkpoint_dir / "tokmem_embeddings.pt", map_location="cpu")
    tokens = payload["tokens"]
    token_ids = add_tokmem_tokens(processor, model, tokens)
    token_ids_tensor = torch.tensor(token_ids, dtype=torch.long)
    with torch.no_grad():
        input_embeddings = model.get_input_embeddings()
        input_weight = input_embeddings.weight
        input_weight.index_copy_(
            0,
            token_ids_tensor.to(input_weight.device),
            payload["input_embeddings"].to(device=input_weight.device, dtype=input_weight.dtype),
        )
        output_embeddings = model.get_output_embeddings()
        if output_embeddings is not None and "output_embeddings" in payload:
            output_weight = output_embeddings.weight
            output_weight.index_copy_(
                0,
                token_ids_tensor.to(output_weight.device),
                payload["output_embeddings"].to(device=output_weight.device, dtype=output_weight.dtype),
            )
    return token_ids


def trainable_parameter_report(model: nn.Module) -> Dict[str, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"trainable": trainable, "total": total}
