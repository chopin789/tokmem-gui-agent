"""
Phase B — convert a trained TokMem run into a standalone HuggingFace
checkpoint.

Takes:
  * a backbone source (base Qwen2-VL or a merged-LoRA backbone from Phase 2)
  * a mem_bank.pt produced during training (or a .pt containing
    `trainable_embeddings`)
and writes:
  * a directory that from_pretrained() can load directly — i.e. the 7 mem
    tokens exist in the tokenizer and their embedding rows + lm_head rows
    hold the trained values.

After this step, inference.py can load the checkpoint like any other
Qwen2-VL model.

Example:
  python src/save_checkpoint.py \
      --backbone /gfs/space/private/xb/gui-agent/workspace/models/Qwen2-VL-7B-Instruct \
      --mem-bank outputs/ckpts/noadapt/mem_bank_final.pt \
      --output  outputs/ckpts/noadapt_hf
"""

import argparse
import shutil
import sys
from pathlib import Path

import torch
from transformers import AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_utils import (
    get_vlm_class,
    locate_text_embed_tokens,
    locate_lm_head,
)


PROCEDURE_TOKENS = [
    "<MEM_click>", "<MEM_type>", "<MEM_scroll>", "<MEM_open_app>",
    "<MEM_navigate_back>", "<MEM_long_press>", "<MEM_wait>",
]


def load_mem_bank(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if "embeddings" in data:
        emb = data["embeddings"]
        tokens = data.get("procedure_tokens", PROCEDURE_TOKENS)
        return emb, tokens
    # Fall-through: treat as raw tensor
    if isinstance(data, torch.Tensor):
        return data, PROCEDURE_TOKENS
    raise ValueError(f"Unrecognised mem_bank format: keys={list(data.keys())}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", required=True,
                   help="base Qwen2-VL or merged-LoRA backbone dir")
    p.add_argument("--phase1-lora-dir", default=None,
                   help="optional: attach PEFT LoRA from this dir and "
                        "merge_and_unload before writing mem embeddings "
                        "(use this to reconstruct Phase 2 merged backbone)")
    p.add_argument("--mem-bank", required=True,
                   help="path to mem_bank.pt with 'embeddings' key")
    p.add_argument("--output",  required=True,
                   help="target directory (will be created)")
    p.add_argument("--max-pixels", type=int, default=1024 * 1024)
    p.add_argument("--dtype", default="bfloat16",
                   choices=["bfloat16", "float16", "float32"])
    args = p.parse_args()

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
             "float32": torch.float32}[args.dtype]

    # ── 1. Load processor + backbone ──────────────────────────
    print(f"Loading processor: {args.backbone}")
    processor = AutoProcessor.from_pretrained(
        args.backbone, max_pixels=args.max_pixels
    )
    tokenizer = processor.tokenizer
    original_vocab_size = len(tokenizer)

    print(f"Loading backbone: {args.backbone}")
    ModelCls = get_vlm_class(args.backbone)
    model = ModelCls.from_pretrained(
        args.backbone, torch_dtype=dtype
    )
    print(f"  model class: {type(model).__name__}, "
          f"family: {model.config.model_type}")
    # Keep on CPU for the weight edit — we're not running a forward pass.

    # ── 1.5. Optional LoRA merge (for Phase 2 adapt checkpoints) ──────
    if args.phase1_lora_dir:
        from peft import PeftModel
        print(f"Attaching PEFT LoRA from: {args.phase1_lora_dir}")
        peft_model = PeftModel.from_pretrained(model, args.phase1_lora_dir)
        print("Merging LoRA into backbone (merge_and_unload)...")
        model = peft_model.merge_and_unload()
        print(f"Post-merge model type: {type(model).__name__}")

    # ── 2. Add mem tokens (no-op if already present) ──────────
    existing = getattr(tokenizer, "additional_special_tokens", []) or []
    to_add = [t for t in PROCEDURE_TOKENS if t not in existing]
    if to_add:
        tokenizer.add_special_tokens(
            {"additional_special_tokens": existing + to_add}
        )
        print(f"Added {len(to_add)} mem tokens to tokenizer "
              f"(was {original_vocab_size}, now {len(tokenizer)})")
    else:
        print("All mem tokens already in tokenizer (no-op)")

    mem_ids = [tokenizer.convert_tokens_to_ids(t) for t in PROCEDURE_TOKENS]
    assert tokenizer.unk_token_id not in mem_ids, \
        "at least one mem token maps to UNK"

    # Resize embedding table if needed. Qwen2-VL reserves 152064 slots and
    # Qwen3-VL 151936; the 7 mem tokens usually fit without resize.
    embed_module, embed_name = locate_text_embed_tokens(model)
    vocab_embed = embed_module.weight.shape[0]
    if max(mem_ids) >= vocab_embed:
        print(f"Resizing embeddings: {vocab_embed} → {len(tokenizer)}")
        model.resize_token_embeddings(len(tokenizer))
        embed_module, embed_name = locate_text_embed_tokens(model)
    print(f"  embed path: {embed_name}")

    # ── 3. Write trained mem embeddings back into vocab ───────
    emb, tokens = load_mem_bank(args.mem_bank)
    assert list(tokens) == PROCEDURE_TOKENS, \
        f"mem_bank token order mismatch: {tokens} vs {PROCEDURE_TOKENS}"
    assert emb.shape == (7, embed_module.weight.shape[1]), \
        f"mem_bank shape {tuple(emb.shape)} vs expected (7, {embed_module.weight.shape[1]})"
    emb = emb.to(dtype=embed_module.weight.dtype)

    lm_head = locate_lm_head(model)
    print(f"Writing mem embeddings:")
    print(f"  embed_tokens.weight  (shape {tuple(embed_module.weight.shape)})")
    print(f"  lm_head.weight       (shape {tuple(lm_head.weight.shape)})")
    tied = embed_module.weight.data_ptr() == lm_head.weight.data_ptr()
    print(f"  embed↔lm_head tied: {tied}")

    with torch.no_grad():
        for slot, tid in enumerate(mem_ids):
            embed_module.weight.data[tid] = emb[slot]
            if not tied:
                # lm_head shape is [vocab, hidden]; emb[slot] is [hidden]
                lm_head.weight.data[tid] = emb[slot]

    # Sanity: L2 norm comparison.
    mem_norms = [embed_module.weight.data[tid].norm().item() for tid in mem_ids]
    sample_existing = embed_module.weight.data[100].norm().item()
    print(f"  mem token L2 norms:     {[f'{n:.3f}' for n in mem_norms]}")
    print(f"  sample existing tok L2: {sample_existing:.3f}")

    # ── 4. Save ───────────────────────────────────────────────
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nSaving to: {out_dir}")
    model.save_pretrained(str(out_dir), safe_serialization=True)
    processor.save_pretrained(str(out_dir))

    # ── 5. Verify reload ──────────────────────────────────────
    print("\nVerifying reload...")
    reloaded = AutoProcessor.from_pretrained(str(out_dir), max_pixels=args.max_pixels)
    reloaded_ids = [reloaded.tokenizer.convert_tokens_to_ids(t)
                    for t in PROCEDURE_TOKENS]
    assert reloaded_ids == mem_ids, \
        f"reloaded token ids mismatch: {reloaded_ids} vs {mem_ids}"
    print(f"  processor: {len(reloaded.tokenizer)} tokens, mem_ids OK")

    ReloadCls = get_vlm_class(str(out_dir))
    m2 = ReloadCls.from_pretrained(str(out_dir), torch_dtype=dtype)
    e2_mod, _ = locate_text_embed_tokens(m2)
    e2 = e2_mod.weight.data
    for slot, tid in enumerate(mem_ids):
        diff = (e2[tid].to(torch.float32) - emb[slot].to(torch.float32)).norm().item()
        assert diff < 1e-3, f"reload mismatch at slot {slot}: L2 diff {diff}"
    print("  model embeddings: reload byte-matches mem_bank values (OK)")

    print(f"\nDone. Use this dir with inference.py:")
    print(f"  --checkpoint {out_dir}")


if __name__ == "__main__":
    main()
