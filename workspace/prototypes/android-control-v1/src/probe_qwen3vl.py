"""
Qwen3-VL-4B-Instruct model probe — runs BEFORE any training code is written.

Reports:
  1. Config structure: hidden_size, layers, vocab, tie_word_embeddings
  2. Processor: max_pixels / min_pixels setup
  3. Chat template: locate <|im_start|>assistant\\n token pattern
  4. Module path to embed_tokens + lm_head + tie status
  5. LoRA target module names available (q_proj/v_proj presence)
  6. qwen_vl_utils compatibility
  7. Quick forward — measure VRAM for one sample
"""

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoProcessor


MODEL_ROOT = Path("/gfs/space/private/xb/gui-agent/workspace/models/Qwen3-VL-4B-Instruct")
SCREENSHOT = Path(
    "/gfs/space/private/xb/gui-agent/OS-Genesis/"
    "evaluation/android_control/android_control/screenshots/episode_140_screenshot_0.png"
)


def banner(s):
    print("\n" + "=" * 72 + f"\n {s}\n" + "=" * 72)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:3")
    p.add_argument("--skip-load", action="store_true",
                   help="skip loading weights onto GPU (config + processor only)")
    args = p.parse_args()

    # ── 1. Config ─────────────────────────────────────────────
    banner("1. AutoConfig")
    cfg = AutoConfig.from_pretrained(str(MODEL_ROOT), trust_remote_code=True)
    print(f"architectures: {cfg.architectures}")
    print(f"model_type: {cfg.model_type}")
    print(f"root vocab_size: {getattr(cfg, 'vocab_size', '?')}")
    print(f"root hidden_size: {getattr(cfg, 'hidden_size', '?')}")
    print(f"root tie_word_embeddings: {getattr(cfg, 'tie_word_embeddings', '?')}")
    tc = getattr(cfg, "text_config", None)
    if tc is not None:
        print(f"\ntext_config:")
        for k in ["hidden_size", "num_hidden_layers", "num_attention_heads",
                  "num_key_value_heads", "vocab_size", "intermediate_size",
                  "max_position_embeddings", "tie_word_embeddings",
                  "rope_scaling"]:
            v = getattr(tc, k, None)
            if v is not None:
                print(f"  {k}: {v}")
    vc = getattr(cfg, "vision_config", None)
    if vc is not None:
        print(f"\nvision_config:")
        for k in ["hidden_size", "num_hidden_layers", "patch_size",
                  "temporal_patch_size", "merge_size", "in_channels",
                  "out_hidden_size", "num_attention_heads"]:
            v = getattr(vc, k, None)
            if v is not None:
                print(f"  {k}: {v}")

    # ── 2. Processor ──────────────────────────────────────────
    banner("2. AutoProcessor")
    proc = AutoProcessor.from_pretrained(str(MODEL_ROOT), trust_remote_code=True)
    print(f"processor class: {type(proc).__name__}")
    print(f"tokenizer class: {type(proc.tokenizer).__name__}")
    print(f"tokenizer.vocab_size: {proc.tokenizer.vocab_size}")
    print(f"len(tokenizer): {len(proc.tokenizer)}")

    ip = getattr(proc, "image_processor", None)
    if ip is not None:
        print(f"\nimage_processor class: {type(ip).__name__}")
        for k in ["min_pixels", "max_pixels", "patch_size", "temporal_patch_size",
                  "merge_size", "image_mean", "image_std", "size"]:
            v = getattr(ip, k, None)
            if v is not None:
                print(f"  {k}: {v}")

    # Test max_pixels override at from_pretrained time
    print("\nTesting max_pixels=1024*1024 override:")
    proc_mp = AutoProcessor.from_pretrained(str(MODEL_ROOT), max_pixels=1024*1024)
    ip2 = getattr(proc_mp, "image_processor", None)
    if ip2 is not None:
        # Qwen3-VL stores size as SizeDict with longest_edge (max total pixels)
        print(f"  image_processor.size: {getattr(ip2, 'size', None)}")
        print(f"  max_pixels attr: {getattr(ip2, 'max_pixels', None)}")
        print(f"  min_pixels attr: {getattr(ip2, 'min_pixels', None)}")

    # ── 3. Chat template ──────────────────────────────────────
    banner("3. Chat template + token pattern")
    # Try both with and without image — some chat templates route differently
    print("--- Text-only user+assistant ---")
    msgs_txt = [
        {"role": "user", "content": "Click button X."},
        {"role": "assistant", "content": "<MEM_click>Low-level thought: click.\naction: {\"action_type\":\"click\",\"x\":100,\"y\":200}"},
    ]
    t_full_txt = proc.apply_chat_template(msgs_txt, tokenize=False, add_generation_prompt=False)
    print(repr(t_full_txt))

    msgs_txt_prompt = [{"role": "user", "content": "Click button X."}]
    t_prompt_txt = proc.apply_chat_template(msgs_txt_prompt, tokenize=False, add_generation_prompt=True)
    print("\n--- user-only with add_generation_prompt ---")
    print(repr(t_prompt_txt))

    # Critical: check that full = prefix(user) + assistant content. Required by
    # data_loader's prefix-based loss mask strategy.
    if t_full_txt.startswith(t_prompt_txt):
        print(f"\n  ✓ full STARTS WITH prompt prefix — prefix-based loss mask will work")
        tail = t_full_txt[len(t_prompt_txt):]
        print(f"  assistant-section tail: {tail!r}")
    else:
        print(f"\n  ✗ full does NOT start with prompt prefix!")
        # Find longest common prefix
        lcp = 0
        for a, b in zip(t_full_txt, t_prompt_txt):
            if a == b: lcp += 1
            else: break
        print(f"  LCP length: {lcp}")
        print(f"  full[{lcp}:{lcp+60}]:   {t_full_txt[lcp:lcp+60]!r}")
        print(f"  prompt[{lcp}:{lcp+60}]: {t_prompt_txt[lcp:lcp+60]!r}")

    # Inspect token ids for markers
    print("\n--- Key token/pattern ids ---")
    for s in ["<|im_start|>", "<|im_end|>",
              "<|im_start|>assistant\n",
              "<|im_start|>user\n",
              "assistant", "user", "\n"]:
        ids = proc.tokenizer.encode(s, add_special_tokens=False)
        print(f"  {s!r:<36} → {ids}")

    ast_attr = getattr(proc.tokenizer, "additional_special_tokens", None)
    if ast_attr is None:
        # Qwen2Tokenizer (non-Fast) exposes them via special_tokens_map
        stm = getattr(proc.tokenizer, "special_tokens_map", {})
        ast_list = stm.get("additional_special_tokens", []) or []
    else:
        ast_list = ast_attr
    specials = {k: proc.tokenizer.convert_tokens_to_ids(k) for k in ast_list}
    print(f"\nadditional_special_tokens: {len(specials)} tokens")
    if specials:
        for k, v in list(specials.items())[:10]:
            print(f"  {k!r}: {v}")

    # ── 4-6: Module structure + qwen_vl_utils ─────────────────
    if args.skip_load:
        print("\n(--skip-load) Skipping model load + forward.")
        return

    banner("4. Load model + inspect embed / lm_head paths")
    # Pick the right class
    try:
        from transformers import Qwen3VLForConditionalGeneration as ModelCls
        cls_name = "Qwen3VLForConditionalGeneration"
    except ImportError:
        from transformers import AutoModelForVision2Seq as ModelCls
        cls_name = "AutoModelForVision2Seq"
    print(f"Using model class: {cls_name}")

    t0 = time.time()
    model = ModelCls.from_pretrained(str(MODEL_ROOT),
                                     torch_dtype=torch.bfloat16,
                                     trust_remote_code=True).to(args.device).eval()
    print(f"Load time: {time.time()-t0:.1f}s")
    total = sum(p.numel() for p in model.parameters())
    print(f"Total params: {total:,} ({total/1e9:.2f}B)")

    # Walk model to find Embedding modules
    print("\nAll nn.Embedding modules:")
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Embedding):
            print(f"  {name}: {tuple(mod.weight.shape)}")

    # lm_head search
    print("\nlm_head search:")
    for name, mod in model.named_modules():
        if "lm_head" in name and hasattr(mod, "weight"):
            print(f"  {name}: shape {tuple(mod.weight.shape)}")

    # Check dtype of embed weight
    # Attempt canonical paths used by Qwen2-VL and Qwen3-VL variants
    candidate_paths = [
        ("model.model.language_model.embed_tokens", "Qwen2-VL style"),
        ("model.language_model.embed_tokens", "alt 1"),
        ("model.model.embed_tokens", "plain LM style"),
        ("language_model.model.embed_tokens", "alt 2"),
    ]
    print("\nCanonical-path probes:")
    for path, note in candidate_paths:
        obj = model
        ok = True
        for part in path.split("."):
            obj = getattr(obj, part, None)
            if obj is None: ok = False; break
        tag = "FOUND" if ok else "not found"
        if ok and hasattr(obj, "weight"):
            print(f"  {path:<50} [{tag}] shape={tuple(obj.weight.shape)} ({note})")
        else:
            print(f"  {path:<50} [{tag}] ({note})")

    # lm_head path
    lm = getattr(model, "lm_head", None)
    print(f"\nmodel.lm_head: {'yes' if lm is not None else 'no'}")

    # Tie check
    banner("4b. embed ↔ lm_head tied?")
    # Find any Embedding + lm_head pair sharing data_ptr
    embed_mods = [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.Embedding)]
    if lm is not None:
        lm_ptr = lm.weight.data_ptr()
        for name, em in embed_mods:
            print(f"  {name}.weight.data_ptr == lm_head.weight.data_ptr: "
                  f"{em.weight.data_ptr() == lm_ptr}")

    # ── 5. LoRA target names ──────────────────────────────────
    banner("5. LoRA target module names (look for q_proj / v_proj)")
    have_q = sum(1 for n, _ in model.named_modules() if n.endswith(".q_proj"))
    have_v = sum(1 for n, _ in model.named_modules() if n.endswith(".v_proj"))
    have_k = sum(1 for n, _ in model.named_modules() if n.endswith(".k_proj"))
    have_o = sum(1 for n, _ in model.named_modules() if n.endswith(".o_proj"))
    print(f"  .q_proj count: {have_q}")
    print(f"  .v_proj count: {have_v}")
    print(f"  .k_proj count: {have_k}")
    print(f"  .o_proj count: {have_o}")
    # Sample names to understand path
    sample = [n for n, _ in model.named_modules() if n.endswith(".q_proj")][:3]
    if sample:
        print(f"  example q_proj paths: {sample}")

    # ── 6. qwen_vl_utils compatibility ────────────────────────
    banner("6. qwen_vl_utils compatibility")
    try:
        from qwen_vl_utils import process_vision_info
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": str(SCREENSHOT)},
            {"type": "text", "text": "What's on the screen?"},
        ]}]
        image_inputs, video_inputs = process_vision_info(msgs)
        print(f"  process_vision_info OK: image_inputs={type(image_inputs)}, "
              f"video_inputs={type(video_inputs)}")
        if isinstance(image_inputs, list) and image_inputs:
            print(f"  first image: {type(image_inputs[0]).__name__}, "
                  f"size={image_inputs[0].size if hasattr(image_inputs[0], 'size') else '?'}")
    except Exception as e:
        print(f"  FAILED: {e}")

    # ── 7. VRAM probe: single forward ─────────────────────────
    banner("7. Single-sample forward VRAM probe")
    dev = torch.device(args.device)
    torch.cuda.set_device(dev.index if dev.index is not None else 0)
    try:
        torch.cuda.reset_peak_memory_stats(dev.index if dev.index is not None else 0)
    except Exception:
        pass

    msgs = [{"role": "user", "content": [
        {"type": "image", "image": str(SCREENSHOT)},
        {"type": "text", "text": "Describe the screen in one sentence."},
    ]}]
    text = proc_mp.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(msgs)
    inputs = proc_mp(text=[text], images=image_inputs, videos=video_inputs,
                    padding=True, return_tensors="pt")
    # Ensure dtype for pixel_values matches model dtype
    for k in inputs:
        if hasattr(inputs[k], "to"):
            inputs[k] = inputs[k].to(args.device)
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
    print(f"  input_ids.shape: {tuple(inputs['input_ids'].shape)}")
    if "pixel_values" in inputs:
        print(f"  pixel_values.shape: {tuple(inputs['pixel_values'].shape)}")
    if "mm_token_type_ids" in inputs:
        print(f"  mm_token_type_ids.shape: {tuple(inputs['mm_token_type_ids'].shape)}")

    t0 = time.time()
    with torch.inference_mode():
        gen = model.generate(**inputs, max_new_tokens=32, do_sample=False)
    gen_trimmed = gen[0, inputs["input_ids"].shape[1]:]
    print(f"  generate time: {time.time()-t0:.2f}s")
    print(f"  gen_text: {proc.tokenizer.decode(gen_trimmed, skip_special_tokens=False)!r}")
    alloc = torch.cuda.memory_allocated(dev.index or 0) / 1e9
    peak = torch.cuda.max_memory_allocated(dev.index or 0) / 1e9
    print(f"  VRAM allocated now: {alloc:.2f} GB")
    print(f"  VRAM peak during forward: {peak:.2f} GB")

    # Estimate for full SFT: ~4× peak for Adam states (model + grad + 2 opt)
    est_full = peak * 4  # rough: bf16 model + fp32 grad + 2 Adam states
    print(f"  [estimate] full SFT peak (bf16 fwd + fp32 grad+adam): ~{est_full:.1f} GB")
    print(f"  [estimate] with gradient checkpointing: ~{est_full*0.6:.1f} GB")


if __name__ == "__main__":
    main()
