"""
Phase B inference — run Qwen2-VL-7B or saved TokMem checkpoint over the
AndroidControl test set. Produces raw predictions.jsonl; downstream
strip_mem_token.py converts it to a form compatible with the official
ac_eval.py.

Supported:
  --dataset      ac_high | ac_low
  --mode         soft    | oracle
  --shard N/M    optional sharding for multi-GPU parallelism
  --limit N      sanity-check mode (first N samples)

Design notes:
  * Model loaded via standard from_pretrained — works for:
      – Raw Qwen2-VL-7B (no mem tokens; strip_mem_token.py is a no-op then)
      – TokMem HF checkpoint saved by save_checkpoint.py (mem tokens are
        already in vocab + embeddings merged back, so generate() emits them
        naturally; v1 layout emits at position 0, v2 mem_before_action
        layout emits mid-response between thought and "action:").
  * Oracle mode uses a stateful LogitsProcessor that detects the FIRST
    moment the model is about to commit a routing decision — i.e. the next
    greedy token is either (a) any of the 7 mem tokens, or (b) an
    "action"-start token (because the model skipped the mem token and
    jumped straight to the action field). At that moment the processor
    overwrites the logits to force the GT-derived mem token, then stands
    down for the rest of generation. This works uniformly for both layouts:
      – v1 (mem_first):          fires at step 0, forces correct mem.
      – v2 (mem_before_action):  fires mid-gen once thought is complete.
    No pre-prepended mem token on input_ids, no forced_prefix string
    concatenation — the mem token lives inside the generated text.
  * Output format mirrors the official qwen2vl_inference.py exactly so that
    ac_eval.py works without modification.
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoProcessor, LogitsProcessor, LogitsProcessorList
from qwen_vl_utils import process_vision_info

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model_utils import get_vlm_class


class OracleMemForcer(LogitsProcessor):
    """Force the GT-derived mem token on the first mem-or-action-start step.

    The processor watches each generation step. As soon as the greedy top-1
    of the incoming logits is any token in `trigger_ids` (the 7 mem tokens
    plus the "action"-start token id), it overwrites the logits so the
    `oracle_mem_id` becomes the argmax, then latches `fired=True` so the
    rest of generation proceeds without intervention.

    Notes:
      * The processor only changes the NEXT token the model is about to
        commit; it does not retroactively edit tokens already committed.
      * Greedy decode (do_sample=False, num_beams=1) is assumed.
      * We use -inf / +inf overwriting (safe for float16/bf16 because
        LogitsProcessor receives fp32 tensors in HF), falling back to
        torch.finfo bounds where needed.
    """

    def __init__(self, trigger_ids, oracle_mem_id):
        self.trigger_ids = set(int(t) for t in trigger_ids)
        self.oracle_mem_id = int(oracle_mem_id)
        self.fired = False

    def reset(self):
        self.fired = False

    def __call__(self, input_ids, scores):
        if self.fired:
            return scores
        top = int(scores[0].argmax().item())
        if top in self.trigger_ids:
            neg_inf = torch.finfo(scores.dtype).min
            scores[0, :] = neg_inf
            scores[0, self.oracle_mem_id] = 0.0
            self.fired = True
        return scores


MEM_TOKENS = [
    "<MEM_click>", "<MEM_type>", "<MEM_scroll>", "<MEM_open_app>",
    "<MEM_navigate_back>", "<MEM_long_press>", "<MEM_wait>",
]
ACTION_TO_MEM = {k: f"<MEM_{k}>" for k in [
    "click", "type", "scroll", "open_app", "navigate_back", "long_press", "wait",
]}
# AC test uses 'input_text' where training uses 'type'; ac_eval treats them
# as equivalent at scoring time, so oracle should force <MEM_type> for both.
ACTION_TO_MEM["input_text"] = "<MEM_type>"

EVAL_JSON_DIR = Path(
    "/gfs/space/private/xb/gui-agent/OS-Genesis/"
    "evaluation/eval_json_files"
)
SCREENSHOT_ROOT_DEFAULT = Path(
    "/gfs/space/private/xb/gui-agent/OS-Genesis/"
    "evaluation/android_control"
)

ACTION_TYPE_RE = re.compile(r'"action_type"\s*:\s*"(\w+)"')


def parse_shard(spec):
    """Parse '0/4' → (shard=0, total=4). Single-process = '0/1'."""
    if "/" not in spec:
        raise ValueError(f"expected N/M, got {spec!r}")
    a, b = spec.split("/", 1)
    return int(a), int(b)


def build_messages(question_text, image_path):
    before, after = question_text.split("<image>", 1)
    return [{
        "role": "user",
        "content": [
            {"type": "text",  "text": before},
            {"type": "image", "image": image_path},
            {"type": "text",  "text": after},
        ],
    }]


def gt_action_type(sample):
    m = ACTION_TYPE_RE.search(sample["conversations"][1]["value"])
    return m.group(1) if m else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True,
                   help="HF model dir (base Qwen2-VL or saved TokMem ckpt)")
    p.add_argument("--dataset", choices=["ac_high", "ac_low"], required=True)
    p.add_argument("--mode", choices=["soft", "oracle"], default="soft")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max-new-tokens", type=int, default=999)
    p.add_argument("--max-pixels", type=int, default=1024 * 1024)
    p.add_argument("--screenshot-root", default=str(SCREENSHOT_ROOT_DEFAULT),
                   help="prepended to each sample's image field")
    p.add_argument("--shard", default="0/1",
                   help="N/M for multi-process sharding")
    p.add_argument("--limit", type=int, default=None,
                   help="only process first N samples (sanity mode)")
    p.add_argument("--out-suffix", default="",
                   help="extra suffix before .jsonl (e.g. '_sanity')")
    args = p.parse_args()

    shard_idx, shard_total = parse_shard(args.shard)
    assert 0 <= shard_idx < shard_total

    dev_idx = torch.device(args.device).index or 0
    torch.cuda.set_device(dev_idx)

    # ── Load test set ─────────────────────────────────────────
    eval_json = EVAL_JSON_DIR / f"{args.dataset}_processing.jsonl"
    with open(eval_json) as f:
        all_samples = [json.loads(line) for line in f]
    if args.limit:
        all_samples = all_samples[:args.limit]

    # Shard by modulo.
    samples = [s for i, s in enumerate(all_samples) if i % shard_total == shard_idx]
    print(f"[shard {shard_idx}/{shard_total}] samples: {len(samples)} "
          f"out of {len(all_samples)} total")

    # ── Load model + processor ────────────────────────────────
    print(f"Loading processor: {args.checkpoint}")
    processor = AutoProcessor.from_pretrained(args.checkpoint,
                                              max_pixels=args.max_pixels)
    print(f"Loading model: {args.checkpoint}")
    t0 = time.time()
    ModelCls = get_vlm_class(args.checkpoint)
    model = ModelCls.from_pretrained(
        args.checkpoint, torch_dtype=torch.bfloat16,
    ).to(args.device).eval()
    print(f"Model loaded in {time.time()-t0:.1f}s "
          f"(class={type(model).__name__}, family={model.config.model_type})")

    # ── Resolve mem token ids (None if not in vocab — e.g. base model) ──
    mem_ids = {}
    for tok in MEM_TOKENS:
        tid = processor.tokenizer.convert_tokens_to_ids(tok)
        if tid is not None and tid != processor.tokenizer.unk_token_id:
            mem_ids[tok] = tid
    if args.mode == "oracle":
        if len(mem_ids) != 7:
            raise RuntimeError(
                f"oracle mode requires all 7 mem tokens in vocab, "
                f"found {len(mem_ids)}: {list(mem_ids.keys())}"
            )
    else:
        if mem_ids:
            print(f"[info] mem tokens in vocab: {list(mem_ids.keys())}")
        else:
            print("[info] no mem tokens in vocab (base model mode)")

    # ── Resolve "action"-start token ids for oracle trigger set ──
    # When a TokMem model skips the mem token and goes straight to "action:",
    # we want to intercept that moment and still inject oracle mem. The
    # tokenizer produces different ids depending on preceding context, so we
    # probe several surrounding contexts and collect every distinct id that
    # corresponds to the leading "action" piece.
    action_start_ids = set()
    if args.mode == "oracle":
        tk = processor.tokenizer
        for probe in ["action", "\naction", ".\naction", "\nact", "action:"]:
            ids = tk.encode(probe, add_special_tokens=False)
            if not ids:
                continue
            # The "action" piece is the FIRST non-whitespace token of the probe.
            # For "\naction" the tokenizer may fuse into "\n" + "action" or
            # ".\n" + "action" etc. We walk until we find a token whose decoded
            # form contains "action".
            for tid in ids:
                decoded = tk.decode([tid])
                if "action" in decoded:
                    action_start_ids.add(int(tid))
                    break
        print(f"[oracle] action-start trigger ids: {sorted(action_start_ids)} "
              f"(decoded: {[tk.decode([i]) for i in sorted(action_start_ids)]})")

    # ── Output path ───────────────────────────────────────────
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_name = Path(args.checkpoint).name
    suffix = args.out_suffix or ""
    out_file = out_dir / (
        f"{ckpt_name}_{args.dataset}_{args.mode}"
        f"{suffix}_shard{shard_idx}of{shard_total}.jsonl"
    )
    print(f"Writing predictions to: {out_file}")

    pad_id = processor.tokenizer.pad_token_id or 151643
    screenshot_root = Path(args.screenshot_root)

    # ── Generation loop ───────────────────────────────────────
    t_loop = time.time()
    with open(out_file, "w") as fout:
        for item in tqdm(samples, desc=f"{args.dataset}/{args.mode}"):
            image_relpath = item["image"]
            image_path = str(screenshot_root / image_relpath)
            question = item["conversations"][0]["value"]

            try:
                messages = build_messages(question, image_path)
                text = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                )
                image_inputs, video_inputs = process_vision_info(messages)
                inputs = processor(
                    text=[text], images=image_inputs, videos=video_inputs,
                    padding=True, return_tensors="pt",
                )
                inputs = {k: v.to(args.device) if hasattr(v, "to") else v
                          for k, v in inputs.items()}
                if "pixel_values" in inputs:
                    inputs["pixel_values"] = inputs["pixel_values"].to(
                        dtype=torch.bfloat16
                    )
            except Exception as e:
                print(f"  [skip] item {item['id']}: processor error: {e}")
                continue

            # Oracle: construct a per-sample LogitsProcessor that forces the
            # GT mem token on the first mem-or-action-start step. No changes
            # to input_ids / attention_mask / mm_token_type_ids — the mem
            # token lands inside the generated text.
            logits_list = None
            oracle_target = None
            if args.mode == "oracle":
                atype = gt_action_type(item)
                if atype in ACTION_TO_MEM:
                    mem_tok_str = ACTION_TO_MEM[atype]
                    oracle_target = mem_tok_str
                    forcer = OracleMemForcer(
                        trigger_ids=list(mem_ids.values()) + list(action_start_ids),
                        oracle_mem_id=mem_ids[mem_tok_str],
                    )
                    logits_list = LogitsProcessorList([forcer])
                # else: GT action_type not in our 7 (e.g. "answer") → soft run

            prompt_len = inputs["input_ids"].shape[1]
            gen_kwargs = dict(
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=pad_id,
            )
            if logits_list is not None:
                gen_kwargs["logits_processor"] = logits_list
            with torch.inference_mode():
                gen = model.generate(**inputs, **gen_kwargs)
            trimmed = gen[0, prompt_len:]
            text_out = processor.tokenizer.decode(
                trimmed, skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            text_out = text_out.replace("<|im_end|>", "").rstrip()
            pred = text_out

            record = {
                "question_id": item["id"],
                "image_id": image_relpath.replace(".png", ""),
                "prompt": text,
                "pred": pred,
                "model_id": ckpt_name,
                "metadata": {
                    "mode": args.mode,
                    "oracle_target": oracle_target,
                    "oracle_fired": (
                        bool(logits_list and logits_list[0].fired)
                        if logits_list is not None else None
                    ),
                },
                "task_name": "task2action",
                "string_format": "CSV_String",
                "position_format": "related",
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            fout.flush()

    dt = time.time() - t_loop
    print(f"\nDone. {len(samples)} samples in {dt/60:.1f} min "
          f"({dt/max(1,len(samples)):.2f} s/sample)")


if __name__ == "__main__":
    main()
