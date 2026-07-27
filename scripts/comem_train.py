"""CoMEM continuous-memory model + training pipeline for Qwen3-VL-4B (tf 5.5.0).

Brings together:
  * CoMEMEncoder  - shared Qwen3-VL backbone (+LoRA) and Q-Former (comem_encoder.py)
  * TrajectoryRetriever - CLIP top-3 retrieval (retrieval.py)
  * 24 episodic memory tokens injected as a prefix, DeepStack-aware, into a frozen
    (adapter-disabled) backbone that generates the action (CE loss).

Memory optimization: a SINGLE backbone is shared. Encoding runs with the LoRA adapter
ENABLED; generation runs inside `backbone.disable_adapter()` so the same weights act as
a frozen generator (CoMEM's two-model design collapsed to one).

This module is import-safe (no model load at import). Training is only triggered via
`python scripts/comem_train.py ...` and is NOT run during sanity checks.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import data_utils as du
from comem_encoder import CoMEMEncoder

IGNORE_INDEX = -100


# ----------------------------------------------------------------------------------
# Input builders (processor wrapping)
# ----------------------------------------------------------------------------------
def configure_image_budget(processor, max_pixels: int = 200704, min_pixels: int = 50176):
    """Cap per-image resolution to control vision-token count (mobile screenshots are
    tall: a 1080x2400 frame is ~2500 vision tokens at the default budget). 200704 =
    256*28*28 keeps ~200 tokens/image. Applied in-place on the shared processor."""
    ip = processor.image_processor
    try:
        ip.size["longest_edge"] = int(max_pixels)
        ip.size["shortest_edge"] = int(min_pixels)
    except Exception:
        ip.max_pixels = int(max_pixels)
        ip.min_pixels = int(min_pixels)
    return processor


def build_trajectory_inputs(
    processor,
    trajectory: Dict,
    image_dir: Path,
    max_steps: int = 6,
) -> Optional[Dict[str, torch.Tensor]]:
    """Processor inputs for a retrieved trajectory: one user turn per step
    (screenshot + action text). Mirrors CoMEM's experience formatting."""
    steps = trajectory["steps"][:max_steps]
    messages = []
    images = []
    for st in steps:
        img_path = image_dir / st["image"]
        if not img_path.exists():
            continue
        img = Image.open(img_path).convert("RGB")
        images.append(img)
        action_text = du.strip_mem_token(st["action"]).strip()
        messages.append(
            {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": action_text}]}
        )
    if not messages:
        return None
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    inputs = processor(text=[text], images=images, padding=False, return_tensors="pt")
    return dict(inputs)


def build_query_inputs(
    processor,
    sample: du.ACSample,
    with_target: bool = False,
) -> Dict[str, torch.Tensor]:
    """Processor inputs for the current step. If with_target, also returns labels
    (prompt masked to IGNORE_INDEX) for CE training."""
    prompt_messages = du.build_messages(sample, include_assistant=False)
    from qwen_vl_utils import process_vision_info

    prompt_text = processor.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(prompt_messages)

    if not with_target:
        inputs = processor(
            text=[prompt_text], images=image_inputs or None, videos=video_inputs or None,
            padding=False, return_tensors="pt",
        )
        return dict(inputs)

    full_messages = du.build_messages(sample, include_assistant=True)
    full_text = processor.apply_chat_template(full_messages, tokenize=False, add_generation_prompt=False)
    prompt_ids = processor(
        text=[prompt_text], images=image_inputs or None, videos=video_inputs or None,
        padding=False, return_tensors="pt",
    )["input_ids"]
    inputs = processor(
        text=[full_text], images=image_inputs or None, videos=video_inputs or None,
        padding=False, return_tensors="pt",
    )
    inputs = dict(inputs)
    labels = inputs["input_ids"].clone()
    prompt_len = prompt_ids.shape[-1]
    labels[:, :prompt_len] = IGNORE_INDEX
    inputs["labels"] = labels
    return inputs


# ----------------------------------------------------------------------------------
# CoMEM model
# ----------------------------------------------------------------------------------
class CoMEMModel(nn.Module):
    def __init__(self, encoder: CoMEMEncoder, max_mem_tokens: int = 24):
        super().__init__()
        self.encoder = encoder
        self.max_mem_tokens = max_mem_tokens  # 3 trajectories x 8 tokens

    # -- memory construction ---------------------------------------------------------
    def _cap_or_pad(self, mem: torch.Tensor) -> torch.Tensor:
        """Force the memory length to exactly max_mem_tokens (truncate or tile-pad)."""
        n = mem.shape[1]
        target = self.max_mem_tokens
        if n == target:
            return mem
        if n > target:
            return mem[:, :target, :]
        reps = (target + n - 1) // n
        tiled = mem.repeat(1, reps, 1)
        return tiled[:, :target, :]

    def build_memory(self, experience_inputs_list: List[Dict[str, torch.Tensor]]) -> torch.Tensor:
        """Encode up to 3 retrieved trajectories -> (1, max_mem_tokens, hidden).
        Runs with the LoRA adapter ENABLED."""
        mems = [self.encoder.encode_trajectory(exp) for exp in experience_inputs_list if exp is not None]
        if not mems:
            # zero memory fallback (keeps shapes valid when nothing retrieved)
            h = self.encoder.hidden_size
            return torch.zeros(1, self.max_mem_tokens, h, device=self.encoder.device, dtype=self.encoder.dtype)
        mem = torch.cat(mems, dim=1)
        return self._cap_or_pad(mem)

    # -- DeepStack-aware prefix injection + generation forward -----------------------
    def _build_prefixed_inputs(self, query: Dict[str, torch.Tensor], mem: torch.Tensor):
        """Build [mem_prefix | query] embeds for the generator: returns
        (inputs_embeds, attention_mask, position_ids(3,B,n+L), visual_pos_masks, deepstack)."""
        m = self.encoder.qwen3vl_model
        dev = self.encoder.device
        input_ids = query["input_ids"].to(dev)
        attn = query["attention_mask"].to(dev)
        B = input_ids.shape[0]

        inputs_embeds = m.get_input_embeddings()(input_ids)        # (B, L, H)
        visual_pos_masks = None
        deepstack_visual_embeds = None

        pixel_values = query.get("pixel_values")
        image_grid_thw = query.get("image_grid_thw")
        if pixel_values is not None:
            img_out = m.get_image_features(
                pixel_values.to(dev, self.encoder.dtype), image_grid_thw.to(dev), return_dict=True
            )
            image_embeds = torch.cat(img_out.pooler_output, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            deepstack_visual_embeds = img_out.deepstack_features
            image_mask, _ = m.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
            visual_pos_masks = image_mask[..., 0]                  # (B, L)

        # raw (current-step) mrope positions, then offset by the prefix length
        position_ids, _ = m.get_rope_index(
            input_ids=input_ids,
            mm_token_type_ids=query.get("mm_token_type_ids").to(dev) if query.get("mm_token_type_ids") is not None else None,
            image_grid_thw=image_grid_thw.to(dev) if image_grid_thw is not None else None,
            attention_mask=attn,
        )                                                          # (3, B, L)

        n = mem.shape[1]
        mem = mem.to(inputs_embeds.device, inputs_embeds.dtype)
        inputs_embeds = torch.cat([mem, inputs_embeds], dim=1)     # (B, n+L, H)
        attn = torch.cat([torch.ones(B, n, device=dev, dtype=attn.dtype), attn], dim=1)

        mem_pos = torch.arange(n, device=dev).view(1, 1, -1).expand(3, B, -1).to(position_ids.dtype)
        position_ids = torch.cat([mem_pos, position_ids.to(dev) + n], dim=2)  # (3, B, n+L)

        if visual_pos_masks is not None:
            mem_vmask = torch.zeros(B, n, dtype=torch.bool, device=dev)
            visual_pos_masks = torch.cat([mem_vmask, visual_pos_masks], dim=1)  # (B, n+L)

        return inputs_embeds, attn, position_ids, visual_pos_masks, deepstack_visual_embeds

    def _gen_forward(self, query: Dict[str, torch.Tensor], mem: torch.Tensor) -> torch.Tensor:
        """Return logits for [mem_prefix | query] of shape (1, n+L, vocab) (training path).
        Must be called inside `self.encoder.backbone.disable_adapter()`."""
        m = self.encoder.qwen3vl_model
        inputs_embeds, attn, position_ids, vpm, deepstack = self._build_prefixed_inputs(query, mem)
        out = m.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attn,
            position_ids=position_ids,
            visual_pos_masks=vpm,
            deepstack_visual_embeds=deepstack,
            use_cache=False,
        )
        return self.encoder.lm_head(out.last_hidden_state)

    def forward(
        self,
        query_inputs: Dict[str, torch.Tensor],
        experience_inputs_list: List[Dict[str, torch.Tensor]],
        labels: Optional[torch.Tensor] = None,
    ):
        mem = self.build_memory(experience_inputs_list)            # adapter ON
        n = mem.shape[1]
        with self.encoder.backbone.disable_adapter():              # frozen generator
            logits = self._gen_forward(query_inputs, mem)
        loss = None
        if labels is not None:
            labels = labels.to(logits.device)
            logits_raw = logits[:, n:, :]                          # drop prefix positions
            shift_logits = logits_raw[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)).float(),
                shift_labels.view(-1),
                ignore_index=IGNORE_INDEX,
            )
        return logits, loss

    # -- generation -------------------------------------------------------------------
    @torch.no_grad()
    def generate_action(
        self,
        processor,
        query_inputs: Dict[str, torch.Tensor],
        experience_inputs_list: Optional[List[Dict[str, torch.Tensor]]] = None,
        max_new_tokens: int = 64,
        use_cache: bool = True,
        mem: Optional[torch.Tensor] = None,
        skip_special_tokens: bool = True,
    ) -> str:
        # `mem` may be precomputed (e.g. cached per instruction) to skip re-encoding.
        # skip_special_tokens=False keeps emitted bank-12 <ACT>/<ROLE> tokens (fusion eval).
        if mem is None:
            mem = self.build_memory(experience_inputs_list or [])  # adapter ON
        eos_id = processor.tokenizer.eos_token_id
        with self.encoder.backbone.disable_adapter():              # frozen generator
            if use_cache:
                ids = self._greedy_cached(query_inputs, mem, max_new_tokens, eos_id)
            else:
                ids = self._greedy_nocache(query_inputs, mem, max_new_tokens, eos_id)
        return processor.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    def _greedy_cached(self, query, mem, max_new_tokens, eos_id):
        """KV-cache greedy decode. Prefix vision tokens are all in the prefill; decode
        steps add text tokens only, so mrope positions just increment by 1 per step."""
        from transformers.cache_utils import DynamicCache

        m = self.encoder.qwen3vl_model
        dev = self.encoder.device
        ie, attn, pos, vpm, deepstack = self._build_prefixed_inputs(query, mem)
        cache = DynamicCache(config=self.encoder.vlm.config.text_config)
        out = m.language_model(
            inputs_embeds=ie, attention_mask=attn, position_ids=pos,
            visual_pos_masks=vpm, deepstack_visual_embeds=deepstack,
            past_key_values=cache, use_cache=True,
        )
        cache = out.past_key_values
        next_id = int(self.encoder.lm_head(out.last_hidden_state[:, -1:]).argmax(-1).item())
        cur_pos = int(pos.max().item()) + 1                        # continue text mrope
        full_attn = attn
        generated = []
        for _ in range(max_new_tokens):
            if next_id == eos_id:
                break
            generated.append(next_id)
            tok = m.get_input_embeddings()(torch.tensor([[next_id]], device=dev))
            full_attn = torch.cat([full_attn, torch.ones(1, 1, device=dev, dtype=full_attn.dtype)], dim=1)
            ppos = torch.tensor([cur_pos], device=dev).view(1, 1, 1).expand(3, 1, 1)
            out = m.language_model(
                inputs_embeds=tok, attention_mask=full_attn, position_ids=ppos,
                past_key_values=cache, use_cache=True,
            )
            cache = out.past_key_values
            next_id = int(self.encoder.lm_head(out.last_hidden_state[:, -1:]).argmax(-1).item())
            cur_pos += 1
        return generated

    def _greedy_nocache(self, query, mem, max_new_tokens, eos_id):
        """Fallback O(n^2) greedy (re-forward each step); used to cross-check the cache."""
        dev = self.encoder.device
        cur = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in query.items()}
        generated = []
        for _ in range(max_new_tokens):
            logits = self._gen_forward(cur, mem)
            next_id = int(logits[0, -1].argmax(-1).item())
            if next_id == eos_id:
                break
            generated.append(next_id)
            nt = torch.tensor([[next_id]], device=dev)
            cur["input_ids"] = torch.cat([cur["input_ids"].to(dev), nt], dim=1)
            cur["attention_mask"] = torch.cat(
                [cur["attention_mask"].to(dev), torch.ones(1, 1, device=dev, dtype=cur["attention_mask"].dtype)], dim=1
            )
            if cur.get("mm_token_type_ids") is not None:
                cur["mm_token_type_ids"] = torch.cat(
                    [cur["mm_token_type_ids"].to(dev), torch.zeros(1, 1, device=dev, dtype=cur["mm_token_type_ids"].dtype)], dim=1
                )
        return generated


# ----------------------------------------------------------------------------------
# Training pipeline
# ----------------------------------------------------------------------------------
def _instruction_of(sample: du.ACSample) -> str:
    import re
    m = re.search(r"High-level instruction:\s*(.*)", sample.prompt)
    return m.group(1).split("\n")[0].strip() if m else ""


def _norm(s: str) -> str:
    return (s or "").strip().lower()


def precompute_retrieval(retriever, instructions, top_k=3):
    """Map each UNIQUE instruction -> leak-free top-k trajectory ids.

    Leak prevention: drop any retrieved trajectory whose task_description equals the
    query instruction (the sample's own trajectory in the DB). Returns dict + a count
    of how many self-matches were excluded (should be > 0 since the DB is built from
    the same data)."""
    uniq = sorted(set(i for i in instructions if i))
    mapping = {}
    leak_blocked = 0
    for instr in uniq:
        # exclude_exact=False so we can SEE and COUNT the self-matches we drop
        hits = retriever.retrieve(instr, top_k=top_k + 3, exclude_exact=False)
        kept = []
        for h in hits:
            if _norm(h["task_description"]) == _norm(instr):
                leak_blocked += 1
                continue
            kept.append(h["traj_id"])
            if len(kept) >= top_k:
                break
        mapping[instr] = kept
    return mapping, leak_blocked


class _TrajInputCache:
    """Lazy CPU cache of processor inputs per trajectory id (images are static)."""

    def __init__(self, processor, trajectories, image_dir, max_steps, cap=400):
        self.processor = processor
        self.trajectories = trajectories
        self.image_dir = image_dir
        self.max_steps = max_steps
        self.cap = cap
        self._cache: Dict[int, Optional[Dict[str, torch.Tensor]]] = {}

    def get(self, traj_id):
        if traj_id in self._cache:
            return self._cache[traj_id]
        ti = build_trajectory_inputs(self.processor, self.trajectories[traj_id], self.image_dir, self.max_steps)
        if len(self._cache) < self.cap:
            self._cache[traj_id] = ti           # keep CPU tensors; encode() moves to GPU
        return ti


def run_training(args):
    import json
    import random
    import time
    from transformers import AutoProcessor
    from retrieval import TrajectoryRetriever

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(str(du.BACKBONE_PATH))
    configure_image_budget(processor, max_pixels=args.max_pixels)

    print("Loading CoMEM encoder (shared backbone + LoRA + Q-Former) ...")
    encoder = CoMEMEncoder(str(du.BACKBONE_PATH), num_mem_tokens=args.num_mem_tokens,
                           lora_rank=args.lora_rank, lora_alpha=args.lora_alpha).to(device)
    model = CoMEMModel(encoder, max_mem_tokens=args.num_mem_tokens * 3).to(device)
    print(f"Trainable params: {encoder.num_trainable()/1e6:.1f}M "
          f"(LoRA + Q-Former {encoder.qformer.num_parameters()/1e6:.1f}M)")

    # NOTE: gradient checkpointing is INCOMPATIBLE with our disable_adapter() generation
    # path — checkpointed layers are recomputed during backward, but that recompute runs
    # OUTSIDE the `with disable_adapter()` block, so the adapter flips on and the recomputed
    # activations no longer match the saved (adapter-off) ones. Keep it OFF; the 4B model +
    # single sample + capped resolution fits on one 80GB GPU.
    if args.grad_checkpointing:
        encoder.vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        encoder.backbone.enable_input_require_grads()
        print("Gradient checkpointing: ON")

    # retrieval DB
    retriever = TrajectoryRetriever.load(args.trajectory_db)
    with open(f"{args.trajectory_db}.trajectories.json", encoding="utf-8") as f:
        trajectories = json.load(f)
    image_dir = du.TRAIN_IMAGE_DIR
    traj_cache = _TrajInputCache(processor, trajectories, image_dir, args.max_traj_steps, cap=args.cache_cap)

    samples = du.load_ac_samples(args.jsonl, image_root="train", limit=args.limit, require_images=False)
    samples = [s for s in samples if s.has_target and s.image_path.exists()]
    print(f"Training on {len(samples)} steps.")

    # precompute leak-free retrieval (per unique instruction)
    instrs = [_instruction_of(s) for s in samples]
    instr2trajs, leak_blocked = precompute_retrieval(retriever, instrs, top_k=3)
    covered = sum(1 for i in instrs if instr2trajs.get(i))
    print(f"Retrieval precomputed for {len(instr2trajs)} unique instructions; "
          f"self-matches blocked (leak prevention) = {leak_blocked}; "
          f"samples with >=1 retrieved traj = {covered}/{len(samples)}")

    if args.require_memory:
        # Train only on samples that have >=1 retrieved trajectory (matches CoMEM, which
        # builds training data only from steps with non-empty similar_trajectories). This
        # concentrates the Q-Former learning signal; zero-memory samples are dropped.
        keep = [k for k in range(len(samples)) if instr2trajs.get(instrs[k])]
        samples = [samples[k] for k in keep]
        instrs = [instrs[k] for k in keep]
        print(f"--require-memory: kept {len(samples)} samples with retrieved memory.")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    loss_log = open(out / "loss_curve.jsonl", "w")

    max_steps = args.max_steps if args.max_steps else len(samples) * args.epochs
    optim = torch.optim.AdamW(encoder.trainable_parameters(), lr=args.lr, weight_decay=0.1)
    total_updates = max(1, max_steps // args.grad_accum)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        optim, max_lr=args.lr, total_steps=total_updates + 2,
        pct_start=0.03, anneal_strategy="cos", cycle_momentum=False,
    ) if args.lr_schedule else None

    model.train()
    rng = random.Random(args.seed)
    step = 0
    running = 0.0
    t0 = time.time()
    optim.zero_grad()
    stop = False
    for epoch in range(args.epochs):
        if stop:
            break
        order = list(range(len(samples)))
        rng.shuffle(order)
        for idx in order:
            if max_steps and step >= max_steps:
                stop = True
                break
            sample = samples[idx]
            instr = instrs[idx]
            traj_ids = instr2trajs.get(instr, [])
            exp_inputs = [ti for ti in (traj_cache.get(t) for t in traj_ids) if ti is not None]

            q = build_query_inputs(processor, sample, with_target=True)
            labels = q.pop("labels")
            try:
                _, loss = model(q, exp_inputs, labels=labels)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"[OOM] skip step {step} (idx={idx})")
                optim.zero_grad()
                step += 1
                continue

            (loss / args.grad_accum).backward()
            running += loss.item()
            if (step + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(encoder.trainable_parameters(), 1.0)
                optim.step()
                if sched is not None:
                    sched.step()
                optim.zero_grad()

            if step % args.log_every == 0:
                avg = running / max(1, (step % args.log_every) + 1) if step % args.log_every else loss.item()
                lr_now = optim.param_groups[0]["lr"]
                rec = {"epoch": epoch, "step": step, "loss": round(loss.item(), 4),
                       "lr": lr_now, "elapsed_s": round(time.time() - t0, 1)}
                print(f"epoch {epoch} step {step}/{len(samples)*args.epochs} "
                      f"loss {loss.item():.4f} lr {lr_now:.2e} ({rec['elapsed_s']}s)")
                loss_log.write(json.dumps(rec) + "\n"); loss_log.flush()
                running = 0.0
            if args.save_every and step > 0 and step % args.save_every == 0:
                _save_ckpt(encoder, out, tag=f"step{step}")
            step += 1

    loss_log.close()
    _save_ckpt(encoder, out, tag="final")
    print(f"Done. Saved to {out}")


def _save_ckpt(encoder, out: Path, tag: str):
    d = out / tag
    d.mkdir(parents=True, exist_ok=True)
    encoder.backbone.save_pretrained(str(d / "lora"))
    torch.save(encoder.qformer.state_dict(), d / "qformer.pt")
    print(f"  [ckpt] saved {d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", type=Path, default=du.BASE_TRAIN_JSONL)
    ap.add_argument("--trajectory-db", type=str,
                    default=str(du.ROOT / "data" / "trajectory_db" / "ac_traj"))
    ap.add_argument("--output-dir", type=str, default=str(du.EXPERIMENTS_DIR / "comem" / "checkpoint"))
    ap.add_argument("--num-mem-tokens", type=int, default=8)
    ap.add_argument("--max-traj-steps", type=int, default=6)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=32, help="effective batch = grad_accum (per-device=1)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-pixels", type=int, default=200704, help="per-image vision budget")
    # grad checkpointing OFF by default: incompatible with the disable_adapter() recompute
    ap.add_argument("--grad-checkpointing", action="store_true", default=False)
    ap.add_argument("--lr-schedule", action="store_true", default=True)
    ap.add_argument("--cache-cap", type=int, default=400, help="max trajectories' inputs cached on CPU")
    ap.add_argument("--require-memory", action="store_true", default=True,
                    help="train only on samples with >=1 retrieved trajectory (CoMEM-style)")
    ap.add_argument("--no-require-memory", dest="require_memory", action="store_false")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--max-steps", type=int, default=0, help="cap total optimizer-forward steps (0=all)")
    ap.add_argument("--log-every", type=int, default=10)
    args = ap.parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
