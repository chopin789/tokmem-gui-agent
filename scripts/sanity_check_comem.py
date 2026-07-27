"""Sanity checks for the Qwen3-VL CoMEM integration (NO training).

Validates:
  1. Encoder loads (shared backbone + LoRA + Q-Former); prints param counts.
  2. encode_trajectory: a multi-step trajectory -> (1, 8, 2560).
  3. forward(query, experiences, labels): finite loss; logits = (1, n+L, vocab).
  4. generate_action: produces a (hopefully legal) action string.
  5. _cap_or_pad + zero-memory fallback shape invariants.

Run:  CUDA_VISIBLE_DEVICES=0 python scripts/sanity_check_comem.py
"""
from __future__ import annotations

import torch
from transformers import AutoProcessor

import data_utils as du
from comem_encoder import CoMEMEncoder
from comem_train import CoMEMModel, build_trajectory_inputs, build_query_inputs, configure_image_budget


def _ok(msg):
    print(f"  [PASS] {msg}")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}")
    processor = AutoProcessor.from_pretrained(str(du.BACKBONE_PATH))
    configure_image_budget(processor, max_pixels=200704)  # cap tall mobile screenshots

    print("\n[1] Loading CoMEMEncoder (Qwen3-VL-4B + LoRA + Q-Former) ...")
    encoder = CoMEMEncoder(str(du.BACKBONE_PATH), num_mem_tokens=8).to(device)
    model = CoMEMModel(encoder, max_mem_tokens=24).to(device)
    hidden = encoder.hidden_size
    n_train = encoder.num_trainable()
    n_qf = encoder.qformer.num_parameters()
    print(f"  hidden_size={hidden}  trainable={n_train/1e6:.1f}M  qformer={n_qf/1e6:.1f}M  "
          f"lora={(n_train-n_qf)/1e6:.2f}M")
    assert hidden == 2560
    _ok("encoder loaded, hidden=2560")

    # pick real screenshots that exist
    samples = du.load_ac_samples(du.BASE_TRAIN_JSONL, image_root="train", limit=80, require_images=False)
    samples = [s for s in samples if s.has_target and s.image_path.exists()]
    assert len(samples) >= 3, "need a few samples with images"
    img_dir = du.TRAIN_IMAGE_DIR

    print("\n[2] encode_trajectory -> (1, 8, 2560) ...")
    fake_traj = {
        "task_description": "demo",
        "num_steps": 2,
        "steps": [
            {"image": s.image, "action": s.target, "order": i}
            for i, s in enumerate(samples[1:3])
        ],
    }
    traj_inputs = build_trajectory_inputs(processor, fake_traj, img_dir, max_steps=3)
    assert traj_inputs is not None
    mem1 = encoder.encode_trajectory(traj_inputs)
    print(f"  trajectory tokens: {tuple(mem1.shape)}  dtype={mem1.dtype}")
    assert mem1.shape == (1, 8, 2560)
    assert torch.isfinite(mem1).all()
    _ok("encode_trajectory shape & finite")

    print("\n[3] build_memory (cap/pad to 24) + forward(loss) ...")
    exp_inputs = [traj_inputs, traj_inputs, traj_inputs]  # 3 x 8 = 24
    mem = model.build_memory(exp_inputs)
    print(f"  memory prefix: {tuple(mem.shape)} (expect (1,24,2560))")
    assert mem.shape == (1, 24, 2560)

    q = build_query_inputs(processor, samples[0], with_target=True)
    labels = q.pop("labels")
    L = q["input_ids"].shape[1]
    logits, loss = model(q, exp_inputs, labels=labels)
    print(f"  query L={L}  logits={tuple(logits.shape)} (expect (1,{24+L},vocab))  loss={loss.item():.4f}")
    assert logits.shape[1] == 24 + L
    assert torch.isfinite(loss)
    _ok("forward logits shape & finite loss")

    print("\n[3b] backward (grad reaches Q-Former + LoRA) ...")
    loss.backward()
    qf_grad = any(p.grad is not None and torch.isfinite(p.grad).all() for p in encoder.qformer.parameters())
    lora_grad = any(p.grad is not None for n, p in encoder.backbone.named_parameters() if "lora" in n.lower())
    print(f"  qformer grad ok={qf_grad}  lora grad present={lora_grad}")
    assert qf_grad and lora_grad
    encoder.zero_grad()
    _ok("gradients flow to Q-Former and LoRA")

    print("\n[4] generate_action (no-cache greedy) ...")
    q_gen = build_query_inputs(processor, samples[0], with_target=False)
    text = model.generate_action(processor, q_gen, exp_inputs, max_new_tokens=160)
    print(f"  generated: {text!r}")
    action, method = du.extract_action_json(text)
    print(f"  parsed action={action} (method={method})")
    _ok("generate produced output")

    print("\n[5] zero-memory fallback + cap/pad invariants ...")
    mem_zero = model.build_memory([])
    assert mem_zero.shape == (1, 24, 2560)
    mem_pad = model._cap_or_pad(mem1)        # 8 -> 24
    assert mem_pad.shape == (1, 24, 2560)
    mem_trunc = model._cap_or_pad(torch.cat([mem1] * 5, dim=1))  # 40 -> 24
    assert mem_trunc.shape == (1, 24, 2560)
    _ok("cap/pad and zero-memory fallback")

    print("\nALL SANITY CHECKS PASSED ✅")


if __name__ == "__main__":
    main()
