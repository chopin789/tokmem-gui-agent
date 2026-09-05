# B7 independent-generality feasibility audit

Date: 2026-08-16

This audit is based only on local assets and runtime availability. It is
recorded before looking at R088 target labels.

## Executable task-success route

Status: unavailable in the current container.

- `adb` is absent;
- the Android emulator binary is absent;
- `/dev/kvm` is absent;
- AndroidWorld source code is present, but no executable/resettable Android
  environment is available.

Offline sequence/trajectory exact match must not be renamed executable task
success.

## True second-backbone route

Local candidate: `OS-Genesis-7B-AC`, a Qwen2-VL-7B action checkpoint.

Status: feasible only with material new implementation/training.

- policy hidden width is 3,584 versus 2,560 for the current Qwen3-VL policy;
- the trained Q-Former, procedural token embeddings, and joint source-type
  embeddings therefore cannot be loaded unchanged;
- the current DeepStack-aware memory executor calls Qwen3-VL-specific visual
  preparation and cannot be presented as Qwen2-VL compatible without a new
  adapter and parity tests;
- a defensible run requires retraining the episodic Q-Former and procedural
  tokens for the Qwen2-VL backbone before evaluation.

## Compatible second-checkpoint route

Local candidate:
`/gemini/space/private/xb/gui-agent/experiments/distill/full_7token/checkpoint`.

Status: directly loadable and dimension-compatible.

- it is a distinct full-weight Qwen3-VL-4B checkpoint with a complete
  processor/tokenizer and 8.88 GB safetensors weight file;
- its 2,560 hidden width matches the current memory components;
- configuration and processor load successfully in the current environment;
- it tests robustness to a separately trained policy checkpoint, not
  architecture/backbone generality.

## Frozen decision rule after R088 review

If R088 passes the general-closure gate, prefer the compatible full-weight
checkpoint as the bounded B7 experiment and describe the conclusion strictly
as **checkpoint robustness**. Do not relabel it a second backbone.

If a true cross-architecture claim remains load-bearing after review, B7 is not
complete until the Qwen2-VL memory adapter and memory components are trained
and evaluated. The absence of an emulator cannot be used to substitute an
offline metric for executable success.

## Post-R088 reviewer decision

R088 passed the prospective general-closure gate: +4.65 pp on 935 unseen
official episodes and +3.73 pp after removing every state where HOME or RECENT
is successful.  The full official OOF corroboration is +6.23 pp overall and
+4.92 pp outside HOME/RECENT.

The independent-generality block is therefore **not load-bearing for the core
paper claim**: the matched closure effect is already positive on GUI-Odyssey,
AndroidControl, and MobiBench, with the largest benchmark evaluated
prospectively.  A run of the compatible full-weight Qwen3-VL checkpoint would
only establish checkpoint robustness and would require reconstructing matched
0/P/E/J proposals; it is not a second-backbone result.  The ICLR review chooses
to complete the official OOF compute block and preserve this route as a named
follow-up, rather than add an under-specified row to the main table.
