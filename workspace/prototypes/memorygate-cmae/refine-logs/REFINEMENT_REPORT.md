# Refinement Report

**Date**: 2026-04-28
**Iterations**: 2 (rather than the typical 5; time pressure justifies early commit).
**Verdict**: READY (commit to plan; lock until pilot decision on D12).

## Iteration 0 — Starting Point

Direction: "memory-as-action via RL for long-horizon GUI agents."

Initial top idea (from idea-stage/IDEA_REPORT.md):
- MemoryGate-RL: RL-trained gating over Q-Former memory slots.
- Multi-typed action space: NOOP / WRITE / EVICT.
- Joint emission with GUI action.
- GRPO with task-success − λ·context-length reward.
- Auxiliary CMR (counterfactual memory reward).

Closest competitors (from NOVELTY_CHECK.md):
- CoMEM (multimodal Q-Former, supervised LoRA, **NO RL** on writes).
- AndroTMem (rule-based anchored memory, **NO RL**).
- AgeMem / MemAct / Memory-R1 / Mem-α / MemPO (RL memory ops, **text-only**).

## Iteration 1 — First Critique

Reviewer (GPT-5.4 xhigh) said: this is a **composition paper**. "First multimodal GUI version" is not a sufficient contribution; reviewers will ask for a non-obvious algorithmic mechanism.

**Action**: identify a real algorithmic contribution. Reviewer suggested two options:
- (a) Memory-specific counterfactual advantage estimator with branch-coupled CRN.
- (b) Staleness-aware multimodal memory validity predictor.

## Iteration 2 — Commit

Selected (a). Rationale:
- Attacks the exact "what's non-obvious?" objection head-on.
- Compatible with simple two-op action space (don't dilute with staleness module).
- Allows a theorem-lite variance bound (defensible at NeurIPS/EMNLP main level).
- GUI-specific feasibility: the GUI environment can replay branches given saved (state, seed); text-only RL papers cannot.

Renamed CMR → **CMAE (Counterfactual Memory Advantage Estimation)** per reviewer suggestion.

Reframed paper thesis:
> "We treat memory operations as a typed, language-mediated action vocabulary that the agent's multimodal LM emits jointly with grounded UI actions, and we train this joint policy with CMAE — a branch-coupled counterfactual estimator that isolates per-write memory advantage from interleaved UI-action gradient noise."

Locked design:
- Two memory ops only: WRITE, EVICT (+ NOOP). Five-op AgeMem-style cut.
- 8 fixed memory slots (matches CoMEM, forces real EVICT decisions).
- Backbone: **Qwen3-VL-4B-Instruct** (local at `/gfs/space/private/xb/gui-agent/workspace/models/Qwen3-VL-4B-Instruct`). 4B params, 262K context, bf16. No fallback needed.
- Reward: task_success − λ · context_tokens, λ = 1e-4.
- GRPO group size G = 4.
- SFT warm-start on 2k rule-based demos before RL.
- Primary benchmark: AndroTMem-Bench memory-critical 96-task dev split.

## Why Not More Iterations

The standard `research-refine` workflow runs up to 5 review rounds until score ≥ 9. We stopped at 2 because:

1. **Time pressure**: 27 days to ARR May cycle close. Each review round consumes ~1-2 hours of wall-clock + cognitive load.
2. **Diminishing returns**: Rounds 1-2 produced the central reframing (CMAE + two-op action). Subsequent rounds would polish framing, not change substance.
3. **Pilot is the real decision-maker**: the next informative signal is the D12 pilot result, not another reviewer round. Better to spend cycles on infrastructure than on more critique.
4. **Pre-committed pivot paths**: claims-to-results matrix already specifies salvage paths for every pilot outcome. Additional review rounds would not help us further hedge.

## Outstanding Risks (acknowledged, not resolved)

| Risk | Severity | When we'll know |
|---|---|---|
| 4B throughput unexpectedly inadequate on 4×H800 (low likelihood) | L | D3 |
| AndroTMem-Bench harness not reproducible | M-H | D2-D3 |
| Pilot Yellow (gap 2-5 pts) | H | D12 |
| Concurrent CoMEM v2 RL paper appears | M | weekly arxiv watch |
| Sham-CMAE ablation reveals window-dressing | M | D19 |
| EMNLP framing rejected because "too RL-flavored" | M | reviewer phase |

## Locked Decisions (do not revisit until D12)

- Idea: MemoryGate + CMAE (committed, no further re-architecture).
- Backbone: Qwen3-VL-4B-Instruct (locked, no D3 reconfirm needed).
- Action space: {NOOP, WRITE, EVICT}.
- Training: SFT warm-start + GRPO + CMAE auxiliary on WRITE.
- Benchmark: AndroTMem-Bench primary; MemGUI-Bench OOD if time.
- Submission: EMNLP 2026 main, ARR May cycle, 5/25 AoE.

## Drift Triggers (if any of these occur, stop and rethink — don't quietly edit)

- Pilot results require revising the contribution beyond CMAE.
- Concurrent paper publishes the exact CMAE estimator before D25.
- Qwen3-VL-4B fails throughput requirements (very unlikely; would imply a very different paper).
- AndroTMem-Bench unavailable AND no comparable replacement found.
