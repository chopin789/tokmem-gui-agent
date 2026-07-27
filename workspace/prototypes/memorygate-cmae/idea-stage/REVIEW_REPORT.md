# External Review Report — MemoryGate-RL

**Date**: 2026-04-28
**Reviewer**: GPT-5.4 via Codex MCP, xhigh reasoning, two rounds.
**Target venue (user-specified)**: NeurIPS main conference.
**Thread ID**: 019dd39e-fcee-7cb3-a3f1-7237182aa074

## Round 1 — Initial Scores

| Axis | Score |
|---|---|
| Novelty | 5/10 |
| Significance | 7/10 |
| Feasibility | 4/10 |
| Top-venue acceptance probability | 3/10 (~15-20%) |

**Strongest objection**: "Composition paper: CoMEM-style continuous memory + MemAct/AgeMem-style memory actions + GUI benchmarks. Where is the non-obvious algorithmic contribution? A 'first multimodal GUI version' claim is not enough."

**Most likely failure mode**: gains come from a better memory representation or extra compute, not from RL-learned decisions. Policy collapse to "write almost every step, rarely evict."

## Round 2 — Reframed Plan

### Named contribution (CHOSEN)
**CMAE — Counterfactual Memory Advantage Estimation.** State-saved branching + common-random-number coupling + per-write low-variance advantage estimator.

The claim: *interleaved GUI actions and memory writes create a credit-assignment problem that generic policy gradients blur. CMAE isolates per-write memory advantage with provably lower variance than naive independent counterfactual rollouts.*

This wording reframes the paper from "first RL memory gating for GUI agents" → "branch-coupled counterfactual estimator for per-write memory advantage in interleaved action spaces." It directly attacks the *composition paper* objection and gives room for a "theorem-lite" variance-bound result.

Staleness-aware multimodal memory validity remains a **secondary ablation/component**, not a co-equal contribution.

### What separates borderline-accept from clear-accept (NeurIPS main)

The killer 4-way experiment is necessary but not sufficient. The three boosters that move from borderline to clear-accept:

1. **Theorem-lite result on the estimator.** Proposition: under state-saved branching + CRN coupling, CMAE targets the marginal contribution of a write and has variance ≤ that of naive independent counterfactual rollouts. Stops reviewers from calling it a heuristic.
2. **OOD generalization test** — train on AndroTMem-Bench, test on MemGUI-Bench (or held-out-app evaluation). Strictly more valuable than adding a third weak benchmark.
3. **Compute-matched efficiency story** — matched-rollout comparison so reviewers can't say "the gain is just from more rollouts."

**NOT required**: third benchmark beyond two anchors; Qwen2.5-VL-32B scaling; broad model-scale curves. *Memory-budget scaling* is more important than model-scaling.

### Killer experiment (the one that confirms or kills the idea)

On the memory-critical long-horizon subset of AndroTMem-Bench, train four models with **identical backbone, identical memory size, identical token budget, matched rollout budget**:
- CoMEM-style supervised memory
- RL memory without CMAE
- RL memory with CMAE
- Full-replay upper bound

Then **slot-drop reruns**: from saved successful trajectories, mask the slots the policy actually wrote, and re-run.

- ✅ **CONFIRM** if RL+CMAE beats supervised by clearly nontrivial margin under equal budget AND slot-drop erases the gain.
- ❌ **KILL** if gain is tiny / unstable / disappears under compute matching, or slot-drop near zero.

**Sham-CMAE ablation** (window-dressing test): true CMAE vs. CMAE with a randomly-masked unrelated slot, vs. extra-rollout baseline (same compute, no auxiliary reward). True CMAE must beat both.

## Pilot Specification (≤200 GPU-hours)

| Item | Spec |
|---|---|
| Benchmark | AndroTMem-Bench dev slice |
| Tasks | 96 total; top ~25% memory-demanding by step length / cross-screen dependency; stratified across 10–12 apps |
| Split | 72 train / 24 eval |
| Models | (1) CoMEM-style supervised memory; (2) RL memory, no CMAE; (3) RL memory + CMAE |
| Backbone | Qwen2.5-VL-7B, frozen; train Q-Former + memory slots + small heads / LoRA |
| Steps | ~300k env steps per run; max 40 steps/episode; early-stop if eval plateaus by 200k |
| Seeds | 1 per model in pilot |
| Primary metric | success@1 on 24-task eval slice |
| Secondary | success under fixed context-token budget |
| Causal check | slot-drop on 20–30 successful eval trajectories from CMAE run |

### Commit threshold (pilot → full paper)

| Light | Criterion | Action |
|---|---|---|
| 🟢 Green | RL+CMAE ≥ CoMEM + 5 abs pts AND RL+CMAE ≥ RL-no-CMAE + 3 pts AND slot-drop ≥ 6 pts | Proceed to full paper |
| 🟡 Yellow | Gap 2–5 pts or slot-drop weak | Narrow scope or pivot to Anchor-RL standalone |
| 🔴 Red | Gap < 2 pts, unstable, or slot-drop near zero | Kill the project (or salvage as benchmark/analysis paper) |

## Claims-to-Results Matrix

| Gap (RL+CMAE vs CoMEM) | Slot-drop | Sham vs CMAE | Allowed claim | Salvage if main fails |
|---|---|---|---|---|
| Large | Large | CMAE > sham > none | RL memory control causally improves multimodal GUI; CMAE is a real method | — (full paper) |
| Large | Large | CMAE ≈ sham | RL memory works; CMAE not validated | Keep MemoryGate-RL; cut CMAE as headline |
| Large | Large | CMAE < sham | RL works despite bad auxiliary | Cut CMAE entirely |
| Large | Small | — | (Almost none about memory) | Pivot to regularization / training paper |
| Small | Large | — | Learned policy uses memory causally; modest gains | Diagnostics workshop / Findings |
| Small | Small | — | (Very weak) | Negative result / benchmark protocol |
| Zero | Large | — | RL learns memory behavior, doesn't beat supervised | "Causal evaluation of memory for GUI agents" |
| Zero | Small | — | None | Kill |

**Orthogonal CMAE rule**: CMAE > sham > none → method claim allowed. CMAE ≈ sham → can't claim. CMAE < sham → must remove.

## ⚠️ Timeline Reality Check (CRITICAL)

The reviewer flagged: **NeurIPS 2026 main-track deadlines are abstract May 4, 2026 AoE; full paper May 6, 2026 AoE.** Today is **2026-04-28**. That is **6–8 days**.

This is **not realistic** for a paper that requires:
- Implementing the RL training loop on Qwen2.5-VL-7B + Q-Former from scratch
- Setting up AndroTMem-Bench evaluation
- Running the 4-way killer experiment + ablations
- Theorem-lite proof
- 9-page NeurIPS-format draft

Three viable interpretations of the user's "NeurIPS main" goal:
1. **NeurIPS 2027 main** (next cycle): ~13-month runway. Realistic for the full plan.
2. **NeurIPS 2026 datasets-and-benchmarks track** (separate deadline, typically June): possible if scope shrinks.
3. **NeurIPS 2026 workshop**: lower bar, possible with the pilot results alone.

The pilot-then-paper sequencing recommended by the reviewer (skip the Anchor-RL detour, go directly to MemoryGate pilot Week 1) only fits options 1 and 3. Option 1 (NeurIPS 2027) is what most matches "main conference."

## Strategy Lock (assuming NeurIPS 2027 main is the realistic target)

### Sequencing (no Anchor-RL detour for NeurIPS-main objective)

| Phase | Duration | Activity |
|---|---|---|
| Week 1–2 | 2 weeks | Infrastructure: Qwen2.5-VL-7B + Q-Former pipeline, AndroTMem-Bench eval harness, GRPO trainer w/ multimodal context |
| Week 3–4 | 2 weeks | **MemoryGate micro-pilot** (≤200 GPU-hr, three models, slot-drop) |
| Week 5 | 1 week | Pilot decision: Green → continue. Yellow → narrow scope or pivot. Red → kill. |
| Months 2–4 | ~12 weeks | Full 4-way × 2-benchmark × ablation matrix; OOD generalization (AndroTMem→MemGUI); compute-matched comparisons; CMAE theorem-lite |
| Months 5–8 | ~16 weeks | Polish, scaling-budget experiments, draft writing, internal review, revise |
| Months 9–13 | ~20 weeks | Buffer for additional experiments, rebuttal preparation, NeurIPS 2027 submission |

### Anchor-RL status

**De-prioritized for NeurIPS-main objective.** Reviewer was explicit: "Anchor-RL is too narrow for NeurIPS main; ceiling too low." Keep as fallback / appendix / salvage branch only.

## Final Reviewer Quote (for posterity)

> "The bar is not 'first RL memory policy for GUI agents.' The bar is 'RL memory control yields a causal, budget-matched gain that supervised/heuristic memory cannot reproduce.' If you cannot show that cleanly, top reviewers will reject it fast."
>
> "Borderline accept: 'works on two benchmarks.' Clear accept: 'crisp method claim, causal evidence, compute-matched win, and OOD generalization.'"

## Sources

- [NeurIPS 2026 Call for Papers](https://neurips.cc/Conferences/2026/CallForPapers)
- [NeurIPS 2026 Main Track Handbook](https://neurips.cc/Conferences/2026/MainTrackHandbook)
- [NeurIPS 2025 review-process stats](https://blog.neurips.cc/2025/09/30/reflections-on-the-2025-review-process-from-the-program-committee-chairs/)
- [MemAct](https://arxiv.org/abs/2510.12635) | [AgeMem](https://arxiv.org/abs/2601.01885) | [MemPO](https://arxiv.org/abs/2603.00680) | [CoMEM / Auto-scaling](https://arxiv.org/abs/2510.09038) | [MemGUI-Bench](https://arxiv.org/abs/2602.06075) | [AndroTMem](https://arxiv.org/abs/2603.18429)
