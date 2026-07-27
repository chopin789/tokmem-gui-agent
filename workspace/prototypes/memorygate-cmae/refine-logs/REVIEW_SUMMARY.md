# Review Summary

Two-round review of MemoryGate-RL via GPT-5.4 (Codex MCP, xhigh) on 2026-04-28. Full transcript in `idea-stage/REVIEW_REPORT.md`.

## Round 1 Verdict

| Axis | Score |
|---|---|
| Novelty | 5/10 |
| Significance | 7/10 |
| Feasibility | 4/10 |
| Top-venue acceptance | 3/10 (~15-20%) |

**Strongest objection**: "Composition paper — CoMEM-style continuous memory + MemAct/AgeMem-style memory actions + GUI benchmarks. Where is the non-obvious algorithmic contribution?"

**Failure mode**: gains attributable to memory representation or extra compute, not RL-learned decisions; policy collapse to "write nearly every step."

## Round 2 Updates Adopted

1. **Renamed contribution**: CMR → **CMAE (Counterfactual Memory Advantage Estimation)**.
2. **Reframed thesis**: from "first RL memory gating for GUI" → "branch-coupled counterfactual estimator for per-write memory advantage in interleaved action spaces." Reviewer's exact wording adopted.
3. **Killer experiment**: 4-way (CoMEM-supervised / RL-no-CMAE / RL+CMAE / full-replay) + slot-drop causal test + sham-CMAE ablation.
4. **Three boosters for clear-accept**:
   - Theorem-lite variance bound for the estimator (informal proposition + empirical companion).
   - OOD generalization (AndroTMem-Bench → MemGUI-Bench transfer).
   - Compute-matched control plot.
5. **Killed**: third benchmark beyond two anchors; 32B scaling; broad model-size curves.
6. **Strategy**: skip Anchor-RL detour (lower ceiling, not worth the time on main-conference path); go directly to MemoryGate pilot.

## Round 2 Schedule Reality Check

Reviewer flagged: NeurIPS 2026 main deadlines 5/4 + 5/6 → infeasible from 4/28. User clarified target = **EMNLP 2026 main** via ARR May cycle, deadline 5/25 AoE → 27 days. Plan rebuilt around this.

## Reviewer Quotes Worth Preserving

> "The bar is not 'first RL memory policy for GUI agents.' The bar is 'RL memory control yields a causal, budget-matched gain that supervised/heuristic memory cannot reproduce.'"

> "Borderline accept: 'works on two benchmarks.' Clear accept: 'crisp method claim, causal evidence, compute-matched win, and OOD generalization.'"

> "If you only add one [algorithmic contribution], I would choose [the counterfactual advantage estimator]. It attacks the exact reviewer objection: 'what is the non-obvious method here?'"

> "Two ops (WRITE/EVICT) suffice ... five ops [AgeMem-style] dilute the contribution."

## What Was Rejected

- Five-op action space (AgeMem-style): too close to existing text-only work.
- DCPO-V (multimodal extension of MemAct's DCPO): real engineering, ate too much time, not load-bearing for the credit-assignment claim.
- Anchor-RL as separate first paper: ceiling too low for main conference.
- Staleness-aware memory validity as co-equal contribution: dilutes the headline.
- Scaling curves and third benchmark: low yield per page-budget.
