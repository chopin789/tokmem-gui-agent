# Undo-Cost Critic v4: Catastrophic-Risk Tie-Breaking for Frozen GUI Agents

**Date**: 2026-03-26
**Status**: READY (3 rounds of GPT-5.4 xhigh review, score 8.4/10)
**Codex Thread**: 019d2943-8398-7cc3-802e-d1dfe65115f2

---

## Problem Anchor (Locked)
- **Bottom-line problem**: GUI agents select actions using correctness-only critics blind to asymmetric downside: two actions with identical P(wrong) can require 1 step or 15+ steps to repair.
- **Must-solve bottleneck**: No existing inference-time method prices recoverability asymmetry.
- **Non-goals**: Better action generation, world models, RL policy updates, general safe RL, memory systems.
- **Constraints**: 8×A100, 6-8 weeks, web benchmarks (Mind2Web, WebVoyager, MMInA), frozen proposer.
- **Success condition**: CFR ↓≥20% relative to calibrated correctness-only baseline, success ≤-2pt.

---

## Method Thesis
Among near-tied candidate actions from a frozen GUI agent, predict which ones risk catastrophic failure (high repair cost or unrecoverable), and avoid them.

## Dominant Contribution
A lightweight binary catastrophic-risk predictor that serves as a tie-breaker within a correctness band, reducing catastrophic failures without simulation.

## Explicitly Rejected Complexity
- World model / simulation at inference / ARTIS-style rollback
- RL / policy updates
- Memory retrieval as main contribution (appendix-only ablation)
- Multi-step Bellman recursion
- General safety / OOD robustness framing
- Expected repair cost as main claim (appendix ablation: ordinal regression)

---

## Decision Rule

```
Step 1 — Correctness band:  S = {a : q(a,s) ≤ min_q + τ}
Step 2 — Catastrophic tie-breaking:  a* = argmin_{a ∈ S} P(catastrophic | a, s)
```

Where:
- q(a,s) = Platt-calibrated P(wrong | a, s) from existing correctness critic
- P(catastrophic | a, s) = binary predictor output from UCC head
- τ = correctness band width (default 0.15)

---

## Catastrophic Risk Predictor

**Architecture**: LoRA (rank 16) head on Qwen-2.5-VL-7B (1.2% parameters)

**Input**: (screenshot, action_text)

**Output**: P(catastrophic | a, s) ∈ [0, 1]

**Label definition**: Action a at state s is catastrophic iff:
1. 1 deterministic continuation rollout from post-action state fails (task success = 0), AND
2. Frozen repair protocol π_repair requires > 0.3 × remaining_budget steps, OR repair fails entirely

**Label 0**: Correct actions AND wrong-but-recoverable actions

**Training**:
- Binary cross-entropy + pairwise ranking regularization over N=4 candidates
- Data: ~600 critical states × 4 candidates = 2,400 labeled (state, action, catastrophic?) tuples
- All N=4 candidates labeled via counterfactual rollback (no selection bias)
- Only include states where candidate set has label variance (≥1 catastrophic + ≥1 non-catastrophic)
- Cost: ~20h on 1×H100

**Calibration**: Platt scaling on held-out action labels for q(a,s) (separate from burden training)

---

## Inference Path

1. Proposer generates N=4 candidate actions
2. Correctness critic scores each → Platt-calibrate → q(a,s)
3. Filter to correctness band S = {a : q ≤ min_q + τ}
4. UCC head scores survivors → P(catastrophic | a, s)
5. Select a* = argmin_{a ∈ S} P(catastrophic | a, s)
6. Overhead: ≤1.15× baseline

---

## Positioning

| Method | What it optimizes | Simulation at inference? | Our relation |
|--------|-------------------|--------------------------|--------------|
| GAIA (Jan 2026) | P(correct) only | No | Baseline |
| ARTIS (Feb 2026) | Expected outcome via simulation | Yes (expensive) | Too expensive |
| VeriSafe (MobiCom 2025) | Formal rule-based safety | No (rules only) | Not scalable |
| **UCC (ours)** | Catastrophic risk within correctness band | No (learned predictor) | ✅ |

---

## Validation (Minimum Sufficient Package)

### Block 1 (Primary): End-to-end CFR reduction
- Mind2Web + WebVoyager + MMInA, frozen asymmetric task slices + full benchmark sanity check
- Methods: correctness-only, calibrated correctness, action-type heuristic, UCC
- Metrics: CFR (↓≥20%), task success (≤-2pt), mean repair burden, latency, band activation rate
- Pre-registered hazard-heavy subset

### Block 2 (Mechanism): Counterfactual matched-q study
- 150-200 saved states, all N=4 candidates labeled with correctness + catastrophic flag
- Matched-q pairs (|Δq| < 0.05): UCC wins ≥60% of catastrophic avoidance flips
- Proves catastrophic risk is a real, learnable decision variable

### Block 3 (Necessity): Heuristic kill test
- Action-type heuristic: submit/delete/purchase/logout → catastrophic
- If heuristic matches UCC → learned predictor unnecessary (honest kill test)

### Appendix ablations
- 3-class ordinal vs binary catastrophic
- Cost vector sensitivity (ordinal variant)
- τ sweep: {0.05, 0.10, 0.15, 0.20, 0.30}
- Candidate pool size N ∈ {2, 4, 8}
- Hazard memory retrieval vs learned predictor (OOD subset)
- Alternate repair protocol robustness

---

## Failure Modes and Gates

| Gate | Week | Test | STOP if |
|------|------|------|---------|
| A: Feasibility | 1 | Browser snapshot/restore works? Label stability? Burden variance ≥25%? Band activation |S|>1 ≥30%? | Snapshot fails OR <15% burden variance OR <20% band activation |
| B: Learnability | 2-3 | Catastrophic AUROC on held-out states | AUROC < 0.65 |
| C: Pilot benefit | 3 | CFR reduction on 100 Mind2Web tasks | <10% relative CFR reduction |
| D: vs Heuristic | 3-4 | UCC vs action-type heuristic | Heuristic matches UCC within noise |

---

## Compute & Timeline

| Phase | GPU-hours | Week |
|-------|-----------|------|
| P0 Feasibility | 40-56 | 1 |
| P1 Training + Pilot | 68-84 | 2-3 |
| P2 Mechanism study | 66-93 | 3-4 |
| P3 Main results | 215-280 | 4-6 |
| P4 Ablations | 97-135 | 5-7 |
| **Total** | **486-648** | |
| **+20% buffer** | **583-778** | |

Fits within 8×A100 × 6-8 weeks.

---

## Target Venue
NeurIPS 2026 or ICLR 2027
