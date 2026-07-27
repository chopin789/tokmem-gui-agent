# Experiment Plan: Repair Policy Learning for GUI Agents

**Problem**: forward recovery from repairable mistake states in GUI environments
**Method Thesis**: a frozen GUI agent becomes more robust when paired with a learned repairability detector and a dedicated forward repair policy trained on automatically mined mistake states
**Date**: 2026-04-03

## Claim Map

| Claim | Why It Matters | Minimum Convincing Evidence | Linked Blocks |
|---|---|---|---|
| C1: A dedicated forward repair policy improves success from recoverable mistake states | Core novelty | Large gains in conditional recovery success over frozen continuation, backtracking, and reflection baselines | B1, B2 |
| C2: The gain is not just extra data or stronger teacher compute | Reviewer attack surface | Equal-data and equal-teacher baselines still trail repair-specific training | B3 |
| C3: Triage matters | Without this, the result may just be detector noise | Repairability-aware triggering beats binary mistake detection and always-on repair | B4 |

## Paper Storyline
- **Main paper must prove**:
  - learned forward repair works on recoverable GUI mistakes
  - it beats backtracking/retry baselines under identical action-space constraints
  - it helps real end-to-end execution under natural mistake distributions
- **Appendix can support**:
  - extra transfer experiments
  - more perturbation categories
  - model-size sweeps
- **Experiments intentionally cut**:
  - full RL fine-tuning of the policy
  - giant benchmark shopping list with weak baselines

## Benchmarks
- **OSWorld** for open desktop tasks across OS/app types
- **AndroidWorld** for mobile GUI control with programmatic task generation
- **Windows Agent Arena** for scalable Windows evaluation

Build two evaluation regimes:

1. **Natural execution**
   run the full agent end to end on benchmark tasks
2. **RepairBench**
   an automatically generated suite of recoverable mistake states derived from the same benchmarks

`RepairBench` is necessary. Without a controlled recoverable-state testbed, the paper will not cleanly answer whether repair works.

## Baselines
- **Base-only continuation**: frozen proposer with no repair
- **Avoidance-only shield**: SafePred/step-verifier style guardrail before each action, no recovery module
- **Reflection/retry**: Reflexion-style textual critique and replan from current state
- **Backtracking**: BacktrackAgent / BEAP-style checkpoint or nearest-undo recovery
- **Current-state replanning**: same frozen agent re-prompted from the current state with larger inference budget, but no learned repair model
- **Equal-data SFT baseline**: same oracle recovery data mixed into generic base-agent fine-tuning, no separate repair policy
- **Oracle-trigger + repair**: upper bound isolating policy quality from detector errors

## Experiment Blocks

### Block 1: Conditional recovery on RepairBench
- **Claim tested**: C1
- **Why this block exists**: directly measures the paper’s main object
- **Dataset / split / task**: repairable states mined from OSWorld, AndroidWorld, Windows Agent Arena; stratify by error depth and error type
- **Compared systems**: all baselines plus full method
- **Metrics**:
  - conditional recovery success
  - success within step budget
  - progress retained
  - extra steps to completion
- **Setup details**:
  - same remaining budget for all methods
  - no hidden rollback for forward methods
  - backtracking may use benchmark-supported checkpointing if available
- **Success criterion**: `+8 to +12` absolute points over strongest non-oracle baseline
- **Failure interpretation**: if gains vanish here, the thesis is weak
- **Table / figure target**: main Table 1, Figure 3 by difficulty stratum
- **Priority**: MUST-RUN

### Block 2: End-to-end success under natural execution
- **Claim tested**: C1
- **Why this block exists**: reviewers will ask whether repair matters outside injected mistakes
- **Dataset / split / task**: standard benchmark test splits with no manual intervention
- **Compared systems**: base-only, avoidance-only, reflection, backtracking, replanning, full method
- **Metrics**:
  - task success
  - average steps
  - detector trigger rate
  - failure-type breakdown
- **Setup details**:
  - frozen proposer shared across methods
  - same max step budget and compute budget
- **Success criterion**: `+3 to +6` absolute task success over base and `+2 to +4` over strongest baseline
- **Failure interpretation**: if natural gains are negligible, the method may be too stress-test-specific
- **Table / figure target**: main Table 2
- **Priority**: MUST-RUN

### Block 3: Equal-data and equal-teacher controls
- **Claim tested**: C2
- **Why this block exists**: rules out “you just added more strong-model trajectories”
- **Dataset / split / task**: same training budget as full method
- **Compared systems**:
  - generic SFT on mixed nominal + repair data
  - repair-only policy
  - larger-budget replanning with the same teacher at inference
- **Metrics**:
  - RepairBench recovery success
  - natural execution success
- **Success criterion**: repair-specific specialization still wins
- **Failure interpretation**: if equal-data generic SFT matches the method, the contribution narrows to data generation
- **Table / figure target**: main Table 3
- **Priority**: MUST-RUN

### Block 4: Triage ablation
- **Claim tested**: C3
- **Why this block exists**: shows the detector is doing repairability triage rather than noise amplification
- **Compared systems**:
  - three-way triage
  - binary mistake detector
  - always-on repair
  - oracle trigger
- **Metrics**:
  - trigger precision / recall on repairable states
  - takeover latency
  - downstream recovery success
- **Success criterion**: three-way triage closes most of the gap to oracle trigger
- **Failure interpretation**: if binary or always-on matches, the triage story is weak
- **Table / figure target**: Figure 4, Appendix Table A1
- **Priority**: MUST-RUN

### Block 5: Generalization and realism checks
- **Claim tested**: robustness of the approach
- **Why this block exists**: addresses synthetic-mistake concerns
- **Compared systems**:
  - train on synthetic, test on natural mistakes
  - train on natural, test on synthetic
  - leave-one-app-family-out
- **Metrics**:
  - recovery success gap across distributions
  - calibration drift of the detector
- **Success criterion**: moderate but non-trivial transfer with graceful degradation
- **Failure interpretation**: large collapse implies the method memorizes perturbation templates
- **Table / figure target**: Appendix, but mention in main text
- **Priority**: MUST-RUN if novelty is challenged; otherwise strong appendix

## Ablations
- perturbation source: synthetic only vs weak-agent only vs mixed
- oracle quality: stronger teacher vs weaker teacher
- training objective: SFT only vs SFT + DPO
- repair horizon `K`
- separate repair model vs shared-backbone mode token
- with vs without irrecoverable-state abstention

## Analysis Experiments
- performance by mistake type: wrong click, wrong text field, navigation detour, premature submit, settings misconfiguration
- performance by error depth: 1-step, 2-step, 3+ step mistakes
- progress preservation vs backtracking
- detector calibration curves and abstention quality
- qualitative recovery traces with “why forward repair succeeded” examples

## Illustrative Expected Results

These numbers are placeholders for planning, not claims.

| Method | RepairBench recovery success | Natural task success | Progress retained | Extra steps after mistake |
|---|---:|---:|---:|---:|
| Base-only continuation | 18 | 24 | 0.82 | 7.4 |
| Avoidance-only shield | 19 | 26 | 0.83 | 7.2 |
| Reflection/retry | 25 | 27 | 0.78 | 9.1 |
| Current-state replanning | 29 | 28 | 0.80 | 8.8 |
| Backtracking | 33 | 29 | 0.54 | 12.6 |
| Equal-data generic SFT | 31 | 29 | 0.79 | 8.5 |
| Repair policy + triage | 43 | 33 | 0.86 | 8.0 |
| Oracle trigger + repair | 49 | 35 | 0.87 | 7.9 |

If you cannot beat the strongest baseline by at least ~8 absolute points on `RepairBench`, I would not send this to NeurIPS.

## Reviewer Attack Surface and Mitigations
- **“This is just synthetic perturbation training.”**
  - train on mixed synthetic + natural mistakes and report cross-distribution transfer
- **“This is just more teacher data.”**
  - include equal-data generic SFT and equal-teacher compute baselines
- **“Backtracking is simpler and stronger.”**
  - report progress retained and checkpoint dependence; include hybrid backtracking+repair appendix baseline
- **“The detector is the real contribution, not the repair policy.”**
  - oracle-trigger upper bound and repair-policy ablation
- **“Recovery states are cherry-picked.”**
  - publish the automatic mining protocol and fixed benchmark splits

## Run Order and Milestones

| Milestone | Goal | Runs | Decision Gate | Cost | Risk |
|---|---|---|---|---|---|
| M0 | build RepairBench pilot | 50-100 mined states per benchmark | state labels are stable and diverse | low | synthetic states too trivial |
| M1 | reproduce base and backtracking baselines | base-only, replanning, backtracking | strongest baseline is reliable | medium | infra mismatch |
| M2 | train SFT repair policy | repair-only policy on pilot split | `+5` points over base on pilot RepairBench | medium | teacher data too noisy |
| M3 | add triage detector | binary and three-way triggers | three-way trigger improves downstream success | low | trigger instability |
| M4 | run equal-data controls | generic SFT, oracle trigger | specialization still matters | medium | extra-data confound |
| M5 | full benchmark sweep | all must-run blocks | clear win on C1 and at least partial win on C2/C3 | high | compute overrun |

## Compute and Data Budget
- **Data preparation**: benchmark state cloning, branch execution, teacher search, automatic labeling
- **Biggest bottleneck**: oracle search cost for high-quality repair demonstrations
- **Practical advice**: start with one backbone and one teacher; do not multiply model families early

## Final Recommendation
This idea is NeurIPS-viable if and only if the paper is framed around a **controlled recoverable-state benchmark plus a clean forward-repair specialization story**. If it turns into “we added another module and got a few points on OSWorld,” it will read as systems engineering, not a strong NeurIPS paper.
