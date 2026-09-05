# ICLR Method Idea Exploration Report

Date: 2026-08-16.

## Current outcome: VERA-Bank-v4 adds online counterfactual bank expansion

The empirical-gain-first exploration after the SCOPE-BR stop produced
**VERA-Bank-v4: Verification-guided Experience and Rule Arbitration with
Counterfactual Bank Expansion**. It retains v3's shared realized-action
verifier and shift-triggered Candidate-Prior Transport, then predicts whether
the J family contains success unavailable to `{0,P,E}` before generating J.
The CEV gate uses only atomic verifier scores, atomic proposal agreement,
action syntax, and UI geometry. A calibration-set quantile turns the fixed
75% expansion budget into a state-local online decision.

On 2,000 AndroidControl-high states, three episode-disjoint OOF seeds average
`50.83 +/- 0.10%` versus fixed `P=48.15%`, a gain of `+2.68 +/- 0.10 pp`.
A verifier frozen before a later 326-state/48-episode target improves by
`+2.45 +/- 0.31 pp` with all three episode-bootstrap intervals above zero.

On the full 3,635-state/200-episode GUI-Odyssey task split, nested OOF reaches
`45.13 +/- 0.14%` versus the strongest fixed source at `39.94%`, a gain of
`+5.18 +/- 0.14 pp`. The final-40-episode full-bank test yields `+5.56 +/- 0.34
pp`. The complete J bank adds `+1.65 +/- 0.15 pp` over the same verifier
restricted to `{0,P,E}`, with all three OOF bootstrap intervals above zero.

On 790 MobiBench states from 156 episodes, V4 nested OOF reaches `53.92 +/-
0.13%` versus the strongest fixed candidate at `49.37%`, a gain of `+4.56 +/-
0.13 pp`; all seed-wise episode-bootstrap lower bounds are positive. The full
bank oracle is `66.33%` versus the atomic oracle at `59.87%`. Across AC,
Odyssey, and Mobi, online CEV reduces generated drafts by about 19% while
changing full-v3 accuracy by only `+0.083/-0.028/+0.211 pp`.

The pre-target AC+Odyssey verifier exposed a genuine zero-shot Mobi prior
failure (`-4.30 +/- 0.44 pp`). V3 detects it (`0.431–0.440` mismatch versus a
`0.25` trigger) and, using only 12 scalar offsets from the first 20% complete
episodes, makes all seeds positive. The ensemble reaches `51.29%` versus the
test-best fixed `49.52%`; full bank beats transported atomic-only by `+2.42 pp`
with a positive episode-bootstrap lower bound.

The exact v4 source bundle is frozen for the next independent target. The
verifier SHA-256 is
`32e151927e235c7b9af1061156276b39325648f4141362537ce93a4d5552c4a6`;
the AC+Odyssey CEV-gate SHA-256 is
`addaba0ac9fe0a5fbfefc75533063651a93486bebe7ff4b7988f0f5fe4d4e6c5`.
On frozen Mobi transfer, its strict online ensemble exactly preserves full v3
at `318/620=51.29%` while expanding only about 72% of states.

The active method and cost/accuracy results are in
`docs/VERA_V4_METHOD_REPORT_2026-08-16.md`; the full v3 benchmark provenance is
in `docs/VERA_METHOD_REPORT_2026-08-15.md`. V2 and v3 are preserved
predecessors; VERA-Bank-v4 is active. GUI-Odyssey scoring is closed by exact row-level
reproduction of all 3,635 preserved 0/P labels; preliminary strict-parser
results are superseded. The report below records the previous stability-first
round and remains as provenance.

## Previous round: SCOPE-BR stop record

## Outcome first

This exploration produced and checked a strongest candidate, **SCOPE-BR**, then stopped it at its predeclared pilot boundary. No surviving candidate currently clears the ICLR-method bar. This is a method-selection result, not a claim that heterogeneous memory or composition is impossible.

## Evidence anchor

The original continuous MOSAIC direction was terminated because its historical one-shot J surface failed exact-grid reproduction. Two current controls were internally consistent, while historical predictions still rescored correctly. This left a live possibility that memory effects should be modeled across executor nuisance rather than as point labels.

## Landscape

The search covered three neighboring fields:

1. causal/utility-aware agent memory selection;
2. distributionally robust and distribution-valued offline policy learning;
3. deterministic LLM inference and executor reproducibility.

The detailed matrix is in `docs/STABILITY_METHOD_LANDSCAPE_2026-08-15.md`. Generic risk-sensitive routing, confidence-bound selection, distribution-valued outcomes, adaptive best-arm identification, and deterministic inference are all occupied. The only plausible open intersection was replicated memory intervention learning with task-equivalent GUI action structure.

## Ten generated candidates

| Candidate | Core | External ICLR score | Disposition |
|---|---|---:|---|
| SCOPE | paired conservative replicated intervention utility | 8 | selected |
| BASIN | task-action bifurcation as structured stability | 7 | integrated into SCOPE |
| PAIR-DIFF | invariant representations of treatment-minus-null effects | 7 | high-risk backup; lacks current positive signal |
| RACE | replication only while arm identity is unresolved | 6 | subroutine, not headline |
| MOTIF | repeat-stable discrete composition motifs | 6 | only two stable dose-specific states |
| INTERSECT | positive-arm intersection across nuisance groups | 6 | too close to group DRO |
| SWITCH | nuisance-mode-conditioned routing | 5 | runtime mode not shown predictable |
| CERT | conservative E/J certificate over safe arms | 5 | preempted by risk-sensitive memory control |
| ORBIT | replicated pairwise dominance tournament | 5 | likely better-label engineering |
| CONSENSUS | distill replica-consensus interventions | 4 | weakened MOSAIC |

Full external ideation: `ideas/EXTERNAL_BRAINSTORM_2026-08-15.md`.

## Selected method and novelty result

SCOPE-BR coupled three pieces through one proposed basin-aware stable utility:

1. paired conservative treatment-minus-baseline advantage;
2. task-equivalent action-basin bifurcation;
3. adaptive replication of unresolved arm identity.

The dedicated novelty check scored it **6.4/10, PROCEED WITH CAUTION**. Conservative outcomes and adaptive replication were already known; the paper lived or died on action basins adding decision-relevant information beyond scalar success variance. See `docs/SCOPE_BR_NOVELTY_CHECK_2026-08-15.md`.

## Pilot outcome

The registered 36-state, 12-arm, two-block experiment failed both load-bearing conditions:

- only **4** states showed conservative E/J gain over P, below the target of 8 and at the predeclared `<5` stop boundary;
- basin features worsened held-out Brier relative to scalar mean/variance, both over all arms and over J arms.

Only two states showed dose-specific repeat-stable J benefit. Current blocks agreed on success 97.22%, indicating that the historical conflict is not reproduced as rich within-current stochasticity.

Detailed evidence: `docs/SCOPE_BR_PILOT_STOP_REPORT.md`.

## Final ranking after evidence

1. **SCOPE-BR — stopped.** Best conceptual candidate, but its stable signal and unique differentiator failed.
2. **PAIR-DIFF — unsupported.** It needs effect variation that is currently neither rich nor reliably labeled.
3. **MOTIF — unsupported.** Two dose-specific states are insufficient for motif discovery.

The remaining candidates collapse toward established robust bandit, abstention, group-DRO, or best-arm methods.

## Retained truths

- Composition can help in some conditions and remains observed in two current dose-specific states.
- The old/current executor discrepancy is real and not explained by evaluator drift or changed pinned weights.
- E's original atomic unique utility remains measured; its new cross-environment stability was not tested on a representative random population.
- A deliberately controllable multi-environment executor could revive a new stability method, but that evidence does not yet exist.

## Stop decision

The user requested continued autonomous exploration until a serious mismatch appeared. It has appeared at the strongest candidate's predeclared empirical gate. Continuing by relaxing the gate, redefining basin structure, or moving to a generic robust router would be exactly the kind of self-protective target drift this project forbids.
