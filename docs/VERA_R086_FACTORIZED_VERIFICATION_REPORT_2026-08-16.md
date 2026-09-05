# R086: Factorized Action Verification

## Outcome

The preregistered Factorized Action Verification realization passes its
Cross-Task development gate.  Across seeds 17/29/43, adding the six fixed
factor candidates to the matched FAV generated bank yields +7/+7/+5 exact step
successes.  Mean success rises from 17.63% to 18.10%, a gain of 0.47 percentage
points.  Every seed is positive, although individual episode-clustered
intervals cross zero.

This reverses the stopped holistic binary realization without changing the
closure bank or adding a factor admission gate.  The difference is structural:
FAV learns semantic and grounding correctness on ordinary generated candidates
and composes their probabilities along the fixed donor graph.

## Frozen method

Two candidate-conditioned component heads are trained on generated candidates
only:

```text
p_sem(x,A_i) = P(operation and value are exactly correct),
p_tgt(x,A_i) = P(target grounding is correct).
```

The raw primary scores are

```text
q_gen(A_i)       = p_sem(x,A_i) * p_tgt(x,A_i),
q_factor(F_s->t) = p_sem(x,A_s) * p_tgt(x,A_t).
```

Invalid and duplicate factor rows receive negative infinity.  `beta=0`; there
is no pair-specific threshold, risk ceiling, factor expert, or learned closure
router.  Selection is one argmax over the 12 generated and six factor scores.

All component models are fitted inside episode-disjoint outer folds.  Synthetic
factor rows never enter training.  Across the 16,068 generated training rows,
semantic correctness has 12,096 positives (75.28%), grounding correctness has
1,318 positives (8.20%), and complete step success has 1,112 positives (6.92%).
FAV therefore replaces a sparse conjunction target on OOD synthetic rows with
two denser in-distribution supervision signals.

## Three-seed Cross-Task result

| Seed | FAV generated-only | FAV + factor closure | Delta | Benefit / harm | Clustered 95% CI |
|---:|---:|---:|---:|---:|---:|
| 17 | 236 (17.63%) | 243 (18.15%) | +7 / +0.52 pp | 21 / 14 | [-0.38, +1.45] pp |
| 29 | 235 (17.55%) | 242 (18.07%) | +7 / +0.52 pp | 21 / 14 | [-0.37, +1.42] pp |
| 43 | 237 (17.70%) | 242 (18.07%) | +5 / +0.37 pp | 20 / 15 | [-0.54, +1.29] pp |
| Mean | 17.63% | 18.10% | +0.47 pp | — | all point estimates positive |

Against fixed `0`, closed FAV gains 4.95 points on average; every seed-wise
clustered interval is positive.  Against the original holistic binary 12-bank
verifier, closed FAV is also positive in every seed (+1/+4/+10 successes,
+0.37 points on average), though those paired intervals cross zero.

## Mechanism audit

| Seed | Factor selections | Successful factor selections | Unique holes recovered | Delta on 65 factor-applicable states | Delta on other 1,274 states |
|---:|---:|---:|---:|---:|---:|
| 17 | 206 | 28 | 19 / 27 | +19 | -12 |
| 29 | 205 | 26 | 17 / 27 | +21 | -14 |
| 43 | 195 | 25 | 18 / 27 | +20 | -15 |

FAV recovers 63--70% of the 27 unique support holes, compared with 30% for the
stopped direct binary verifier.  Its factor-selection precision is only
12.7--13.6%, but selection changes often replace another failing candidate, so
precision alone understates utility.  The decisive matched quantity is the
positive benefit/harm balance in every seed.

The remaining limitation is clear: factor-applicable gains are partly offset by
12--15 losses on states with no successful factor candidate.  The Cross-Task
effect is consistent but too small for a stand-alone final claim without fresh
shifted validation.

## Decision

The registered development gate required a net-positive matched result and
forbade any selector edits after seed 17. It passed, so the raw product rule was
replicated unchanged on seeds 29 and 43. All three are positive. The method was
then frozen for untouched Cross-Website evaluation.

That fresh gate is now complete. The unchanged source-trained rule gives
`-1/+1/-1` matched successes on Cross-Website, a pooled mean of `-0.03 pp` with
interval `[-1.14,+1.14] pp`, and therefore fails the registered non-positive-
mean rule. No global bias, target calibration, pair exception, or admission
gate is added. FAV is bounded as a development-only realization.

The factor-support evidence is stronger rather than removed: closure adds 28
unique Cross-Website oracle successes and each FAV seed recovers 18 of them.
Collateral switches on states without a successful factor cancel those
rescues. The main paper method remains grammar-closed VERA-v5; the complete
fresh-split analysis is recorded in
`docs/VERA_R087_CROSS_WEBSITE_FROZEN_REPORT_2026-08-16.md`.
