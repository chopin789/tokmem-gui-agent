# R085: Grammar-Closed Counterfactual Verification

## Outcome so far

R085 identifies a second, independent bottleneck in VERA: even a good verifier
cannot recover the correct action when every generated candidate omits a legal
primitive.  The proposed v5 candidate bank therefore closes the generated bank
under a fixed mobile action grammar before verification.

The strict episode-disjoint unified-verifier experiment is strongly positive on
the preserved 3,635-state GUI-Odyssey bank.  Directly training one verifier over
all 22 candidates raises mean OOF success from 45.15% to 49.24%, a gain of 4.09
percentage points over the matched 12-candidate verifier.  Relative to the
strongest fixed action, the total gain is 9.30 points.  All seed-wise
episode-clustered confidence intervals are positive.

## Method

For state `x`, let `C_gen(x)` be the original 12 generated counterfactuals:
null, procedural, episodic, and nine joint interventions.  R085 adds an
outcome-independent set `C_grammar` containing legal parameter-free primitives:

- HOME, RECENT, BACK;
- COMPLETE, INCOMPLETE, WAIT;
- SCROLL in the four directions.

The closed bank is `C_closed(x) = C_gen(x) union C_grammar`.  Grammar candidates
require no additional language-model decoding.  They receive the same proposal
embedding, action syntax, UI, source identity, and candidate identity interface
as generated candidates, and are scored by the same candidate-conditioned
success verifier.

This decomposes policy recovery into two distinct requirements:

1. candidate support: the correct action must occur in the bank;
2. candidate verification: the selector must identify it without target labels.

The final method is the unified 22-candidate verifier.  The separate calibrated
primitive gate reported below is retained as a learnability diagnostic rather
than an architectural requirement.

## Candidate-support evidence

| Benchmark | States | Generated-bank oracle | Closed-bank oracle | Unique grammar rescues |
|---|---:|---:|---:|---:|
| GUI-Odyssey | 3,635 | 1,993 (54.83%) | 2,729 (75.08%) | 736 (20.25 pp) |
| AndroidControl High | 7,708 | 4,247 (55.10%) | 5,455 (70.77%) | 1,208 (15.67 pp) |
| MobiBench extra | 2,387 | 1,289 (54.00%) | 1,608 (67.36%) | 319 (13.36 pp) |

The banks expose different missing support.  Odyssey is dominated by HOME,
COMPLETE, and upward gesture labels; AndroidControl is dominated by WAIT, BACK,
and downward scroll actions; MobiBench contributes 375 COMPLETE targets plus
WAIT and three scrolling directions.  A single fixed grammar nevertheless
expands all three oracles substantially.  MobiBench is particularly useful as
an independent check because its closure headroom does not depend on Odyssey's
historical HOME prompt omission.

## Episode-disjoint learnability pilot on GUI-Odyssey

Every outer fold retrains the original generated-bank verifier.  A multiclass
primitive gate is trained on the remaining source episodes, its admission margin
is selected on a disjoint calibration fold, and it is evaluated on the held-out
episodes.  No target-fold outcome is used for fitting or threshold selection.

| Seed | Baseline OOF | Closed OOF | Delta | Benefit / harm | Episode-clustered 95% CI |
|---:|---:|---:|---:|---:|---:|
| 17 | 45.17% | 49.88% | +4.70 pp | 269 / 98 | [+3.70, +5.75] pp |
| 29 | 45.34% | 50.07% | +4.73 pp | 288 / 116 | [+3.75, +5.82] pp |
| 43 | 44.95% | 49.24% | +4.29 pp | 283 / 127 | [+3.28, +5.31] pp |
| Mean | 45.15% | 49.73% | +4.58 pp | — | all seeds positive |

The gain is realized rather than oracle-only: 156--172 additional exact actions
per seed survive episode-disjoint evaluation.  Exact paired tests are also
positive for every seed.

## Unified shared-verifier result on GUI-Odyssey

The decisive experiment appends the fixed grammar candidates to the original
bank and retrains exactly one candidate-conditioned verifier inside every outer
fold.  There is no primitive-specific output head or post-hoc gate.

| Seed | Generated 12-bank OOF | Unified closed-bank OOF | Delta | Episode-clustered 95% CI |
|---:|---:|---:|---:|---:|
| 17 | 45.17% | 49.38% | +4.21 pp | [+3.29, +5.17] pp |
| 29 | 45.34% | 49.13% | +3.80 pp | [+2.93, +4.69] pp |
| 43 | 44.95% | 49.22% | +4.26 pp | [+3.31, +5.25] pp |
| Mean | 45.15% | 49.24% | +4.09 pp | all seeds positive |

Against fixed `0` at 39.94%, unified closure gains 9.19--9.44 points per seed,
with every confidence-interval lower bound above 7.7 points.  The verifier
selects a grammar candidate on 306--308 states per seed; those selections are
53.6--55.0% correct.  HOME, COMPLETE, and two scrolling directions are selected
without any model-decoding call.

The gain localizes to the intended mechanism.  On the 860 states whose target
is in the fixed grammar, closure improves 18.49--19.30 points.  On the 736 states
where every generated candidate is wrong but a grammar candidate is correct,
the unified verifier recovers 151--157 successes (20.52--21.33%) and cannot
incur a paired loss by construction.  On the remaining 2,775 states, the change
is only -0.22 to -0.86 points.  The net improvement is therefore driven by
recovering genuine support holes rather than broadly perturbing ordinary click
or type decisions.

The dedicated gate is only 0.49 points higher on average than the unified
verifier.  Its paired per-seed intervals mostly cross zero, so this difference
does not justify a second selector.  The single-verifier formulation is retained.

A stronger composition keeps the unified verifier as the default and permits a
calibration-gated typed override.  It reaches 49.99% / 50.15% / 49.85%, a mean
of 50.00% and +0.75 points over unified argmax on Odyssey.  However, its first
MobiBench replication changes 50.69% to 50.27% (-0.42 points).  The typed
override is therefore stopped rather than added to the method; this leaves the
single shared verifier as both the simpler and the cross-benchmark-stable core.

## Cross-benchmark unified-verifier replications

All three registered seeds have completed on AndroidControl and MobiBench,
using the same ten grammar candidates and the same shared-verifier
configuration.

| Benchmark | Generated-bank OOF | Closed-bank OOF | Paired delta | Episode-clustered 95% CI |
|---|---:|---:|---:|---:|
| AndroidControl High, 7,708 states, 3-seed mean | 50.46% | 52.65% | +2.18 pp | every seed lower bound >= +1.75 pp |
| MobiBench extra, 2,387 states, 3-seed mean | 43.67% | 51.04% | +7.37 pp | every seed lower bound >= +5.97 pp |

AndroidControl success is 52.63% / 52.66% / 52.65% for seeds 17/29/43, versus
50.48% / 50.45% / 50.47% for the matched generated verifier.  The gains are
+2.15 / +2.21 / +2.18 points, with all three clustered intervals strictly
positive.  Against fixed P, the three-seed mean gain is +4.57 points.

On AndroidControl seed 17, closure recovers 176 of the 1,208 generated-bank support
holes and changes non-grammar states by only -0.14 points.  On MobiBench it
recovers 202 of 319 support holes (63.32%) in the mechanism-audit seed;
grammar-applicable states improve
45.05 points, while non-grammar states change by -1.18 points.  The verifier
selects zero-decoding candidates 726 and 386 times, respectively.

MobiBench success is 50.69% / 51.15% / 51.28% for seeds 17/29/43, compared
with 43.28% / 43.99% / 43.74% for the matched generated-bank verifier.  The
paired gains are +7.42 / +7.16 / +7.54 points, and all three episode-clustered
intervals have lower bounds above +5.97 points.

The MobiBench result is an especially strong falsification check for the claim
that Odyssey gains merely repair an omitted HOME prompt: MobiBench has no HOME
targets in this block, yet closure produces the largest realized gain.  With
positive paired intervals for all nine benchmark/seed evaluations, R085 is
promoted from an Odyssey extension to the paper's primary v5 method.

## Staged zero-cost closure plus adaptive expansion

The final staged protocol makes the cost accounting explicit.  The cheap bank
uses only the three atomic model drafts `{0,P,E}` and always appends all ten
grammar candidates locally.  CEV decides independently for each state whether
to expose the nine expensive joint-memory drafts.  Full compute therefore uses
12 model drafts, while grammar closure never adds a decode.

| Benchmark | Cheap: 3 drafts + grammar | CEV at 75% | Full 12 drafts | Mean drafts under CEV | Draft reduction | CEV vs cheap | CEV vs full |
|---|---:|---:|---:|---:|---:|---:|---:|
| AndroidControl High | 52.40% | 52.56% | 52.56% | 9.79 | 18.46% | +0.16 pp | -0.01 pp |
| GUI-Odyssey | 48.20% | 49.31% | 49.24% | 9.82 | 18.20% | +1.11 pp | +0.06 pp |
| MobiBench extra | 49.13% | 50.66% | 50.82% | 9.71 | 19.07% | +1.54 pp | -0.15 pp |

All numbers are three-seed means.  CEV is pointwise above the cheap bank in all
nine runs.  Its episode-clustered interval versus cheap is positive for every
Odyssey and Mobi seed; the smaller AC deltas include intervals crossing zero.
At the operating point, CEV is statistically indistinguishable from full
compute on all three benchmarks while removing approximately 18--19% of model
drafts.

Against the strongest fixed action, staged CEV gains 4.48 points on AC, 9.36
on Odyssey, and 13.38 on Mobi, with every seed-wise interval positive.  Against
matched 75% random expansion it adds 0.03, 0.34, and 0.32 points respectively.
It is effectively tied with uniform-J and difficulty allocation at this high
budget.  The correct claim is therefore that CEV preserves the closed-bank
accuracy frontier with fewer drafts and improves random allocation in aggregate,
not that it universally dominates every allocator.

The compute result also clarifies the roles of the two mechanisms.  Grammar
closure raises the three-draft intercept substantially; CEV then recovers most
or all remaining joint-bank accuracy.  This is the registered v5 inference
path.

## Remaining independent validation

- Once the corrected official GUI-Odyssey and Multimodal-Mind2Web banks finish,
  test whether the same closure principle survives fresh candidate generation.

R085 is the frozen primary v5 method.  Three-seed Odyssey, AndroidControl, and
MobiBench closure gains are all positive with paired intervals bounded above
zero, and the cost-aware CEV gate is complete.  Corrected official Odyssey is a
fresh-bank replication rather than a prerequisite for retaining the result.
