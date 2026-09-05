# VERA-v5 Frozen Protocol: Support-Closed Counterfactual Verification

## Frozen claim

VERA-v5 improves frozen GUI policies by closing a memory-counterfactual action
bank under a small parameter-free mobile-action grammar, scoring generated and zero-decoding
actions with one candidate-conditioned verifier, and allocating optional joint-
memory drafts with Counterfactual Expansion Value.

The central problem is candidate support rather than memory retrieval alone: a
selector cannot recover a correct action when every generated memory
intervention omits it.  VERA-v5 repairs this failure before selection.

## Candidate construction

For state `x`, the generated bank is

```text
C_gen(x) = {A0, AP, AE} union {J_1, ..., J_9},
```

where `0`, `P`, and `E` are null, procedural-memory, and episodic-memory
interventions, and the nine `J` candidates are a fixed 3-by-3 joint-memory gain
lattice.

The registered mobile grammar is

```text
G = {HOME, RECENT, BACK, COMPLETE, INCOMPLETE, WAIT,
     SCROLL_UP, SCROLL_DOWN, SCROLL_LEFT, SCROLL_RIGHT}.
```

These candidates are canonical parameter-free actions and require no model call.  After
deterministic deduplication, the full bank is

```text
C_closed(x) = C_gen(x) union G.
```

The grammar is fixed globally for the three registered mobile benchmarks; it is
not selected per state or benchmark from outcome labels.

## Shared verification

One candidate-conditioned success verifier scores every exposed action using:

- frozen state context;
- proposal embedding and instruction/image interactions;
- parsed action syntax;
- UI geometry;
- candidate/source identity.

The frozen primary feature set removes hand-built cross-candidate disagreement.
The verifier is an offline balanced ExtraTrees model with 400 estimators,
`max_features=0.05`, and minimum leaf size 2.  The VLM proposal backbone,
memory encoders, retrieval, and action evaluator remain frozen.

Training and evaluation use five episode-disjoint outer folds.  One additional
source fold is reserved for calibration wherever prior transport or expansion
thresholding is used.  Test-episode outcomes never enter fitting, threshold
selection, candidate construction, or deduplication.

## Adaptive joint expansion

The cheap bank contains the three atomic model drafts plus all ten grammar
actions.  Only the nine joint-memory candidates are expensive.  CEV predicts
whether the joint oracle contains a success unavailable to the cheap closed
bank using atomic verifier scores, proposal agreement, action syntax, and UI
features.  It never observes joint candidate features at the decision point.

The frozen operating point is the calibration-fold 75% quantile.  Target
decisions are independent rather than batch top-k.  A shift-triggered scalar
candidate-prior transport activates only when the calibration mean absolute
logit offset exceeds 0.25; it is a robustness safeguard rather than a headline
contribution.

## Registered endpoints

- **Accuracy endpoint:** expose all 12 generated drafts plus grammar closure.
- **Efficiency endpoint:** expose three atomic drafts plus grammar closure, then
  use 75% CEV to decide whether to add all nine joint drafts.
- **Cheap endpoint:** three atomic drafts plus grammar closure, with no joint
  expansion.

The efficiency endpoint averages 9.71--9.82 model drafts per state, versus 12
for full expansion.  Grammar candidates count as verifier candidates but not as
model drafts.

## Completed evidence

### Candidate support

| Benchmark | Generated oracle | Closed oracle | Unique grammar rescues |
|---|---:|---:|---:|
| GUI-Odyssey, 3,635 states | 54.83% | 75.08% | 736 |
| AndroidControl High, 7,708 states | 55.10% | 70.77% | 1,208 |
| MobiBench extra, 2,387 states | 54.00% | 67.36% | 319 |

### Realized shared-verifier gain

| Benchmark | Matched generated verifier | Unified closed verifier | Gain |
|---|---:|---:|---:|
| GUI-Odyssey | 45.15% | 49.24% | +4.09 pp |
| AndroidControl High | 50.46% | 52.65% | +2.18 pp |
| MobiBench extra | 43.67% | 51.04% | +7.37 pp |

These are three-seed means.  All nine seed-wise episode-clustered confidence
intervals are strictly positive.  The gain localizes to grammar-applicable
states and actual generated-bank support holes.

### Accuracy-compute result

| Benchmark | Cheap closed bank | 75% CEV | Full compute | Model-draft reduction |
|---|---:|---:|---:|---:|
| GUI-Odyssey | 48.20% | 49.31% | 49.24% | 18.20% |
| AndroidControl High | 52.40% | 52.56% | 52.56% | 18.46% |
| MobiBench extra | 49.13% | 50.66% | 50.82% | 19.07% |

CEV is pointwise above the cheap endpoint in all nine seed runs and is
statistically tied with full compute at the frozen operating point.

## Required baselines and ablations

- strongest fixed candidate;
- generated 12-bank shared verifier;
- atomic-only `{0,P,E}` verifier;
- cheap grammar-closed bank;
- full grammar-closed bank;
- random, uncertainty, difficulty, and uniform-J expansion at matched cost;
- CEV at 0/25/50/75/100% expansion;
- grammar-family and support-hole mechanism audits.

The paper must not claim universal pointwise superiority of CEV over difficulty
or uniform-J.  Its supported role is adaptive compute control that raises the
cheap intercept toward full-bank accuracy and improves random allocation in
aggregate.

## Excluded variants and stop boundaries

- A separate typed primitive override is excluded after a negative first
  MobiBench replication.
- Primitive-specific selectors and per-action thresholds are excluded.
- Action-conditioned prior transport is excluded after trading type gains for
  click losses.
- Hybrid CEV/difficulty allocation is excluded after zero macro improvement.
- The first typed web factor-closure binary verifier is excluded after net
  negative selection; its factor-support hypothesis is evaluated separately by
  the preregistered Factorized Action Verification extension.

These exclusions are implementation decisions supported by direct evidence;
they do not retract the validated grammar-closure result.

## Claim boundary

The frozen v5 claim is an offline method for frozen GUI policies on cached
benchmarks.  It does not claim simulator task success, end-to-end policy
finetuning, universal source-only transfer, a new memory encoder, or a theorem.
Corrected official GUI-Odyssey and untouched shifted Mind2Web splits are fresh
replications, not prerequisites for retaining the completed three-benchmark
method result.
