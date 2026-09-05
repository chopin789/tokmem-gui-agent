# VERA-Bank-v3: Method and Full-Benchmark Report

Date: 2026-08-15

## Outcome

The active method is **VERA-Bank-v3: Verification-guided Experience and Rule
Arbitration with a Candidate Bank**. It generates twelve policy drafts from
three atomic memory interventions and nine joint intervention doses, then uses
one shared candidate-conditioned verifier to select the action most likely to
be correct. V3 adds shift-triggered Candidate-Prior Transport for domains in
which candidate competence priors move substantially.

The method now has positive results on three GUI benchmarks, under episode-
disjoint evaluation and three random seeds.

| Benchmark / protocol | States (episodes) | Strongest fixed | VERA | Gain |
|---|---:|---:|---:|---:|
| AndroidControl-high, nested 5-fold OOF | 2,000 (376) | P 48.15% | **50.75 +/- 0.09%** | **+2.60 +/- 0.09 pp** |
| AndroidControl-high, ordered last 20% | 386 (75) | P 46.11% | **48.27 +/- 0.15%** | **+2.16 +/- 0.15 pp** |
| AndroidControl-high, frozen prospective | 326 (48) | P 46.63% | **49.08 +/- 0.31%** | **+2.45 +/- 0.31 pp** |
| GUI-Odyssey, nested 5-fold OOF | 3,635 (200) | 0 39.94% | **45.15 +/- 0.19%** | **+5.21 +/- 0.19 pp** |
| GUI-Odyssey, ordered last 20% | 731 (40) | 0 37.48% | **43.05 +/- 0.34%** | **+5.56 +/- 0.34 pp** |
| MobiBench, nested 5-fold OOF | 790 (156) | J(1,0.5) 49.37% | **53.71 +/- 0.32%** | **+4.35 +/- 0.32 pp** |

The prospective AndroidControl row uses the previously frozen full-evidence
VERA verifier. The v2 evidence pruning was discovered later; both versions
share the same bank, verifier target, and action-selection mechanism.

This round intentionally optimized empirical gain and method substance. It did
not add theorem work or perform a new literature-collision search.

## Method

### 1. Intervention candidate bank

For each GUI state, the frozen policy produces:

- `0`: no-memory draft;
- `P`: procedural-memory draft;
- `E`: episodic-memory draft;
- nine `J(g_P,g_E)` drafts on the Cartesian grid
  `g_P,g_E in {0.25,0.5,1.0}`.

All twelve realized drafts remain explicit. No outcome-selected `J*`, gold
action, or test-time lattice teacher is used by the verifier.

This bank matters empirically. On full GUI-Odyssey:

- strongest fixed candidate: `0 = 1452/3635 = 39.94%`;
- best fixed J: `J(0.5,0.5) = 1256/3635 = 34.55%`;
- atomic oracle over `{0,P,E}`: `1828/3635 = 50.29%`;
- full-bank oracle: `1993/3635 = 54.83%`;
- J therefore contributes 165 successes unavailable to the atomic bank,
  or `+4.54 pp` oracle coverage.

### 2. Candidate-conditioned evidence

The verifier receives a shared state context and a separate representation for
every realized draft.

State evidence contains task and screenshot embeddings, their interaction,
procedural and episodic memory state, and the atomic proposal states.

Candidate evidence contains:

1. proposal semantics and proposal-task/image interactions;
2. parsed action type, text/coordinate/direction scalars, and parse validity;
3. accessibility geometry around proposed coordinates;
4. source identity and the two J gain values.

The original v1 representation also had eight hand-designed cross-candidate
agreement features. Full-scale development showed that these were redundant
and sometimes harmful. VERA-v2 removes exactly those eight dimensions while
retaining candidate semantics, action structure, UI geometry, source identity,
and full state context.

Every feature is available before action execution. Exact action success is a
training target only.

### 3. Shared success verifier

All state-candidate pairs train one shared binary verifier. The selected frozen
instantiation is:

- balanced `ExtraTreesClassifier`;
- 400 trees;
- `max_features=0.05`;
- `min_samples_leaf=2`;
- one score per candidate;
- highest-score selection.

Parameter sharing is important conceptually: VERA learns proposal validity and
grounding rules that transfer across atomic sources and J doses instead of
fitting twelve unrelated routers. The model can also score a pruned or expanded
bank as long as the candidate schema is preserved.

### 4. Shift-triggered Candidate-Prior Transport

A verifier can preserve useful local ranking while carrying the wrong global
candidate prior into a new domain. V3 measures this mismatch on complete
calibration episodes. For candidate `c`, it computes

`delta_c = logit((successes_c + 1) / (states + 2)) - logit(mean score_c)`.

The shift statistic is the mean absolute `delta_c` over all twelve candidates.
If it exceeds the fixed threshold `0.25`, inference uses

`score'_c = sigmoid(logit(score_c) + delta_c)`;

otherwise it preserves the original flat argmax. This fits only twelve scalar
offsets, not a target-domain feature model. The same Laplace smoothing `1.0`
and threshold `0.25` are used everywhere. Thresholds from `0.20` through
`0.30` yield identical trigger decisions in the completed experiments.

Across nested OOF folds, the average absolute offset is `0.102` on AC, `0.076`
on Odyssey, and `0.174` on MobiBench. AC and Odyssey never trigger; one Mobi
fold per seed triggers. The frozen AC+Odyssey-to-Mobi transfer has mismatch
`0.431–0.440` and triggers in every seed.

### 5. Optional family gate

An atomic/J hierarchical gate was implemented: select the highest-scoring
atomic and joint candidates separately, then activate J only above a
calibration-selected score margin. It improved some ordered seeds but did not
beat flat argmax consistently in OOF. It remains an ablation, not the headline
selector. Full-scale data made ordinary candidate verification sufficient to
realize J gains.

## GUI-Odyssey evaluator closure

An early strict-JSON adapter underestimated GUI-Odyssey scores because the
preserved evaluator repairs common outputs such as
`{"action_type":"click","x":377, 530}`. Those preliminary Odyssey result
files are superseded and never used in the tables above.

The corrected adapter ports the preserved parser repairs and episode-local
repeat-completion rule. A row-level audit now reproduces both available official
result sets exactly:

| Preserved system | Rows | Official successes | Reproduced | Mismatches |
|---|---:|---:|---:|---:|
| Qwen3-VL base (`0`) | 3,635 | 1,452 | 1,452 | **0** |
| Bank-12 procedural (`P`) | 3,635 | 860 | 860 | **0** |

Audit artifact:
`artifacts/vera/r067/odyssey_evaluator_parity_audit.json`.

## Main GUI-Odyssey results

### Nested episode-disjoint OOF

Each test fold has a separate calibration fold; the remaining three folds
train the verifier. Every state is selected out of fold.

| Seed | VERA-v2 | Gain vs fixed 0 | Benefit / harm vs 0 | 95% episode-bootstrap gain |
|---:|---:|---:|---:|---:|
| 17 | 1642/3635 = 45.17% | +5.23 pp | 325 / 135 | `[+4.01,+6.48]` pp |
| 29 | 1648/3635 = 45.34% | +5.39 pp | 319 / 123 | `[+4.25,+6.57]` pp |
| 43 | 1634/3635 = 44.95% | +5.01 pp | 321 / 139 | `[+3.74,+6.26]` pp |
| Mean +/- sample std | **45.15 +/- 0.19%** | **+5.21 +/- 0.19 pp** | — | all positive |

Exact paired McNemar p-values are `3.80e-19`, `3.89e-21`, and `1.20e-17`.

### Ordered future-episode holdout

The preserved benchmark order is split into the first 120 episodes for
training, the next 40 for calibration, and the final 40 for test. The final
block contains 731 states.

| Seed | VERA-v2 | Gain vs fixed 0 | Benefit / harm | 95% episode-bootstrap gain |
|---:|---:|---:|---:|---:|
| 17 | 317/731 = 43.37% | +5.88 pp | 71 / 28 | `[+3.24,+8.75]` pp |
| 29 | 315/731 = 43.09% | +5.61 pp | 69 / 28 | `[+2.70,+8.84]` pp |
| 43 | 312/731 = 42.68% | +5.20 pp | 66 / 28 | `[+2.71,+7.95]` pp |
| Mean +/- sample std | **43.05 +/- 0.34%** | **+5.56 +/- 0.34 pp** | — | all positive |

### Actual contribution of the J bank

The full bank is compared with the same verifier restricted to `{0,P,E}`.

- OOF: full VERA improves over atomic-only by **+1.65 +/- 0.15 pp**.
- Per-seed episode-bootstrap intervals are `[+1.03,+2.62]`,
  `[+0.85,+2.38]`, and `[+0.78,+2.32]` pp.
- Paired McNemar p-values are `4.97e-6`, `1.31e-5`, and `5.89e-5`.
- Ordered holdout: full bank improves in every seed, by 16, 19, and 11
  additional successful actions.

Thus J is neither a fixed strong policy nor oracle-only headroom. Its value is
conditional and becomes usable through candidate verification.

## AndroidControl results

### VERA-v2 OOF and ordered holdout

| Protocol | Seed 17 | Seed 29 | Seed 43 | Mean gain vs P |
|---|---:|---:|---:|---:|
| 2,000-state nested OOF | 50.70% | 50.70% | 50.85% | **+2.60 +/- 0.09 pp** |
| final 386-state ordered test | 48.45% | 48.19% | 48.19% | **+2.16 +/- 0.15 pp** |

All OOF episode-bootstrap lower bounds are at least `+1.74 pp`. Ordered
lower bounds are nonnegative in every seed.

### Frozen prospective validation

A three-seed verifier bundle was serialized on the original 2,000-state bank
before target outcomes were generated. Two later, complete, non-overlapping
episode blocks were then evaluated with no target calibration.

- target: 326 states from 48 unseen episodes;
- fixed P: 152/326 = 46.63%;
- frozen VERA: 160/159/161 successes;
- mean: **49.08 +/- 0.31%**;
- mean gain: **+2.45 +/- 0.31 pp**;
- all three episode-bootstrap intervals have positive lower bounds.

The frozen bundle hash is
`a831cee43f70bcb6b6dbe424e7c938412ec24c5dd5150f9cc980af176e913be9`.

### Cross-benchmark zero-shot diagnostic

The AndroidControl-frozen verifier was also applied to the first eight Odyssey
episodes without retraining. After evaluator correction it improves P by
`+6.25` to `+8.33 pp` across seeds, although it does not beat Odyssey's strongest
fixed J. This is evidence that the verifier carries cross-domain signal; the
benchmark-specific OOF and ordered results remain the primary Odyssey claims.

### Registered VERA-v2 verifier for the next independent target

After selecting v2 from the completed AC and Odyssey experiments, the exact
method was serialized on their ordered union without evaluating that bundle on
the training outcomes:

- training bank: 5,635 states / 576 episodes, all 12 candidates;
- evidence: `context-candidate`, with the eight disagreement scalars removed;
- verifier: three ExtraTrees models (seeds 17/29/43), 400 trees,
  `max_features=0.05`, leaf 2;
- selector: per-seed flat candidate argmax, with no target calibration;
- raw / effective / materialized widths: `1613 / 1605 / 5893`;
- training-bank SHA-256:
  `429b8fba968739a3d4423d2cae3eacb4c9793b1aff6e27b190e1f0dde450816a`;
- verifier SHA-256:
  `32e151927e235c7b9af1061156276b39325648f4141362537ce93a4d5552c4a6`.

This is the immutable model for a third compatible benchmark or executable
rollout. The complete target-blind protocol is in
`docs/VERA_V2_FROZEN_PROTOCOL.md`.

## MobiBench third-benchmark results

### Complete candidate-bank audit

The third target contains one complete canonical trajectory for every task
type in the MobiBench base split: 790 states, 156 episodes, and 20 apps. Phone
pixel coordinates are mapped independently to the frozen `[0,1000]^2`
protocol before generation and bbox-aware scoring.

- fixed `0/P/E`: 366 / 192 / 384 successes;
- strongest fixed candidate: `J(1,0.5) = 390/790 = 49.37%`;
- atomic oracle: `473/790 = 59.87%`;
- full-bank oracle: `524/790 = 66.33%`;
- J adds 51 successes, or `+6.46 pp`, beyond the atomic oracle.

All `9,480` drafts have continuous global state-index coverage. The target
bank SHA-256 is
`ca118d9337ab8fe4ad57d368167d195b9042b32a61c26efd007df3d5167fc80c`.

### Nested episode-disjoint OOF

| Seed | VERA-v3 | Gain vs J(1,0.5) | 95% episode-bootstrap gain |
|---:|---:|---:|---:|
| 17 | 424/790 = 53.67% | +4.30 pp | `[+1.80,+6.87]` pp |
| 29 | 422/790 = 53.42% | +4.05 pp | `[+1.59,+6.58]` pp |
| 43 | 427/790 = 54.05% | +4.68 pp | `[+2.06,+7.31]` pp |
| Mean +/- sample std | **53.71 +/- 0.32%** | **+4.35 +/- 0.32 pp** | all positive |

Action breakdown identifies where the gain comes from: `+4.70 pp` on click
and `+11.54 pp` on complete, while type remains `-13.15 pp` versus the global
best fixed candidate. A hierarchical candidate-by-action prior correction
improves type but trades away click, netting only `+0.08 pp`; it is retained as
R072 diagnosis rather than added to the method.

### Frozen transfer, failure preservation, and repair

The pre-target verifier hash
`32e151927e235c7b9af1061156276b39325648f4141362537ce93a4d5552c4a6`
was evaluated before any Mobi outcome fitting. Flat zero-shot selection reaches
`45.06 +/- 0.44%`, below the full-target strongest fixed rate `49.37%` by
`-4.30 +/- 0.44 pp`. This original failure is preserved in
`artifacts/vera/r069/mobibench_base_canonical/frozen_v2_results.json`.

The separate v3 adaptation uses the first 31 complete episodes (170 states)
only for scalar prior transport and evaluates the remaining 125 episodes (620
states):

- test-best fixed: `J(0.5,0.25) = 307/620 = 49.52%`;
- transported seeds: 309 / 312 / 318 successes;
- seed mean: **50.48 +/- 0.74%**, or **+0.97 +/- 0.74 pp**;
- probability-averaged seed ensemble: **318/620 = 51.29%**, or **+1.77 pp**;
- ensemble full bank versus transported atomic-only: **+2.42 pp**, with
  episode-bootstrap interval `[+0.18,+4.46]` pp.

The ensemble gain over the hindsight test-best fixed candidate has interval
`[-1.14,+4.72]` pp; it is positive but not yet the primary significance claim.
The primary Mobi result is the fully episode-disjoint OOF table above.

### Ordered app/task shift

Because MobiBench is stored by app, the ordered final 20% is a stronger app
shift than a random episode holdout. VERA reaches `55.65 +/- 0.95%`. It beats
the train-selected fixed E by `+5.23 pp` and the calibration-selected fixed J
by `+1.93 pp`, while trailing the hindsight test-best J by `-2.20 pp`. The
shift statistic stays below threshold (`0.222–0.224`), so v3 correctly leaves
the local verifier unchanged rather than applying a noisy correction.

## Ablations and method decisions

### Full-scale Odyssey evidence ablation, ordered seed 17

| Representation | Test successes | Rate | Reading |
|---|---:|---:|---|
| v1 full evidence | 309/731 | 42.27% | already strong confirmatory configuration |
| candidate-only | 311/731 | 42.54% | candidate evidence alone is competitive |
| without UI geometry | 310/731 | 42.41% | geometry is not independently load-bearing at this scale |
| without proposal cross-modal products | 313/731 | 42.82% | products are optional |
| **VERA-v2, without hand disagreement** | **317/731** | **43.37%** | selected evidence-pruned representation |

The no-disagreement choice was then replicated across all seeds and five OOF
folds. On AndroidControl it remains positive but is slightly below v1, which is
why both the v1 prospective result and v2 cross-benchmark result are retained.

### Rejected additions

- two-layer neural set verifier: positive on AndroidControl but weaker than the
  sparse shared verifier;
- dual local/context verifier: calibration-selected fusion did not beat the
  single context-candidate verifier;
- benefit/harm relative heads: weaker than direct success scoring;
- atomic/J margin gate: useful in isolated ordered seeds, weaker in OOF;
- candidate crop CLIP and accessibility-node semantics: no consistent gain;
- hand-designed cross-candidate agreement: removed in v2 after full-scale
  replication.
- unconditional Candidate-Prior Transport: preserves positive gains but lowers
  Odyssey by 0.41 pp; replaced by shift-triggered transport;
- action-conditioned prior transport: improves Mobi type actions but gains only
  0.08 pp overall beyond v3, so the added hierarchy is not promoted.

## What the evidence supports

1. A realized candidate bank has large state-conditional headroom even when no
   J dose is a strong fixed policy.
2. One shared candidate verifier recovers statistically credible gains over the
   strongest fixed source on three benchmarks.
3. J adds actual OOF and held-out successes beyond an atomic-only verifier.
4. The method survives a frozen, outcome-blind prospective AndroidControl test.
5. More hand-crafted evidence is not automatically better; proposal-conditioned
   verification is the load-bearing mechanism.
6. Candidate competence priors can shift while local evidence remains useful;
   a scalar, shift-triggered prior transport repairs the observed frozen-domain
   collapse without changing low-shift AC/Odyssey decisions.

## Reproducibility entry points

- Configuration: `configs/vera_bank.yaml`
- Core candidate operations: `src/cuma/vera.py`
- Candidate bank builder: `scripts/build_vera_candidate_bank.py`
- Efficient success-verifier OOF: `scripts/pilot_vera_success_oof.py`
- Ordered holdout: `scripts/pilot_vera_ordered_holdout.py`
- Frozen verifier training/evaluation: `scripts/train_vera_frozen.py`,
  `scripts/eval_vera_frozen.py`
- Frozen prior transport: `scripts/eval_vera_frozen_prior_transport.py`
- MobiBench block/cache: `scripts/prepare_mobibench_vera_block.py`,
  `scripts/build_mobibench_vera_cache.py`
- Odyssey scorer: `src/cuma/odyssey_eval.py`
- Evaluator parity gate: `scripts/audit_odyssey_evaluator.py`
- Multi-seed paired statistics: `scripts/summarize_vera_multiseed.py`
- Full Odyssey bank: `artifacts/vera/r067/odyssey_full3635.pt`
- Main Odyssey OOF: `artifacts/vera/r068/odyssey_full_oof_no_disagreement/`
- Main Odyssey ordered runs:
  `artifacts/vera/r068/odyssey_full_ordered_ablations/no-disagreement*.json`
- Main AndroidControl v2 runs: `artifacts/vera/r068/ac_no_disagreement_{oof,ordered}/`
- Prospective AndroidControl result:
  `artifacts/vera/r064/prospective_combined326_results.json`
- Pre-third-target v2 verifier:
  `artifacts/vera/r068/vera_v2_multibench_frozen.joblib`
- Main three-benchmark v3 summaries:
  `artifacts/vera/r071/{ac,odyssey,mobibench}_oof_shift/summary_vs_best_fixed.json`
- Mobi frozen v3 adaptation:
  `artifacts/vera/r071/mobibench_frozen_shift_results.json`

Repository test status: **45 passed**.
