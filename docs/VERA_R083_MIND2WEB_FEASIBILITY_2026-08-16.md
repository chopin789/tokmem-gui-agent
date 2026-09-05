# R083 — Multimodal-Mind2Web Offline Feasibility

Date: 2026-08-16

## Decision

**Proceed.** Multimodal-Mind2Web is a direct, simulator-free web benchmark for
VERA-Bank-v4. The full official dataset is local, its three test protocols are
episode-disjoint, and every labeled operation maps to the current candidate
action interface. The complete Cross-Task atomic bank now also demonstrates
substantial empirical candidate complementarity.

## Official data audit

| Split | States | Episodes | CLICK | TYPE | SELECT | Positive coordinate coverage |
|---|---:|---:|---:|---:|---:|---:|
| Train | 7,775 | 1,009 | 6,513 | 936 | 326 | 94.53% |
| Cross-Task | 1,339 | 177 | 1,122 | 158 | 59 | 93.80% |
| Cross-Website | 1,019 | 142 | 827 | 120 | 72 | 95.68% |
| Cross-Domain | 4,060 | 694 | 3,405 | 560 | 95 | 94.53% |

The 47 parquet shards occupy 13.58 GB. Across all splits there are no duplicate
action IDs, unsupported operation labels, or broken within-episode action
sequences. Cross-Task websites occur in training; Cross-Website websites do
not; Cross-Domain websites and domains do not. The official split semantics
are therefore preserved.

States without a positive candidate box remain in evaluation and receive zero
element/step credit, matching the official candidate-coverage ceiling. They
are not silently filtered.

## Frozen offline metric adapter

The adapter reports the standard decomposition:

1. **Element accuracy:** a predicted backend node is positive, or a predicted
   full-screenshot normalized coordinate lies inside a positive element box.
2. **Operation F1:** official whitespace-token set F1 over operation plus
   value.
3. **Step success:** element correct and operation F1 exactly one.

VERA continues to optimize strict step success; type and grounding remain
diagnostic outcomes. The policy prompt uses only the task, prior actions, and
cached screenshot. Positive/negative labels never enter the inference prompt.

Implemented components:

- `src/cuma/mind2web_eval.py`: parser and offline metric adapter;
- `scripts/audit_multimodal_mind2web.py`: complete split/data audit;
- `scripts/prepare_mind2web_offline.py`: screenshot and episode materializer;
- `scripts/infer_mind2web_atomic.py`: aligned base/procedural generation;
- `scripts/build_mind2web_vera_cache.py`: full `0/P/E/9xJ` cache builder.

The evaluator, preprocessing, alignment, and complete-episode selection paths
are covered by tests.

All four splits are now physically materialized. Cross-Task contains 1,256
scorable and 83 retained unscorable states; Cross-Website contains 973/46;
Cross-Domain contains 3,826/234. The train-only retrieval index contains 1,009
episodes and excludes every test episode.

## Execution sequence

1. Materialize screenshots and leakage-safe trajectory JSON for all four
   splits. **Complete.**
2. Build the episodic retrieval index from the 1,009 training episodes only.
   **Complete.**
3. Run an aligned multi-source smoke test to validate parsing, coordinate
   convention, and checkpoint execution. **Complete:** 33 states / 3 complete
   episodes, 100% parse-valid for both sources; 0 reaches 12.12% step success
   and P reaches 15.15%, so full-page inference passes the nonzero gate.
4. Build a complete-episode Cross-Task pilot bank, then measure fixed sources,
   atomic oracle, and full-bank oracle. **Complete and positive.**
5. If the full bank exhibits usable headroom, run episode-disjoint VERA OOF on
   all 1,339 Cross-Task states, followed by frozen Cross-Website and
   Cross-Domain evaluation with Candidate-Prior Transport. **Cross-Task OOF is
   complete and positive; shifted-split evaluation remains active.**

The maintained working hypothesis is that structured memory interventions
produce complementary web actions and that the shared verifier can realize
part of this headroom. The hypothesis is not weakened by the data audit; only
an aligned generated bank can test it.

## Complete Cross-Task atomic result

All 1,339 states from 177 complete episodes have aligned 0/P predictions and a
100% valid parse rate.

| Source | Step success | Element accuracy | Mean operation F1 | Unique step successes |
|---|---:|---:|---:|---:|
| 0 | 176 / 1,339 (13.14%) | 16.65% | 84.25% | 63 |
| P | 171 / 1,339 (12.77%) | 18.00% | 67.41% | 68 |
| E | 74 / 1,339 (5.53%) | 6.95% | 82.16% | 34 |
| Oracle `{0,P,E}` | 284 / 1,339 (21.21%) | 26.29% | — | — |

On the 1,256 states with coordinate-scorable positive boxes, the corresponding
0/P/E/oracle step rates are 14.01%, 13.61%, 5.89%, and 22.61%.  E is a weak
fixed policy but contributes 34 successes missed by both 0 and P, lifting their
oracle from 18.67% by another 2.54 points.  Across all three sources there are
165 source-exclusive successes.  This is precisely the candidate-complementarity
regime required by the verifier method.

The full episodic source is 99.63% parse-valid.  A 33-state batched J lattice
smoke is 97--100% parse-valid across all nine gain points and adds one strict
success beyond the 0/P oracle.

The complete nine-point J lattice is now aligned on all 1,339 states.  Individual
J points obtain 73--80 strict successes, but collectively add 42 successes
unavailable to `{0,P,E}`.  The full-bank oracle is therefore 326 / 1,339 =
24.35%, another +3.14 points over the atomic oracle and +11.20 points over the
strongest fixed source.  Every source family contributes unique bank support.
The shared-verifier descriptors and candidate bank are complete.

## Episode-disjoint shared-verifier result

One candidate-conditioned verifier is retrained inside each outer episode fold
and selects directly among all 12 generated candidates.  The candidate bank,
feature ablation, folds, and model hyperparameters are fixed across seeds.

| Seed | Fixed `0` | VERA full bank | Delta | Episode-clustered 95% CI |
|---:|---:|---:|---:|---:|
| 17 | 13.14% | 18.07% | +4.93 pp | [+3.55, +6.30] pp |
| 29 | 13.14% | 17.77% | +4.63 pp | [+3.27, +6.03] pp |
| 43 | 13.14% | 17.33% | +4.18 pp | [+2.87, +5.50] pp |
| Mean | 13.14% | 17.72% | +4.58 pp | all seeds positive |

This realizes 56--66 additional strict step successes per seed.  The result is
not inherited from mobile action labels: it is obtained on 177 disjoint web
episodes with CLICK/TYPE/SELECT actions, full-page screenshots, and the official
Mind2Web element-plus-operation criterion.  It therefore supplies a genuinely
different task family for the general counterfactual-bank and shared-verifier
claim.

The nine J candidates also survive learned selection.  Relative to the matched
`{0,P,E}` verifier, the full bank gains 7 / 7 / 4 successes for seeds 17/29/43,
or +0.45 pp on average.  All three directions are positive, while their
individual clustered intervals still cross zero.  This is evidence that joint
counterfactuals contribute realized value, with Cross-Website/Cross-Domain and
larger-split evaluation retained to tighten the uncertainty rather than deleting
the mechanism.

## Artifacts

- Dataset audit: `artifacts/vera/r083/mind2web_dataset_audit.json`
- Official parquet data: `artifacts/datasets/multimodal_mind2web/`
- Official evaluator source: `external/Mind2Web/`
- UGround coordinate/block evaluation reference: `external/UGround/`
- Materialized splits: `artifacts/vera/r083/offline/`
- Train-only index: `artifacts/indices/mind2web_train_clip_v1.*`
- Atomic smoke: `artifacts/vera/r083/smoke33/`
- Complete Cross-Task atomic bank and summary:
  `artifacts/vera/r083/test_task_atomic_full/`
- Complete full episodic generation and atomic summary:
  `artifacts/vera/r083/test_task_episodic_full/`
- Complete full joint lattice:
  `artifacts/vera/r083/test_task_joint_full/`
- Full candidate cache, descriptors, verifier runs, and paired summaries:
  `artifacts/vera/r083/test_task_full_bank/`
