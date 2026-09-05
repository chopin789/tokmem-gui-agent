# VERA R064 Prospective Protocol

Date frozen: 2026-08-15

## Objective

Test whether the already selected VERA-Bank verifier improves over fixed `P`
on states that were unavailable during method and hyperparameter selection.

## Frozen training side

- Training bank: the first 2,000 AndroidControl-high states.
- Candidate set: explicit `0/P/E/9xJ` bank, in the order stored by
  `artifacts/vera/ac_high_candidate_bank_2000.pt`.
- Verifier: balanced ExtraTrees with 400 trees, `max_features=0.05`, leaf size
  2, seeds 17/29/43.
- Decision: unconditional candidate-score argmax. There is no target-side
  threshold or calibration.
- Feature layout and both procedural/action vocabularies are inherited from the
  2,000-state artifacts. Unseen actions receive no new one-hot coordinate.

The three fitted verifiers must be serialized before any target outcome is
read by the evaluator.

## Target selection

- Traverse AndroidControl-high in original dataset order after state 1,999.
- Exclude every episode represented in the frozen training prefix.
- Select complete unseen episodes until the requested minimum state count is
  reached.
- Selection uses only indices, IDs, and image paths; no action or outcome is
  inspected.

The initial execution is a minimum 64-state systems sanity. A valid bank with
directionally non-negative aggregate behavior authorizes immediate expansion;
only a schema/executor failure or a large, consistent negative delta across all
three frozen seeds is treated as a severe violation.

## Metrics

- exact-action success and delta versus fixed `P`;
- beneficial and harmful switches;
- net atomic and joint contributions;
- per-seed results and episode-cluster bootstrap intervals;
- atomic and 12-bank oracle coverage as diagnostics.

No result from this block may change the candidate set, evidence layout, tree
hyperparameters, or selection rule. Any future method variant starts a new
registered run and is evaluated on a later untouched episode block.

## Completed outcome

The sanity block and immediately following expansion contain 48 complete,
non-overlapping unseen episodes and 326 states in total. They were combined only
after both independent banks had been generated.

| Seed | Fixed P | Frozen VERA | Gain | Episode-bootstrap 95% gain |
|---:|---:|---:|---:|---:|
| 17 | 152/326 | 160/326 | +2.45 pp | `[+0.29,+4.76]` pp |
| 29 | 152/326 | 159/326 | +2.15 pp | `[+0.30,+4.06]` pp |
| 43 | 152/326 | 161/326 | +2.76 pp | `[+0.65,+5.02]` pp |
| Mean +/- sample std | 46.63% | **49.08 +/- 0.31%** | **+2.45 +/- 0.31 pp** | all positive |

Artifacts:

- verifier: `artifacts/vera/r064/vera_frozen_2k.joblib`;
- combined target bank:
  `artifacts/vera/r064/ac_high_candidate_bank_prospective326.pt`;
- result: `artifacts/vera/r064/prospective_combined326_results.json`.
