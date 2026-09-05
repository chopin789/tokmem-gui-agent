# VERA-v2 Frozen Independent-Target Protocol

Date frozen: 2026-08-15

## Immutable method

- Candidate bank: `0`, `P`, `E`, and the nine Cartesian joint gains
  `{0.25, 0.5, 1.0} x {0.25, 0.5, 1.0}`.
- Evidence: full state context plus candidate proposal, task/image
  interactions, parsed action, UI geometry, and source/gain identity.
- Candidate ablation: remove the eight hand-designed disagreement features.
- Verifier: balanced ExtraTrees, 400 trees, `max_features=0.05`, leaf 2,
  seeds 17/29/43.
- Selection: independent per-seed argmax over predicted exact-action success.
- No target fitting, calibration, threshold selection, feature selection, or
  candidate pruning is permitted before the primary target result is recorded.

## Frozen artifacts

| Artifact | SHA-256 |
|---|---|
| `artifacts/vera/r068/multibench_train5635.pt` | `429b8fba968739a3d4423d2cae3eacb4c9793b1aff6e27b190e1f0dde450816a` |
| `artifacts/vera/r068/vera_v2_multibench_frozen.joblib` | `32e151927e235c7b9af1061156276b39325648f4141362537ce93a4d5552c4a6` |
| `artifacts/vera/r068/vera_v2_multibench_frozen.joblib.manifest.json` | `c03824872dceee0d801c6684580390101e32ac5b3973da41b3019762f8faf6f8` |

The training bank is the ordered concatenation of 2,000 AndroidControl-high
states and 3,635 GUI-Odyssey states, covering 576 episodes. The bundle contains
three models and declares raw candidate width 1,613, effective width 1,605,
state-context width 4,288, and materialized input width 5,893. Each serialized
model reports `n_features_in_ = 5893`.

## Primary independent evaluation

1. Build the complete target candidate bank without reading target outcomes
   during candidate generation.
2. Pass exact schema, candidate-name, action-vocabulary, feature-layout, and
   width checks in `scripts/eval_vera_frozen.py`.
3. Record every fixed candidate, the strongest fixed candidate, atomic oracle,
   full-bank oracle, each seed's VERA result, paired episode-bootstrap interval,
   and benefit/harm counts.
4. The primary method comparison is full VERA versus the strongest fixed
   candidate on identical states. Full VERA versus atomic-only VERA remains the
   candidate-bank mechanism comparison.
5. Preserve the first result even if negative. Any later adaptation is a
   separately named experiment and cannot replace this frozen evaluation.

No success result is attached to this bundle at freeze time; its training rows
were deliberately not rescored as prospective evidence.
