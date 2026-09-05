# VERA-Bank-v4 Frozen Independent-Target Protocol

Date frozen: 2026-08-16

This protocol is the immutable rule for the next independent fourth benchmark
or executable rollout. Results already observed on AndroidControl,
GUI-Odyssey, and MobiBench cannot be presented as prospective evidence for
this freeze.

## Frozen method

### Candidate schema

- Atomic candidates: `0`, `P`, `E`.
- Joint candidates: the nine Cartesian gains in
  `{0.25,0.5,1.0} x {0.25,0.5,1.0}`.
- Candidate ordering and action vocabulary must exactly match the frozen
  bundle.

### Candidate verifier

- Evidence: `context-candidate` with the eight disagreement scalars removed.
- Balanced ExtraTrees, 400 trees, `max_features=0.05`, leaf 2.
- Seeds: 17, 29, 43.
- Score target: exact-action success.

### Candidate-Prior Transport

- Calibration unit: complete episodes.
- Per-candidate Laplace smoothing: 1.0.
- Shift statistic: mean absolute candidate logit offset.
- Trigger: apply offsets iff the statistic is strictly greater than 0.25.
- Below the trigger, preserve untransported verifier scores.

### Counterfactual Expansion Value

- Training target:
  `1[max_J success > max_{0,P,E} success]`.
- Inputs: atomic verifier scores, pairwise atomic proposal agreement, atomic
  action syntax, and atomic UI geometry; 194 dimensions.
- No J proposal, J feature, J score, target outcome, or future target state may
  enter the gate.
- Gate: balanced ExtraTrees, 200 trees, `max_features=0.5`, leaf 5.
- Calibration budget: 0.75.
- Online threshold: the calibration-set 25th percentile of CEV probability.

### Online action order

1. Generate `0/P/E` and compute their verifier scores.
2. Compute CEV using atomic-only evidence.
3. If CEV is below the frozen calibration quantile, execute atomic argmax.
4. Otherwise generate all nine J candidates and execute argmax over all twelve
   transported or untransported scores, as decided by the shift trigger.

No target-label threshold tuning, candidate pruning, gate-family selection, or
test-batch ranking is permitted.

## Frozen artifacts

| Artifact | SHA-256 |
|---|---|
| `artifacts/vera/r068/multibench_train5635.pt` | `429b8fba968739a3d4423d2cae3eacb4c9793b1aff6e27b190e1f0dde450816a` |
| `artifacts/vera/r068/vera_v2_multibench_frozen.joblib` | `32e151927e235c7b9af1061156276b39325648f4141362537ce93a4d5552c4a6` |
| `artifacts/vera/r076/vera_v4_expansion_gate_ac_odyssey.joblib` | `addaba0ac9fe0a5fbfefc75533063651a93486bebe7ff4b7988f0f5fe4d4e6c5` |
| `artifacts/vera/r076/vera_v4_expansion_gate_ac_odyssey.joblib.manifest.json` | `d07784dd32e52e613fd9f7f0d33a2b52e8c9f70da9eca6bbedd231386d83795f` |

The verifier and gate were trained on the same ordered 5,635-state,
576-episode AndroidControl+GUI-Odyssey union. The gate has three seed-matched
models and 201 positive counterfactual-expansion states.

## Required independent evaluation

1. Preserve the first complete result even if negative.
2. Report the calibration/test episode counts and actual expansion rate.
3. Report fixed candidates, strongest fixed, atomic oracle, full-bank oracle,
   full v3, online v4, and draft count per state.
4. Report every seed, probability-averaged ensemble, benefit/harm counts,
   paired episode bootstrap, and exact artifact hashes.
5. Keep any later adaptation under a new round and name; it cannot replace the
   frozen result.
