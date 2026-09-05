# SCOPE-BR Development Pilot Stop Report

Date: 2026-08-15.  
Decision: **STOP SCOPE-BR as the current ICLR method candidate.**

## Registered question

Can replicated, nuisance-blocked memory outcomes support a structured stable-intervention policy in which task-action basin bifurcation adds information beyond scalar success mean and variance?

The external idea review required:

- at least 8 stable E/J-over-P states in the initial subset;
- immediate stop of the heterogeneous-composition line below roughly 5;
- basin features must predict held-out environment failure beyond scalar success statistics.

## Execution

- States: all 36 historical J-only audit states.
- Arms: same-length `{00,10,01}` plus the registered nine positive J doses.
- Replicas: two complete 12-arm batches, on GPU 0 and GPU 1.
- Predictions: 864 in the decisive run; 216 preceding atomic-control predictions.
- Decisive runtime: 118.13 and 118.76 seconds; about 0.066 GPU-hours.
- Full executor fingerprint: `artifacts/manifests/executor_runtime_2026-08-15.json`.
- Frozen pilot digest: `6a658eb4065897ddc700b1ac7e2afa046a788beb9cb062d3900e21d20e96e5a5`.

All 12 interventions for a state were decoded in the same batch, so within-block arm comparisons do not mix different execution periods.

## Decisive results

| Test | Required | Observed | Verdict |
|---|---:|---:|---|
| States with a conservative E/J gain over P in both blocks | >= 8 | **4 / 36** | Fail |
| Predeclared hard-stop boundary | do not fall below ~5 | **4** | Stop triggered |
| Same states after task-basin agreement requirement | >= 8 | **4 / 36** | Fail |
| Cross-replica success agreement across arms | diagnostic | **97.22%** | Current executor is highly stable |
| Cross-replica task-basin agreement | diagnostic | **93.75%** | Little within-current basin variation |
| Cross-replica exact-action agreement | diagnostic | **83.10%** | Text/action details vary more than success |

The four stable non-procedural states were `155`, `798`, `933`, and `1017`.

- On 155 and 933, E and almost every J dose beat P, so the evidence does not identify a composition-specific mechanism.
- On 798, only `J(0.5,0.25)` beat P in both blocks.
- On 1017, only `J(0.5,1)` beat P in both blocks.

Thus only two states show dose-specific repeat-stable J evidence in this intentionally favorable historical J-only subset.

## Basin hypothesis test

Five-fold state-held-out linear probability models predicted the historical environment outcome from the two current replicas.

| Population | Scalar mean/variance Brier | + basin Brier | Scalar AUC | + basin AUC |
|---|---:|---:|---:|---:|
| All 12 arms | **0.15098** | 0.15150 | **0.68369** | 0.68205 |
| Nine J arms | **0.20288** | 0.20428 | 0.53518 | 0.53879 |

The basin features did not lower Brier in either population. The tiny J-only AUC change does not offset worse calibration and remains close to chance. On this pilot, basin structure is not an indispensable learning object; it is decorative.

## Interpretation

SCOPE-BR's premise required a useful distribution of executor nuisance that could be sampled, modeled, and regularized. Instead:

1. the two current device blocks are highly stable;
2. both differ sharply from the historical execution;
3. only four states retain conservative non-procedural advantage over P;
4. action-basin consistency does not explain historical transfer beyond scalar statistics.

The parsimonious current interpretation is an unresolved historical-to-current environment discontinuity, not a rich stationary nuisance distribution that SCOPE-BR can learn from the available harness.

## Hypotheses retained

- Memory composition can help under some execution conditions; current evidence includes two dose-specific repeat-stable states.
- Episodic memory may have stable utility on populations not selected through historical J-only behavior.
- A future harness that deliberately generates multiple reproducible executor environments could make structured stability learning viable.
- The old/current discrepancy may have a discoverable numerical cause; no cause has been identified or ruled out.

These live hypotheses do not rescue SCOPE-BR's current method claim, because its registered signal and differentiator both failed.

## Claims rejected for this candidate

- The present nuisance replicas contain enough stable E/J signal to train the proposed policy.
- Task-action basin bifurcation adds predictive value beyond scalar success mean/variance on the audited population.
- The historical-to-current discrepancy can presently serve as samples from one learnable nuisance distribution.

## Artifacts

- Registered arms: `artifacts/stability/registered_scope_pilot_doses.json`
- Replica 1: `artifacts/stability/scope_replica1/`
- Replica 2: `artifacts/stability/scope_replica2/`
- Machine-readable analysis: `artifacts/stability/scope_pilot_analysis.json`
- Analysis implementation: `scripts/analyze_scope_stability_pilot.py`

