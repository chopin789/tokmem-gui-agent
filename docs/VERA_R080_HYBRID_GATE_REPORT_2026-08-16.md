# R080: Calibration-Selected Hybrid Expansion Gate

Date: 2026-08-16

## Question

R079 showed that CEV was relatively strong at low compute while predicted
atomic failure was relatively strong at the 50% and 75% points. R080 tested
whether a calibration-selected convex mixture could improve online expansion.
Both scores were standardized using calibration episodes only. A weight from
`{1, 0.75, 0.5, 0.25, 0}` was selected by calibration success, after which a
calibration quantile produced independent target-state decisions.

## Results

The comparison uses identical candidate verifiers, folds, and seeds. Entries
are the hybrid delta over ordinary online CEV in percentage points.

| Benchmark | 25% | 50% | 75% |
|---|---:|---:|---:|
| AndroidControl High 2K | -0.083 | 0.000 | 0.000 |
| GUI-Odyssey 3,635 | -0.092 | -0.018 | 0.000 |
| MobiBench canonical | 0.000 | +0.042 | 0.000 |
| MobiBench extra trajectories | -0.112 | +0.126 | +0.070 |

Across the twelve benchmark--budget cells, three improve, four decline, and
five are unchanged. The macro cell delta is -0.006 points. On the extra
trajectory block, the apparent 50% improvement is seed-inconsistent
(+2/+9/-2 successes), and calibration-selected weights vary sharply across
folds.

## Decision

The hypothesis that calibration-selected CEV/difficulty mixing provides a
stable v5 improvement is contradicted by the four-block evidence. R080 is
stopped and VERA-v4 remains active. The implementation and artifacts are kept
as a complete negative-result record; the hybrid is excluded from the main
method and can appear only as an appendix diagnostic if useful.

This result does not weaken the candidate bank or shared verifier. It isolates
the failure to a more complicated gate whose aggregate effect is zero.

## Artifacts

- MobiBench-extra development run: `artifacts/vera/r080/mobibench_extra_hybrid/`
- Cross-benchmark runs: `artifacts/vera/r080/cross_benchmark_hybrid/`
- Hybrid implementation: `scripts/eval_vera_staged_bank_oof.py`
