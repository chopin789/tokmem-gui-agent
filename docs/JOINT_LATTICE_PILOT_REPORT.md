# Joint Gain Lattice Pilot

Date: 2026-08-14 UTC

## Decision

R011 passes its mechanism gate. From the frozen 500-state AC-HL cache, a
gold-free rule identifies 56 states where both P and E materialize executable
actions but predict different normalized action families. On this complete
strict-conflict set, the calibrated nine-point teacher `J*` recovers three
successes missed by all atomic sources.

`J*` raises the `{0,P,E}` oracle from 60.71% to 66.07% on these conflicts, an
absolute +5.36 pp contribution (3/56; bootstrap 95% CI `[0,+12.50] pp`). The
interval remains wide at pilot scale, but the exact synergy count is positive
and the recovered states span three episodes. H4 is therefore retained with
direct intervention evidence; R012 must measure its scale on the full cache.

## Why calibrated J is not full concatenation

| Joint object | Success | Parse-valid |
|---|---:|---:|
| fixed `(0.25,0.25)` | 5/56 (8.93%) | 15/56 |
| fixed `(0.25,0.5)` | 4/56 (7.14%) | 11/56 |
| fixed `(0.25,1)` | 3/56 (5.36%) | 10/56 |
| fixed `(0.5,0.25)` | 7/56 (12.50%) | 23/56 |
| fixed `(0.5,0.5)` | 4/56 (7.14%) | 15/56 |
| fixed `(0.5,1)` | 5/56 (8.93%) | 13/56 |
| fixed `(1,0.25)` | 6/56 (10.71%) | 19/56 |
| fixed `(1,0.5)` | 5/56 (8.93%) | 14/56 |
| fixed `(1,1)` concat | 4/56 (7.14%) | 14/56 |
| per-state calibrated `J*` | 12/56 (21.43%) | teacher-selected |

Among the 12 successful teacher actions, selected gains are `(0.25,0.25)` for
five states, `(0.25,0.5)` for two, `(0.5,0.25)` for four, and `(1,0.5)` for one.
The three atomically unrecovered successes use `(1,0.5)`, `(0.25,0.25)`, and
`(0.25,0.25)`. Thus the positive result is specifically evidence for
state-conditioned calibration; fixed full-gain concatenation is not J.

## Recovered synergy states

- Source index 131, episode 5234, gains `(1,0.5)`.
- Source index 155, episode 5676, gains `(0.25,0.25)`.
- Source index 283, episode 11632, gains `(0.25,0.25)`.

All three have zero primary success under 0, P, and E and primary success under
the selected joint intervention. The exact predictions are stored in the joint
report rather than hand-copied into the claim.

## Composition closure and sanity history

The first composition sanity exposed a scale mismatch: unit-normalizing the
Bank-12 block amplified its atomic RMS from 0.0333 to 1.0. The valid v2 object
uses frozen, versioned source calibration

```text
C(P,E;a) = [a_P gamma_P (LN(P)+t_P); a_E gamma_E (LN(E)+t_E)],
gamma_P = 0.033323, gamma_E = 1.0.
```

`gamma_P` is measured from the frozen Bank-12 input embeddings and `gamma_E`
from the frozen normalized QFormer output contract. The failed v1 outputs are
retained as diagnostics and excluded from evidence. V2 uses fixed orthogonal
type embeddings, exact 24-token E, the frozen P token block, one shared visual
encoding per state, and nine independently decoded interventions. Peak GPU
memory was 10.18 GiB.

## Versioned artifacts

- Strict conflict manifest: `artifacts/pilot/ac_high_J_valid_conflicts.json`
- Fixed type/source-scale object: `artifacts/pilot/joint_type_embeddings_v2.pt`
- Merged per-gain predictions: `artifacts/pilot/joint_valid56/`
- Full strict-conflict cache: `artifacts/pilot/ac_high_0PEJ_lattice_valid56.jsonl`
- Four-source oracle report:
  `artifacts/pilot/ac_high_0PEJ_lattice_valid56_oracle.json`
- Gain and synergy report:
  `artifacts/pilot/ac_high_0PEJ_lattice_valid56_joint_report.json`

The full cache has 56/56 aligned rows, complete 0/P/E coverage, nine joint
points per row, one intervention-version digest, and exact sparse source-index
validation.
