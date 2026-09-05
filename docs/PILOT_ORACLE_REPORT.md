# Partial Oracle Gate: Null versus Bank-12

Date: 2026-08-14 UTC

## Decision

The first intervention gate is positive. Bank-12 is substantially stronger than
the null source on average, yet it is not pointwise dominant. An oracle that can
abstain from procedural memory improves over fixed Bank-12 by **2.66 percentage
points on AC-HL** and **2.88 points on AC-LL**. CUMA must therefore retain the
explicit null source and learn state-conditional utility rather than always
injecting procedural memory.

This is deliberately a partial result: it validates the `{0,P}` arbitration
premise but does not yet measure episodic complementarity or calibrated joint
closure. It neither substitutes for nor weakens the planned `{0,P,E,J}` gate.

## Results

| Split | States | Fixed 0 | Fixed P | Oracle `{0,P}` | Headroom over best fixed | P negative-transfer states |
|---|---:|---:|---:|---:|---:|---:|
| AC-HL | 7,708 | 12.60% | 48.08% | 50.74% | +2.66 pp | 362 (4.70%) |
| AC-LL | 7,708 | 32.85% | 74.03% | 76.91% | +2.88 pp | 290 (3.76%) |

The bootstrap 95% confidence intervals for headroom are approximately
`[2.31, 3.02] pp` on AC-HL and `[2.52, 3.26] pp` on AC-LL. The corresponding
machine-readable artifacts are:

- `artifacts/pilot/ac_high_0P.jsonl`
- `artifacts/pilot/ac_high_0P_oracle.json`
- `artifacts/pilot/ac_low_0P.jsonl`
- `artifacts/pilot/ac_low_0P_oracle.json`

## Interpretation against paper claims

1. **C1 remains live and gains direct motivation.** Relevance-only supervision
   cannot encode the 362/290 cases where a globally strong memory source reduces
   action utility; paired intervention outcomes can.
2. **Explicit abstention is necessary.** Null is not a cosmetic baseline. It is
   the correct action on a measurable subset of states.
3. **C2 is not tested by this cache.** Episodic predictions must be regenerated
   under the frozen source version before P/E complementarity and J synergy can
   be claimed empirically.

## Reproduction

The cache builder and oracle analysis are versioned in
`scripts/build_ac_atomic_cache.py` and `scripts/oracle_headroom.py`. Both reports
record source hashes and bootstrap settings. A full cache build fails closed
when any required source or joint-lattice point is absent.
