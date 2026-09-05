# CUMA Controller Pilot Report

**Date:** 2026-08-15  
**Protocol:** 500 AC-HL states, 95 episodes, five episode-disjoint outer folds;
for each outer fold, three folds train, the next fold calibrates selective risk,
and one fold tests. All systems use the same 64-hidden-dimension router,
descriptors, folds, seeds, and frozen intervention cache. Reported uncertainty
uses 20,000 episode-cluster bootstrap samples over seed-averaged OOF decisions.

## Raw comparison table

| System | Supervision / input | Success, mean ± seed SD | Delta vs fixed P | Episode-bootstrap 95% CI | Lexicographic harmful | Exact negative transfer | Coverage |
|---|---|---:|---:|---:|---:|---:|---:|
| Fixed P | always-on Bank-12 | 51.00% | — | — | 5.00% | 3.40% | 100.00% |
| Relevance router | semantic relevance; matched proposal descriptor | 48.33 ± 1.21% | -2.67 pp | [-4.53, -0.99] pp | 4.27% | 2.80% | 86.60% |
| CE-only router | best-source class; matched proposal descriptor | 43.07 ± 0.83% | -7.93 pp | [-10.76, -5.16] pp | 0.13% | 0.13% | 59.53% |
| CUMA, no policy proposal | paired utility; generic state/memory descriptor | 49.67 ± 0.42% | -1.33 pp | [-2.46, -0.47] pp | not in corrected v2 report | 3.20% | 93.67% |
| CUMA-balanced | source-balanced paired utility + policy proposal | 50.47 ± 0.31% | -0.53 pp | [-2.59, +1.36] pp | 2.67% | 2.07% | 95.40% |
| **CUMA** | **paired utility + policy proposal** | **51.47 ± 0.23%** | **+0.47 pp** | **[-1.11, +1.84] pp** | **3.47%** | **2.33%** | **98.47%** |
| Full `{0,P,E,J*}` oracle | cached upper bound | 61.20% | +10.20 pp | — | — | — | — |

Matched comparisons for the main CUMA variant are +8.40 pp over CE-only (95%
CI `[+5.76,+11.07]`), +3.13 pp over relevance (CI `[+0.78,+5.52]`), and
+1.80 pp over the no-policy-proposal descriptor (CI `[+0.07,+3.43]`). Its
lexicographic harmful rate is 1.53 pp below fixed P (CI
`[-2.44,-0.73]` pp). The success improvement over fixed P is not yet
statistically resolved.

## Key findings

1. **Observation:** paired counterfactual supervision is substantially better
   than matched CE and relevance labels. **Interpretation:** the intervention
   ordering contains information that a best-class target or semantic match
   discards. **Implication:** CUMA's proposed supervision survives the first
   episode-disjoint test. **Next step:** repeat at larger cache scale and add a
   pairwise-loss ablation under identical calibration.

2. **Observation:** adding policy-conditioned atomic action proposals improves
   CUMA by 1.80 pp with a cluster interval above zero. **Interpretation:** generic
   state/retrieval similarity cannot reliably predict whether a memory changes
   this frozen policy helpfully; action-family and proposal disagreement expose
   the missing policy-conditional signal. **Implication:** proposal readouts are
   a core descriptor, not an optional engineering feature. **Next step:** scale
   the cache, then replace full draft text with cheaper prefix/readout features
   and measure the accuracy/latency frontier.

3. **Observation:** CUMA reduces lexicographic harm from 5.00% to 3.47%, but its
   +0.47 pp success delta over P has CI crossing zero. **Interpretation:** the
   method learns useful abstention and occasional E/J choices, while 500 states
   contain too few independently distributed E/J exact-success examples to
   resolve the main performance delta. **Implication:** this is a positive
   controller pilot, not an ICLR-level main result. **Next step:** expand the
   same frozen protocol to 1,000 states before changing architecture or claims.

4. **Observation:** source balancing trades success for lower harm (50.47%
   success, 2.67% harmful). **Interpretation:** aggressively upweighting rare
   sources improves selectivity but over-selects E/J on this small cache.
   **Implication:** keep ordinary CUMA as the primary empirical variant and
   retain balancing as a risk-coverage ablation. **Next step:** revisit only
   after the larger cache provides more rare-source positives.

## Artifact pointers

- Frozen counterfactual cache: `artifacts/r012/ac_high_0PEJ_lattice_full500.jsonl`
- Policy-proposal descriptor: `artifacts/r020/ac_high_controller_descriptors_proposal.pt`
- Corrected matched OOF reports: `artifacts/r020/controller_oof_proposal_v2/`
- Full oracle report: `artifacts/r012/ac_high_0PEJ_lattice_full500_oracle.json`
