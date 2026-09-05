# Experiment Results

**Date:** 2026-08-15  
**Plan:** `refine-logs/EXPERIMENT_PLAN.md`

## M0 — Schema, evaluator, and alignment: PASSED

- Versioned atomic cache validates `{0,P,E,J}` identities and fails closed on
  missing or mismatched sources.
- Standalone AndroidControl scoring agrees with the preserved prediction format.
- 28 unit/integration tests pass; source tree and scripts compile.
- The episodic bank audit confirms 818 trajectories, 4,383 steps, 3,628 unique
  referenced screenshots, zero missing images, and aligned `[818,512]` rows.

## M1 — Oracle/source gate: PASSED

| Run | Result | Status |
|---|---|---|
| R002 AC-HL `{0,P}` | Oracle 50.74% vs fixed P 48.08%; +2.66 pp | PASS |
| R002 AC-LL `{0,P}` | Oracle 76.91% vs fixed P 74.03%; +2.88 pp | PASS |
| R004 retrieval alignment | Current-version 3,396-row index rebuilt and hashed | PASS |
| R005 episodic encoder | `[1,8,2560]`, finite forward/backward, zero backbone grads | PASS |
| R005 E injection | 24-token prefix; finite `[1,244,151936]` logits | PASS |
| R010 retrieval pilot | 500 states / 95 instructions; median top-1 cosine 0.853 | PASS |
| R010 E training sanity | Real CE step: loss 2.7446, finite QFormer update, zero backbone gradients | PASS |
| R010 E 256-step pilot | 256/256 finite, mean CE 2.0641, 22.59 GiB peak | PASS |
| R010 `{0,P,E}` precursor | 64 aligned states; E adds 2 successes; oracle 67.19% | PILOT PASS |
| R010 full pilot | 500 aligned states; E adds 20 successes (+4.00 pp, CI `[+2.40,+5.80]`); oracle 58.40% | PASS |
| R011 joint teacher | 56 strict conflicts; J* 12/56, fixed `(1,1)` 4/56; 3 atomic-oracle additions | PASS |
| R012 full oracle gate | 500 states × 9 gains; full oracle 61.20%; J adds 14 states (+2.80 pp, CI `[+1.40,+4.40]`) | PASS |

The `{0,P}` result proves measurable negative transfer from always-on procedural
memory and supports explicit abstention. The reconstructed E source now has
scaled causal evidence: on 500 states it repairs 20 cases where both 0 and P
fail, raising their oracle from 54.40% to 58.40%. The +4.00 pp E increment has a
bootstrap 95% CI of `[+2.40,+5.80] pp` and spans 18 high-level instructions.
The predicted P/E complementarity pattern therefore survives the larger frozen
evaluation. The joint gain lattice also gives positive mechanism evidence: on
all 56 strict P/E conflicts, `J*` adds three successes over the atomic oracle
and raises it by +5.36 pp. Fixed `(1,1)` is substantially weaker than the
per-state teacher (7.14% vs 21.43%), isolating calibrated composition from naive
concatenation.

R012 closes that evidence at full 500-state scale. The versioned cache contains
500 aligned `{0,P,E}` outcomes and all 4,500 joint-lattice outcomes. The atomic
oracle is 58.40%; `J*` raises it to 61.20% by solving 14 states missed by every
atomic intervention. The paired bootstrap interval for this +2.80 pp increment
is `[+1.40,+4.40] pp`. There are 19 strict joint-synergy states (3.80%, CI
`[2.20,5.60]`), while fixed full-gain concat succeeds on 31/500 and the
state-conditioned lattice teacher on 85/500. This is positive, full-cache
mechanism evidence for both joint composition and gain calibration.

## Readiness

- Completed must-run foundations: M0 and the full M1 `{0,P,E,J*}` oracle gate.
- Main controller result: M2 is complete and failed the learned E/J realization
  gate despite positive oracle headroom.
- Ready for autonomous review loop or paper writing: **NO**. A new registered
  learner and fresh evaluation split are required before either workflow.

## M2 — 500-state controller pilot: POSITIVE BUT UNDERPOWERED

Under five-fold episode-disjoint OOF evaluation, policy-proposal CUMA reaches
`51.47 ± 0.23%` success across three seeds versus fixed P at `51.00%`. The
episode-cluster 95% CI for this `+0.47 pp` delta is `[-1.11,+1.84] pp`, so the
main success gain is not yet resolved. CUMA nevertheless beats same-capacity,
same-input CE-only by `+8.40 pp` (CI `[+5.76,+11.07]`) and relevance supervision
by `+3.13 pp` (CI `[+0.78,+5.52]`). Policy-conditioned action proposals add
`+1.80 pp` over generic state/memory descriptors (CI `[+0.07,+3.43]`). Its
lexicographic harmful rate is `3.47%` versus fixed P's `5.00%` (delta CI
`[-2.44,-0.73] pp`). At that checkpoint R020 advanced to the identical
1,000-state intervention protocol. See `docs/CONTROLLER_PILOT_REPORT.md`.

## M2 — 1,000-state controller: POSITIVE INTERMEDIATE CHECKPOINT

The complete 1,000-state cache strengthens the mechanism evidence. Fixed
`0/P/E` are `13.0/50.8/17.3%`; the atomic oracle is `56.4%`, and `J*` raises it
to `59.0%` by adding 26 exact successes (`+2.6 pp`, bootstrap CI
`[+1.7,+3.6]`). The independently added 500 states reproduce the same +2.6 pp
J increment and 3.2% strict-synergy rate. Fixed `(1,1)` reaches only 5.1%
versus 14.7% for the state-conditioned J teacher.

After correcting training-time J semantic identity, policy-proposal CUMA reaches
`51.37 ± 0.25%` versus fixed P at `50.80%` (`+0.57 pp`, episode-cluster CI
`[-0.35,+1.42]`). It reduces lexicographic harm from 4.60% to 2.50% and exact
harm from 2.60% to 1.50%, with both paired harm reductions statistically
resolved. CUMA exceeds relevance supervision by +1.40 pp (CI
`[+0.30,+2.47]`) and matched CE by +7.97 pp (CI `[+5.86,+10.26]`).

The unresolved issue is source realization: present gains come primarily from
choosing 0 instead of harmful P, while E/J switches are not yet reliably net
positive. Categorical gains, P-anchor weighting, and P-relative calibration
were retained as diagnostics but did not exceed the corrected primary. R020 is
therefore expanding to a fully versioned 2,000-state cache; see
`docs/CONTROLLER_1000_REPORT.md`.

### 2,000-state mechanism and controller checkpoint: STOPPED

The independently added states 1000–1999 are harder for fixed P (`45.5%`) but
retain E complementarity: E adds 25 successes over `{0,P}` (`+2.5 pp`, CI
`[+1.6,+3.5]`). On all 2,000 states, fixed `0/P/E` are
`13.35/48.15/16.75%`; E adds 55 successes (`+2.75 pp`, CI
`[+2.05,+3.50]`) and raises the atomic oracle from `51.10%` to `53.85%`.
This passes the registered atomic continuation gate. The full joint cache also
passes: J adds 36 successes over the atomic oracle (`+1.80 pp`, CI
`[+1.25,+2.40]`), giving a 55.65% full oracle and 64 strict-synergy states.
On the new 1,000 states alone, J remains positive but smaller: 9 additions
(`+0.90 pp`, CI `[+0.40,+1.50]`) and 28 strict-synergy states.

The learned realization does not pass. Null-relative CUMA reaches
`48.77 +/- 0.13%` versus P at `48.15%` (`+0.62 pp`, episode-cluster CI
`[-0.30,+1.53]`) and lowers null-relative harm from 5.25% to 1.65%. However,
its E selections have net success `-10/-14/-4` versus P across seeds and J has
`-2/0/-2`; all aggregate improvement comes from choosing 0. A final
P-reference diagnostic is also unresolved at 48.47% (`+0.32 pp`, CI
`[-0.16,+0.79]`), with E net `-5/0/-3` and J selected only `1/0/4` times.

Accordingly, the E/J mechanism hypotheses are retained, but the hypothesis that
the current controller design can realize them is contradicted. Controller
iteration stops here rather than tuning further on the 2,000-state cache. See
`docs/CONTROLLER_2000_STOP_REPORT.md`.
