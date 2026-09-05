# ICLR Method Positioning

## Working title

**CUMA: Counterfactual Utility-Guided Memory Arbitration for GUI Agents**

## One-sentence pitch

CUMA teaches a GUI agent when abstract procedure, retrieved experience, their
calibrated joint action, or no memory will improve the current action by
distilling paired potential outcomes under a frozen policy.

## Draft abstract

Recent memory-selection methods increasingly recognize that semantic relevance
is not downstream utility, but they either score text memories online or train
best-choice selectors over fixed memory structures. GUI control exposes a
harder compositional case: an
abstract procedural prior and a semantically related episode can each be useful,
yet their uncontrolled injection can change the current action for the worse.
We introduce CUMA, a counterfactual utility-guided memory arbiter over no memory,
procedural codes, episodic latents, and a calibrated joint intervention. CUMA
executes a fixed GUI policy under paired memory interventions, converts their
policy-conditional outcomes into ordinal preferences, and distills them into a
lightweight selective controller. A positive-gain lattice defines a joint
teacher, while realized-branch targets ensure that the source scored during
learning is the gain point actually instantiated rather than the unattainable
oracle point. Held-out risk calibration lets the model abstain when all memories
are predicted harmful. The resulting method targets action utility rather than
retrieval relevance while reusing existing memory encoders and a frozen
backbone. This is the intended method abstract; the present learned controller
does not yet support submitting these claims, as recorded below.

## Contributions

1. A gold-free action-time formulation that distills exhaustive heterogeneous
   GUI memory interventions using paired ordinal utility and an explicit
   no-memory action, rather than online task scoring or winner-class labels.
2. A single lightweight controller that constructs and scores a calibrated
   joint procedural–episodic action with the same semantics in training and
   inference.
3. A claim-driven evaluation of negative transfer, oracle source regret,
   risk–coverage, and long-horizon task success under natural and shifted memory
   conflicts.

## Current evidence checkpoint and claim boundary

- On 2,000 aligned AndroidControl states, E adds 55 successes over `{0,P}` and
  J adds another 36 over `{0,P,E}`. J's +1.80 pp interval `[+1.25,+2.40]`
  excludes zero; fixed `(1,1)` reaches only 4.60% versus J* at 13.45%.
- Corrected episode-disjoint CUMA reaches 48.77% versus fixed P at 48.15%. Its
  +0.62 pp success interval `[-0.30,+1.53]` is unresolved, though harm falls
  from 5.25% to 1.65%.
- The decisive failure is source realization, not only statistical power: E/J
  selections are net negative versus P across the three primary seeds. A
  P-reference diagnostic also leaves E net negative and almost never selects
  J. The present method therefore supports the intervention/oracle story and
  abstention safety, but not the claimed learned heterogeneous arbitration.
- No ICLR submission should present the current controller as a successful
  CUMA realization. Further work requires a newly registered learner and fresh
  evaluation data; additional threshold tuning on these states is disallowed.

## Language rules

- Always use source names `{0,P,E,J}`.
- `PE(1,1)` is a fixed-fusion baseline/lattice point, never the proposed source.
- Call utility policy-conditional intervention utility, not an intrinsic memory
  property.
- Define counterfactual as fully materialized controlled branches under frozen
  `V`; do not imply population-level causal identification across policies.
- Call synergy auxiliary supervision/analysis, not a second controller.
- State H1–H4 as hypotheses until corresponding results exist; do not weaken or
  present them as measured facts prematurely.
