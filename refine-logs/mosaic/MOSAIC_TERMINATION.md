# MOSAIC Termination Record

## Decision

Terminate **continuous response-surface distillation from the historical single-run J lattice**.

## Evidence that crossed the stop boundary

- The registered off-grid probe achieved 14.236% success retention and 0.347% exact canonical-action agreement, below the pre-registered 90% and 80% thresholds.
- More importantly, an exact-grid control reproduced only 14 of 86 historical successful anchors.
- Two executions under the current runtime agreed on success for 98.15% of 324 state-gain pairs, localizing the conflict to historical-to-current reproduction rather than arbitrary current-run noise.
- Historical cached predictions still rescore as 86/86 successes under the current evaluator, so evaluator drift does not explain the conflict.
- Pinned file hashes match; the historical manifest did not pin the complete numerical runtime and deterministic execution conditions.

## Claims removed

- The historical J lattice is a stable continuous response surface.
- Its 36 J-only states can be used as ground-truth canonical-basin labels.
- Smoothness near those anchors is a viable current method premise.

## Hypotheses retained

- Composition can improve some GUI decisions under at least some execution conditions.
- A replicated distribution of intervention outcomes can reveal stable positive utility even when one-shot labels cannot.
- Executor nuisance may be predictable or controllable enough to support a stability-aware policy.
- Episodic memory retains measured unique utility in the atomic cached experiment; its cross-runtime stability remains untested, not false.

## Successor question

Can a method learn to choose memory interventions by their **replicated lower-tail causal utility**, rather than by a single observed success, and thereby obtain gains that survive execution nuisance?

