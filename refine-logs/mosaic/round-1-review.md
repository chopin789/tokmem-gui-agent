# MOSAIC Round 1 Review

<details open>
<summary>Full raw GPT-5.4 xhigh review</summary>

Overall: 6.6/10 — REVISE

Bottom line: this is much better anchored than the stopped controller and mostly preserves the right problem. The strongest idea is real: optimize the executed memory intervention itself, using the offline response surface, instead of predicting a rare E/J winner label before the frozen policy runs. But the proposal is not yet clean enough at the exact place it has to be strongest: the target is an outcome-weighted mixture of branch token distributions, while the executed object is a continuous off-grid dose. That leaves a reviewer-sized gap between “dense supervision” and “realized E/J recovery.”

Scores

- Problem Fidelity: 8/10
- Method Specificity: 6/10
- Contribution Quality: 6/10
- Frontier Leverage: 7/10
- Feasibility: 6/10
- Validation Focus: 8/10
- Venue Readiness: 6/10

Weighted overall: 6.6/10

Why it basically works conceptually

- It stays on the actual failure: the controller learned P→0 abstention, not positive E/J realization.
- It does not drift into a verifier/reranker paper.
- The “same object is trained and executed” idea is the right pressure point and is more principled than another gain head.

Where the proposal is still vulnerable

1. The outcome-weighted mixture target is only conditionally justified.

The utility signal lives in branch outcomes, not in the convex average of branch logits. If positive arms produce different structured actions, the target can become a pseudo-policy no branch actually realized. The proposal knows this, because it already includes an incompatibility diagnostic/fallback.

The extra diagnostic makes this more serious, not less: adjacent 3x3 J gains have 91.3% action-family agreement, but only 63.6% exact structured-action agreement, and 15/36 J-only exact-success states succeed at just one of nine gains. So local semantic smoothness exists, but exact success is still spiky. That means “surface distillation” is not yet the same as “surface smoothness,” and exact off-grid transfer is a central falsifiable risk.

2. The difference from the failed gain head is real, but still fragile in presentation.

Yes, this is better than the old gain head because the gradient passes through the frozen policy and supervises the executed intervention, not a scalar gain prediction. But if the core target remains “outcome-weighted soft logits over successful branches,” reviewers can still summarize it as:

- a learned gain gate
- plus OGLS-style soft distillation
- on top of frozen memory injection

That is not enough separation from FocusMem / FluxMem / OGLS-SD unless the paper proves the response-surface structure is doing indispensable work.

3. Exact-null is coherent; off-grid execution is the shaky part.

The hard-concrete null path is coherent and useful. I buy the exact-zero story.

What I do not fully buy yet is the continuous-dose claim as the main paper claim. The measured object is a sparse 16-point lattice; the executed object is any point in [0,1]^2. Given the new diagnostic, exact-success behavior may be highly localized. If fallback becomes “quantize to the grid,” the paper is still viable, but the main claim narrows a lot.

Dimension-specific weaknesses and fixes for scores <7

Method Specificity — 6/10  
Weakness: the central target is underdefined when positive arms disagree on structured action; the margin term’s `y_best` is not fully pinned down; “axes have exact semantics” is slightly overstated because only corners are exact atomic interventions, while interior axis points are partial single-source doses.

Concrete fix: make the primary target branch-supported. Mix only over positive arms that share a structured action family / argument skeleton; otherwise default to the highest-dominance arm for that state. Also define `y_best` exactly and tighten the wording around axis semantics.

Priority: High

Contribution Quality — 6/10  
Weakness: novelty survives only narrowly. Without stronger isolation, this can be compressed to “soft-label gain gating over frozen memory injections,” which is too close to the audit’s FocusMem + OGLS-SD concern.

Concrete fix: sharpen the claim to one sentence: optimize the executed heterogeneous memory intervention via response-surface distillation. Then include one matched baseline that removes the surface structure but keeps soft distillation (an OGLS-style positive-vs-negative branch distillation baseline), and one matched baseline that removes through-policy training but keeps the same `g_theta` capacity (scalar gain / best-arm supervision). If MOSAIC beats both, the novelty survives.

Priority: Highest

Feasibility — 6/10  
Weakness: the method depends on off-grid smoothness that is explicitly not established. The new diagnostic says adjacent gains often preserve action family, but exact success can still be isolated to one gain point.

Concrete fix: pre-register off-grid smoothness as a hard go/no-go diagnostic before the fresh primary evaluation. If it fails, state clearly that the fallback is a narrower variant with a narrower claim, not the same main method.

Priority: High

Venue Readiness — 6/10  
Weakness: enough to implement, not yet enough to preempt reviewer compression into nearby lines of work.

Concrete fix: demote frontier rhetoric until Claim 1/2 land. The first submission should live or die on one thing only: net-positive E/J realization on fresh episodes from this training principle.

Priority: Medium

Simplification Opportunities

1. Make Claim 3 secondary. The first paper should not need “quality/compute frontier” plus shift/backbone transfer to justify the method. First prove learned E/J realization on a fresh split.

2. Drop the margin term unless development evidence shows the mixture target specifically causes best-action dilution. Right now it reads like a patch on top of the core mechanism.

3. Make the primary target branch-supported rather than fully mixing all positive arms regardless of exact action agreement.

Modernization Opportunities

1. Add one explicit OGLS-style ablation: soft distill from successful branches without dose-surface structure. That is the cleanest modern baseline for your claimed delta.

2. Distill over canonical structured action objects, not only token top-k, if your evaluator/parser already canonicalizes action type/target/arguments. That makes the supervision better matched to GUI exact success.

3. Report latency/policy-call savings only as a deployment bonus after the core E/J realization result is established.

Drift Warning

Current draft: mostly no drift.

But drift starts immediately if you:
- turn fallback into nearest-lattice search or branch reranking,
- add a separate gain/outcome predictor and make that the real decision object,
- or broaden the framing back to generic “memory control/trust.”

The defensible paper is narrower: compile fixed heterogeneous memory interventions into one executable intervention using paired controlled outcomes.

Verdict: REVISE

If I were advising the next round, I would keep the anchor, keep the single-mechanism discipline, and tighten exactly one thing: make the supervision clearly branch-supported enough that the paper is about intervention compilation, not pseudo-logit averaging. That is the line between a real method and a reviewer saying “this is just a softer gain gate.”

</details>
