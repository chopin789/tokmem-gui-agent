# Research Proposal: MOSAIC — Compiling Counterfactual Memory Response Surfaces into GUI Policies

## Problem Anchor

- **Bottom-line problem:** Build an ICLR-level GUI-agent method that exploits
  complementary procedural and episodic memory while preventing either source
  from corrupting the current action.
- **Must-solve bottleneck:** Controlled interventions prove that E and J contain
  utility unavailable to P, but the current pre-execution classifier cannot
  learn those rare beneficial switches; it improves only by rejecting P for 0.
- **Non-goals:** Do not invent another memory encoder, replace the frozen GUI
  policy, turn the work into a verifier/reranker paper, or tune more thresholds
  on the exhausted 2,000-state evaluation cache.
- **Constraints:** Preserve the two legacy workspaces; reuse Qwen3-VL-4B,
  Bank-12 P, CoMEM-style E, the existing normalized injection interface, and
  cached controlled branches. Add at most two trainable components. Treat the
  old 2,000 states as development data and use a fresh locked partition for any
  new primary result.
- **Success condition:** On a fresh episode-disjoint partition, one learned
  intervention must outperform fixed P and the stopped CUMA router, make E/J
  cases net positive rather than merely abstaining to 0, retain lower harmful
  transfer, and do so without online lattice search.

## Technical Gap

The 2,000-state result separates existence from realization. E adds 55 exact
successes over `{0,P}`, and state-conditioned J adds another 36 over
`{0,P,E}`; fixed `(1,1)` is far weaker than J*. Yet a source classifier trained
from best-arm or ordinal labels maps almost every state to P. This is not an
oracle sparsity problem: it is a supervision-compression problem. The current
learner collapses an entire controlled response surface into a rare source
decision before the frozen policy is allowed to express the candidate effect.

Two routes are plausible:

- **Route A — source-specific uplift heads:** rebalance full-information arm
  labels and estimate `E-P` and `J-P` effects directly. This is minimal, but it
  remains a contextual-treatment classifier, preserves the failed
  pre-execution interface, and has weak novelty relative to utility routing and
  heterogeneous-treatment-effect estimation.
- **Route B — response-surface compilation:** retain all intervention doses and
  their policy distributions, then train a continuous input-side memory dose
  policy through the frozen GUI model. This replaces rare winner prediction by
  dense token-level distillation and compiles offline counterfactual search into
  one executable intervention.

MOSAIC chooses Route B. This also avoids becoming a generic action verifier:
[Best-of-Q](https://arxiv.org/abs/2601.22701) and
[V-Droid](https://arxiv.org/abs/2503.15937) already establish candidate-action
reranking. MOSAIC performs no online candidate ranking. Its decision object is
the continuous memory treatment applied before a single frozen-policy call.

## Method Thesis

- **One-sentence thesis:** A frozen GUI policy can realize heterogeneous memory
  complementarity when the full outcome-ranked memory-dose response surface is
  distilled into one continuous input-side intervention, rather than compressed
  into sparse best-source labels.
- **Why this is the smallest adequate intervention:** P, E, the policy, and the
  injection operator remain frozen; a single dose network replaces the source
  router, utility heads, gain head, synergy head, and post-hoc selector.
- **Why this route is timely:** Outcome-guided logit steering has recently shown
  that successful and failed policy traces can create dense distillation
  targets, but existing work such as
  [OGLS-SD](https://arxiv.org/abs/2605.12400) updates reasoning policies. MOSAIC
  instead distills within-state controlled memory effects into a continuous
  prefix intervention while leaving the multimodal action policy unchanged.

## Contribution Focus

- **Dominant contribution:** counterfactual memory response-surface
  distillation—a training principle that converts all controlled memory-dose
  branches into a dense target for a single executable memory intervention.
- **Supporting contribution:** exact-zero hard-concrete dose gates unify no
  memory, either atomic source, and joint composition in one square
  `[0,1]^2`, eliminating separate source identities at inference.
- **Explicit non-contributions:** no new procedural learner, episodic encoder,
  retriever, GUI backbone, generic verifier, Q-function, online tree search, or
  causal claim beyond the frozen materialized intervention environment.

## Proposed Method

### Complexity Budget

- **Frozen/reused:** Qwen3-VL-4B policy, Bank-12 P tokens, CoMEM E tokens,
  retrieval index, layer normalization and RMS calibration, GUI evaluator.
- **New trainable component:** one state-conditioned dose network `g_theta`
  with two hard-concrete gates and two continuous magnitudes.
- **Intentionally removed:** four-way utility classification, pairwise source
  heads, a separate J representation, synergy prediction, scalar calibration,
  and online action reranking.

### System Overview

```text
offline only
state x + frozen P/E
  -> materialize dose grid A under frozen policy
  -> cache branch outcomes O_a and top-k action-token distributions p_a
  -> build outcome-ranked response-surface target p*_x

training
x, P, E -> dose network g_theta -> (a_P, a_E)
        -> one differentiable frozen-policy call at M(a_P,a_E)
        -> match p*_x; preserve null when no arm helps

inference
x, P, E -> g_theta -> M(a_P,a_E) -> one frozen-policy action
```

### Unified Memory-Dose Surface

Use the versioned injection

```text
M(a_P,a_E) = [a_P gamma_P (LN(P)+t_P) ;
              a_E gamma_E (LN(E)+t_E)],   a_P,a_E in [0,1].
```

The corners and axes have exact semantics:

```text
(0,0)=0, (1,0)=P, (0,1)=E, interior points=J.
```

The offline design is

```text
A = {0, .25, .5, 1} x {0, .25, .5, 1}.
```

The existing cache already covers 12 of 16 points; four partial single-source
axis points complete the surface. For every arm, cache the lexicographic outcome
`O_a` and a sparse top-k policy distribution at structured action tokens under
teacher forcing. This adds dense policy-response information without changing
the evaluator or claiming that logits themselves are utility.

Development-only diagnostics justify testing, but do not assume, local
smoothness. Across adjacent points of the existing 3x3 interior grid, parsed
actions agree on action family 91.3% of the time and on the exact structured
action 63.6% of the time. The risk is real: 15 of the 36 J-only exact-success
states succeed at only one of nine gain points. MOSAIC therefore treats logit
surface smoothness as a falsifiable assumption and does not infer it from the
binary-success surface.

### Outcome-Ranked Surface Target

For each state, compare every arm to every other arm with the frozen
lexicographic evaluator. Define the normalized within-state dominance score

```text
d_a = 1/(|A|-1) sum_b [1(O_a > O_b) - 1(O_a < O_b)].
```

If no arm beats null, set the target distribution exactly to the null branch:

```text
p*_t = p_0,t.
```

Otherwise form outcome weights only over arms that beat null,

```text
w_a = exp(beta d_a) / sum_{b: O_b>O_0} exp(beta d_b),
p*_t(v) = sum_a w_a p_a,t(v).
```

The target is a supported mixture of distributions actually produced by the
same frozen policy. Unlike an argmax gain label, every beneficial branch shapes
the target, ties remain ties, and failed branches cannot dominate because of
semantic similarity or source frequency. A temperature sweep is fixed on the
development partition before the new evaluation partition is generated.

### Dose Network and Exact Null

`g_theta` receives the frozen state representation plus pooled P/E summaries
and outputs gate probabilities `q_P,q_E` and magnitudes `r_P,r_E`. During
training, hard-concrete samples provide exact zeros with straight-through
gradients; at inference,

```text
a_s = 1[q_s >= 0.5] sigmoid(r_s),  s in {P,E}.
```

Thus the same network represents abstention, atomic P, atomic E, and J without
predicting a rare discrete source label. The policy's existing nonlinear
attention supplies P/E interaction; MOSAIC adds no learned fusion block.

### Training Objective

Run the frozen policy once at the predicted continuous dose and minimize

```text
L_surface = sum_t KL(stopgrad(p*_t) || p_pi(.|x,M(a_theta),y_<t)).
```

For null-optimal states add

```text
L_null = sum_t KL(p_0,t || p_theta,t) + lambda_0 (a_P+a_E).
```

For states with a beneficial arm, add an outcome-weighted action-margin term
that prevents a diffuse teacher mixture from lowering the probability of the
best supported structured action:

```text
L_margin = max(0, m - log p_theta(y_best) + log p_0(y_best)).
```

The total objective is

```text
L = L_surface + 1[no arm beats 0] L_null
                + lambda_m 1[an arm beats 0] L_margin.
```

Only `g_theta` is updated. The key closure is structural: the continuous dose
receiving the distillation gradient is exactly the dose executed at inference.
There is no predicted J outcome and no nearest-lattice substitution.

### Inference Path

Retrieve E and construct P exactly as before. One dose-network pass produces
`(a_P,a_E)`, after which the frozen policy runs once with `M(a_P,a_E)`. No gold
label, outcome model, branch cache, verifier, or lattice search is present at
inference. Exact-zero gates retain a genuine no-memory action.

### Failure Modes and Diagnostics

- **Off-grid interpolation fails:** evaluate a dense held-out gain sweep on
  development states. If continuous points are unstable, quantize the two
  predicted doses to the registered grid; this changes execution resolution,
  not the training target.
- **Teacher mixture averages incompatible actions:** measure entropy and action
  family agreement among positive arms. The pre-registered fallback is the
  highest-dominance arm distribution, not a learned test-set choice.
- **Null gate collapses:** report exact gate occupancy and null-optimal false-use
  rate; tune `lambda_0` only on development episodes.
- **Policy has no successful branch:** MOSAIC cannot create capability absent
  from all interventions. Such states train null preservation and are reported
  separately rather than counted as routing failures.

### Novelty and Elegance Argument

Best-of-Q and V-Droid rerank materialized actions at inference; MOSAIC compiles
offline intervention responses into one pre-action memory dose and incurs one
policy call. FocusMem learns content/readout/trust from next-action supervision;
MOSAIC leaves memory representations fixed and supervises the injection using a
within-state dose-response surface. CMI/RUMS/FluxMem learn or compute memory
utility decisions; MOSAIC eliminates the decision-class target and distills the
policy distributions induced by all controlled treatments. OGLS-SD is the
closest objective analogy, but it steers/fine-tunes an LLM from successful and
failed reasoning trajectories rather than compiling a two-source intervention
surface into a frozen multimodal policy's input.

The paper has one mechanism: **do not learn the winning memory label; compile
the measured response surface into the memory intervention itself.**

## Claim-Driven Validation Sketch

### Claim 1 — Surface distillation realizes non-procedural headroom

- **Minimal experiment:** train on the exhausted 2,000-state development set;
  evaluate once on fresh states 2000--3999 with episode-disjoint instructions.
- **Baselines:** fixed 0/P/E, fixed `(1,1)`, stopped CUMA, matched best-arm CE,
  source-specific uplift heads, and Best-of-Q-style offline action reranking.
- **Metric:** exact success, delta versus P, E/J-attributable net successes,
  oracle regret, and harmful transfer with episode-cluster intervals.
- **Decisive evidence:** success above P with a resolved interval, while
  non-procedural decisions are net positive and explain a material fraction of
  the gain.

### Claim 2 — The response surface, not extra capacity, causes the gain

- **Minimal experiment:** same dose network trained with (i) winner gain CE,
  (ii) best-branch token imitation, (iii) MOSAIC surface targets, plus MOSAIC
  without exact null and MOSAIC using only the four corners.
- **Metric:** success, null false-use, dose calibration, J recovery, and regret
  on strict-synergy states.
- **Decisive evidence:** the full surface beats both winner labels and
  best-branch imitation; removing axes/interior points specifically loses E/J
  recovery rather than merely changing coverage.

### Claim 3 — Offline compilation improves the quality/compute frontier

- **Minimal experiment:** compare one-call MOSAIC with online Best-of-Q and the
  12-branch oracle-search upper bound on one shifted GUI benchmark or a second
  frozen backbone.
- **Metric:** task/step success versus policy calls, latency, and transfer gap.
- **Decisive evidence:** MOSAIC retains most reranking gain with one policy call
  and preserves positive E/J contribution under the registered shift.

## Experiment Handoff Inputs

- **Must-prove claims:** dense surface supervision fixes source realization;
  exact-null behavior retains safety; continuous compilation reduces inference
  cost relative to branch verification.
- **Must-run ablations:** full surface versus corners, surface mixture versus
  best branch, hard-concrete null versus always-on, and end-to-end frozen-policy
  gradient versus gain-label prediction.
- **Critical datasets/metrics:** old 2,000 as development only; fresh locked
  AndroidControl partition; one shifted benchmark/backbone; exact success,
  source-attributable net gain, harm, oracle regret, latency.
- **Highest-risk assumptions:** useful branch distributions contain a stable
  transferable residual; the frozen policy is sufficiently smooth between
  dose-grid points; 2,000 development states are enough for the small dose
  network.

## Compute & Timeline Estimate

- Complete four missing axis branches and regenerate top-k action-token logits:
  roughly 120--220 H100-hours, parallelizable and cacheable.
- Train three MOSAIC seeds and the minimal target ablations: roughly 30--60
  H100-hours because only the dose network receives gradients.
- Generate one fresh 2,000-state locked surface and primary evaluation: roughly
  120--220 H100-hours.
- Expected implementation-to-primary-result time: 4--7 days with eight H100s,
  excluding shifted long-horizon evaluation.
