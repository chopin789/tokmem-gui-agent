# Round 1 Method Review

## Parsed scores

| Dimension | Score |
|---|---:|
| Problem Fidelity | 9.0 |
| Method Specificity | 6.5 |
| Contribution Quality | 8.0 |
| Frontier Leverage | 8.0 |
| Feasibility | 7.5 |
| Validation Focus | 8.0 |
| Venue Readiness | 6.0 |
| **Weighted overall** | **7.6** |

**Verdict:** REVISE

## Parsed action items

1. Make factor candidates first-class structured objects that expose operation
   donor, target donor, legality, canonical action, and both donor embeddings to
   the same shared verifier.
2. Define deterministic canonicalization, masking, and deduplication.
3. Run episode-disjoint Mind2Web OOF and measure unique-rescue recovery plus
   collateral harm.
4. Keep factor closure in the dominant contribution; current oracle evidence
   does not justify demotion.
5. Keep closure fixed to six ordered atomic pairs and keep CEV secondary.

<details>
<summary>Full raw review</summary>

OVERALL: 7.6/10  
VERDICT: REVISE

Scores:

- Problem Fidelity: 9.0/10
- Method Specificity: 6.5/10
- Contribution Quality: 8.0/10
- Frontier Leverage: 8.0/10
- Feasibility: 7.5/10
- Validation Focus: 8.0/10
- Venue Readiness: 6.0/10

This is a strong direction and, importantly, it stays anchored on the right
failure mode: verifier quality is not the limiting factor once the correct
action is absent from the bank or split across proposals. The proposal does not
drift into extra memory machinery, extra routing heads, or backbone retraining.
That is exactly the right instinct. Route B is also the right bet:
primitive-only closure is useful but too platform-specific to carry a method
paper by itself, while typed factor closure is the piece that turns this into a
more general support-completion story.

The best part of the proposal is that it is genuinely mechanism-first. “Close
the action bank under a small typed operator, then let one shared verifier
choose” is compact, easy to explain, and naturally compatible with
inference-time scaling. The CEV gate is also well positioned as a subordinate
compute-control mechanism rather than a second main idea. In other words, the
paper has a plausible single spine.

My main concern is not the high-level idea; it is the interface between factor
closure and the verifier. Right now the proposal clearly defines how new
candidates are generated, but it does not yet fully specify how synthetic
recombined candidates are represented so that the verifier can actually rank
them correctly. For primitive closure this is easy. For factor closure it is
the whole game. A recombined action has two parents: an operation/value donor
and a target donor. If the verifier only sees a generic action parse plus one
proposal embedding, the synthetic candidates will be OOD relative to normal
generated proposals, and the 27 oracle rescues may not convert into realized
gains. The current writeup hints at factor-pair identity, but that is not yet
enough of an implementation contract.

The second concern is scope discipline. The proposal is strongest when factor
closure is framed as a small, typed, deterministic operator over a very limited
candidate family: six ordered atomic pairs plus fixed legal primitives. It gets
weaker if it starts sounding like broad recombinatorial search or a
cross-platform universal closure engine. The sentence suggesting extension to
mobile TYPE/TAP is fine as future compatibility, but it should not become a
claimed pillar unless directly audited. The evidence today is: primitive
closure has realized mobile gains; factor closure has web oracle headroom. That
is enough to keep factor closure central, but not enough to oversell
universality.

I also think the proposal is correct to keep one shared verifier rather than
branching into per-source or per-candidate-type heads. A second selector for
closure would dilute the paper badly. If factor closure works, it will be
because the synthetic candidates are encoded properly within one shared
scorer, not because the system grew another expert.

On validation, the plan is mostly sharp. The right experiments are present,
and the ablations are targeted. What is still missing is one diagnostic that
directly measures whether the method converts factor-support headroom into
realized selection gain: among states where factor closure uniquely introduces
a successful candidate, how often does the verifier actually surface it at
rank 1, and what collateral harm does closure introduce on states already
solvable by the generated bank? That diagnostic is more important than adding
more benchmarks.

### Weaknesses for scores below 7

**Method Specificity — 6.5/10**

- Weakness: The closure generator is specific, but the verifier interface for
  synthetic factor candidates is still underspecified. It is not yet clear
  exactly what embedding is used for a recombined candidate, how both donor
  proposals enter, how legality masks are encoded, and how
  dedup/canonicalization works across generated and closed candidates.
- Concrete fix: Make factor candidates first-class structured objects with
  explicit fields for op/value donor, target donor, legality mask, parsed action
  schema, and canonicalized target grounding. Feed both donor proposal
  embeddings separately to the verifier, along with factor-pair identity,
  instead of pretending the recombined candidate is just another atomic
  proposal.
- Priority: High

**Venue Readiness — 6.0/10**

- Weakness: The headline is slightly ahead of the direct realized evidence.
  Primitive closure already has realized gains; factor closure currently has
  oracle uplift but not yet demonstrated realized gains under the shared
  verifier.
- Concrete fix: Before locking the paper narrative, run the episode-disjoint
  Mind2Web closed-bank selection result and report oracle-to-realized conversion,
  plus closure-induced harm on already-solvable states. Keep CEV clearly
  secondary until that result lands.
- Priority: High

### Simplification Opportunities

- Keep closure fixed and tiny: fixed legal primitives plus exactly six ordered
  atomic factor pairs.
- Do not broaden factor closure into larger multi-hop or higher-arity
  recombination.
- Keep Candidate-Prior Transport explicitly as a safeguard, not a contribution.
- If needed, keep CEV as a secondary section; the closure mechanism should
  remain the center of gravity.

### Modernization Opportunities

- Make the factor candidate representation donor-aware rather than
  proposal-agnostic; this is the cleanest way to modernize the method without
  bloating it.
- Add closure-aware hard negatives during verifier training so the scorer
  learns to separate plausible recombinations from seductive but illegal or
  semantically wrong ones.
- Lean harder into the structured inference-time scaling framing with
  accuracy-versus-drafts curves and zero-decode rescue accounting.

### Drift Warning

- The biggest drift risk is turning this from “one typed support-closure
  mechanism with one verifier” into “closure + gate + shift prior + special
  cases.” Keep the paper’s identity on typed action closure.
- A second drift risk is overselling mobile factor closure before it is directly
  audited. Use current evidence precisely.

### Single highest-risk empirical assumption

That a shared verifier can reliably rank synthetic factor-closure candidates
above plausible but wrong generated candidates often enough to convert the 27
Mind2Web oracle rescues into realized step-success gains.

### Strict recommendation on factor closure

Keep factor closure in the dominant contribution.

Reason: based on current evidence, there is direct measured support headroom on
the web, no contradictory evidence against realized utility, and only a
six-candidate deterministic overhead. Demoting it now would collapse the method
back toward a mobile-specific primitive patch and lose the strongest
nontrivial novelty. The right move is not to demote it, but to make its interface
to the verifier much more explicit and then verify oracle-to-realized
conversion.

### Remaining action items

- Specify the exact structured representation for recombined candidates,
  including both donor embeddings and legality masks.
- Define benchmark-specific parsing/canonicalization rules and dedup semantics.
- Run the full episode-disjoint Mind2Web realized-gain test for factor-only and
  full closure.
- Report oracle-to-realized conversion and non-closure harm rates.
- Keep CEV subordinate and verify it improves the compute frontier without
  becoming the paper’s second main story.
- Avoid expanding closure beyond the fixed tiny schema unless direct evidence
  forces it.

</details>
