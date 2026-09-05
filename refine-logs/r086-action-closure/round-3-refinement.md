# Round 3 Refinement: VERA-v5 — Grammar-Closed Counterfactual Verification

## Problem Anchor

- **Objective:** build an ICLR-level method that improves frozen GUI policies on
  simulator-free benchmarks without retraining the policy backbone.
- **Measured bottleneck:** memory interventions produce complementary drafts,
  but the generated bank omits simple legal actions; a verifier cannot recover
  an action outside its support.
- **Method response:** close the bank under a finite action grammar, verify
  generated and zero-decoding legal candidates jointly, and predict when the
  expensive joint-memory drafts are worth generating.
- **Non-goals:** no theorem, simulator, policy finetuning, new retriever,
  literature-collision search, or post-hoc benchmark-specific selector stack.

## Latest reviewer feedback and resolution

Round 3 scored the proposal `8.4/10` and judged it method-level, with one
explicit condition: FAV could enter the headline only if the unchanged raw
product passed frozen Cross-Website. It also prohibited rescuing a weak fresh
result with bias, thresholds, pair exceptions, risk ceilings, or target
calibration.

That exact gate is now complete. On all 1,019 Cross-Website states, FAV factor
closure changes matched success by `-1/+1/-1` across seeds. The seed-averaged
effect is `-0.03 pp`, with pooled episode-clustered interval
`[-1.14,+1.14] pp`; the registered decision is FAIL. The formula was not
modified. FAV therefore leaves the positive headline and becomes a controlled
boundary study.

The same test preserves two important positive facts. Factor closure adds 28
unique oracle successes, so support fragmentation transfers. Separately, the
ordinary holistic 12-bank verifier trained only on Cross-Task transfers to
Cross-Website at `+3.93 pp` over the strongest fixed candidate, with every
seed-wise interval positive. The main VERA verification premise therefore
survives the fresh split; the raw-product factor interface does not.

## Final Method Thesis

**A frozen GUI policy should not be verified over its raw memory-conditioned
drafts alone: close the candidate support under the environment's finite legal
action grammar, jointly verify generated and closure candidates, and allocate
expensive joint-memory drafts only when their counterfactual expansion value is
high.**

The causal chain is:

```text
memory interventions -> complementary generated drafts
                     -> missing legal support
                     -> parameter-free grammar closure
                     -> shared candidate verification
                     -> value-based allocation of expensive drafts
```

## Method

### 1. Counterfactual candidate bank

For state `x`, a frozen VLM produces atomic drafts under null, procedural, and
episodic memory: `{A0, AP, AE}`. Nine fixed procedural/episodic gain pairs form
the optional joint set `J(x)`. These interventions expose complementary policy
behaviors without updating the backbone.

### 2. Finite legal grammar closure

The cheap bank is closed under ten zero-decoding mobile primitives:

```text
HOME, RECENT, BACK, COMPLETE, INCOMPLETE, WAIT,
SCROLL_UP, SCROLL_DOWN, SCROLL_LEFT, SCROLL_RIGHT.
```

Candidates are fixed before labels, canonicalized, deduplicated, and masked by
benchmark legality. Closure changes support but requires no VLM generation and
adds no learned expert.

### 3. Shared candidate verification

One candidate-conditioned verifier scores every generated and grammar-derived
candidate using state context, proposal semantics, action syntax, visual
evidence, and UI geometry. Outcome-selected joint teachers are never collapsed
into an oracle candidate. Selection is a single argmax over the candidates that
were actually instantiated.

The load-bearing comparison is closure-aware versus generated-only verification
with the same features, model family, training split, and seed. This isolates
support completion from general verifier quality.

### 4. Counterfactual Expansion Value

Closure candidates are always available at zero decoding cost. CEV uses only
the cheap bank to predict whether the nine expensive joint-memory drafts contain
a success unavailable to the cheap oracle. A calibration-fold 75% quantile
makes independent per-state expansion decisions. CEV controls compute; it does
not define closure or candidate scores.

## Positive evidence package

### Matched closure realization

| Benchmark | States | Generated verifier | Grammar-closed verifier | Closure gain |
|---|---:|---:|---:|---:|
| GUI-Odyssey | 3,635 | 45.15% | 49.24% | +4.09 pp |
| AndroidControl High | 7,708 | 50.38% | 52.56% | +2.18 pp |
| MobiBench extra | 2,387 | 43.45% | 50.82% | +7.37 pp |

All nine benchmark/seed paired episode-clustered intervals are positive.
Closure raises candidate support from `54.83%` to `75.08%` on Odyssey, from
`55.10%` to `70.77%` on full AC-High, and from `54.00%` to `67.36%` on the
disjoint Mobi block.

### Accuracy/compute realization

At the frozen 75% CEV point, mean success is `49.31%` on Odyssey, `52.56%` on
AC-High, and `50.66%` on Mobi extra. It uses approximately
`9.82/9.79/9.71` model drafts per state, reducing drafts by 18--19% while
remaining statistically tied with full compute. CEV improves the cheap closed
bank in all nine seed runs.

### Fresh web validation of the verifier backbone

On Cross-Website, a holistic 12-bank verifier trained only on Cross-Task reaches
`16.39%` versus strongest fixed `0=12.46%`, a `+3.93 pp` mean gain with every
seed-wise interval positive. Full-bank selection is also positive over
atomic-restricted selection in all seeds (`+0.33 pp` mean), although those
mechanism-specific intervals cross zero.

This web result is not used to claim mobile grammar closure. It establishes that
the shared candidate-verification principle transfers beyond the mobile action
grammar.

## Factor-closure boundary study

Web action factorization supplies a deliberately hard stress test. Six fixed
operation/value-to-target bindings add 27 unique oracle successes on Cross-Task
and 28 on Cross-Website. FAV realizes `+7/+7/+5` successes on Cross-Task, but
the unchanged source-trained rule is `-1/+1/-1` on Cross-Website. It recovers
18/28 fresh support holes per seed, while collateral switches exactly cancel
the rescues.

The paper uses this as a causal boundary:

- deterministic support closure can expose real actions under shift;
- support headroom does not guarantee that a composition rule is shift-stable;
- the validated grammar-closure method succeeds because its shared verifier is
  trained and evaluated on legal candidates in the target benchmark protocol;
- FAV is reported transparently and excluded from the positive contribution
  list.

No target repair, Cross-Domain rescue run, or revised factor scorer is proposed.

## Contribution focus

1. **Grammar-closed counterfactual verification:** a parameter-free support
   completion operator integrated with one shared verifier for frozen GUI
   policies.
2. **Support-first diagnosis:** direct measurement and realization of candidate
   support holes across three mobile benchmarks, plus a web boundary study that
   separates support creation from selection reliability.
3. **Compute-aware closure deployment:** CEV allocates only expensive joint
   drafts while legal closure remains always available at zero decoding cost.
4. **Broad simulator-free evidence:** three mobile benchmarks with nine positive
   seed-wise intervals and a source-only Cross-Website replication of the
   candidate-verification backbone.

The memory encoders, frozen VLM, retrieval system, feature encoder, and benchmark
evaluators are infrastructure rather than claimed contributions.

## Required paper comparisons

- strongest fixed candidate;
- generated atomic bank and generated full bank;
- generated-only versus grammar-closed shared verification;
- cheap closed bank, CEV-allocated bank, and full-compute closed bank;
- random, uniform-J, uncertainty, difficulty, and oracle expansion frontiers;
- support oracle, realized selection, benefit/harm, and decoding cost;
- web holistic verifier, FAV generated-only, FAV closure, and both oracles as a
  bounded analysis rather than headline evidence.

## Failure boundaries

- FAV is not promoted and will not be tuned on Cross-Website.
- Universal source-only transfer is not claimed; the earlier Mobi transfer
  failure remains an explicit boundary.
- CEV is a cost controller, not a universal pointwise winner over every
  allocation heuristic.
- The paper is offline and simulator-free; online rollout claims are excluded.
- Official corrected GUI-Odyssey reconstruction may add a replication, but the
  existing three-benchmark v5 conclusion does not depend on its completion.

## Complexity budget

- one frozen policy and existing memory interventions;
- one finite ten-action closure grammar;
- one shared candidate verifier;
- one secondary CEV expansion head;
- zero additional decodes for closure candidates;
- no theorem, target-specific expert, factor selector, or nested repair stack.

## Cumulative review history

| Round | Overall | Verdict | Main issue |
|---:|---:|---|---|
| 1 | 7.6 | REVISE | direct factor realization failed |
| 2 | 7.5 | REVISE | FAV lacked replicated and fresh evidence |
| 3 | 8.4 | REVISE | frozen Cross-Website gate required |

The Round 3 empirical request is now fully resolved. Its result removes the
unsupported FAV headline while leaving a simpler, strongly replicated method
proposal centered on grammar-closed verification and compute-aware expansion.

## Immediate handoff

1. Freeze R087 as the final FAV boundary; no additional selector work.
2. Keep R085/VERA-v5 as the paper method and use R087 in analysis/limitations.
3. Continue the already-running corrected official Odyssey reconstruction
   without changing the v5 protocol.
4. Build the paper outline around the support bottleneck, grammar closure,
   shared verification, and CEV accuracy/compute frontier.
