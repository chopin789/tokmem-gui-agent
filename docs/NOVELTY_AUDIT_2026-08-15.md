# CUMA Novelty Audit — 2026-08-15

## Proposed method

CUMA freezes a GUI policy and heterogeneous procedural/episodic memory sources,
caches controlled outcomes for `{0,P,E}` and a positive-gain joint lattice,
then distills paired ordinal utility, null-relative harm, and joint gains into a
gold-free action-time controller with explicit non-use.

## Overall assessment

- **Score:** 6.1/10
- **Recommendation:** **PROCEED WITH CAUTION**
- **Abandon:** the broad claim that CUMA is the first learned GUI memory
  controller, or that utility-aware memory selection itself is new.
- **Retain:** the narrow claim that CUMA distills correctness-scored controlled
  outcomes over representation-heterogeneous GUI memory interventions into a
  null-aware controller with an executable learned joint intervention.
- **Decisive unresolved condition:** `J` must show reproducible exact-success
  complementarity beyond `max(0,P,E)` on genuinely new states. Without this,
  the remaining contribution is too close to a combination of existing
  utility routing, abstention, and GUI memory control.

## Core claims

| Claim | Novelty | Closest work | Remaining defensible delta |
|---|---|---|---|
| Utility should be measured by policy effect rather than retrieval relevance | Low | [CMI](https://arxiv.org/abs/2605.17641), [CICL](https://arxiv.org/abs/2606.08151), [RUMS](https://arxiv.org/abs/2604.14473) | Correctness-scored frozen-GUI action interventions, not the general principle. |
| Offline utility supervision can train a deployable memory selector with non-use | Low–medium | [RUMS](https://arxiv.org/abs/2604.14473), [FluxMem](https://arxiv.org/abs/2602.14038), [Mem-pi](https://arxiv.org/abs/2605.21463), [Counterfactual Search Routing](https://arxiv.org/abs/2607.05752) | Paired ordinal multi-arm outcomes, harmful/neutral/helpful calibration, and representation-heterogeneous action sources. |
| Frozen GUI agents benefit from learned memory control/trust | Low | [MementoGUI](https://arxiv.org/abs/2605.18652), [FocusMem](https://arxiv.org/abs/2608.04530), [Mem-W](https://arxiv.org/abs/2605.09317) | CUMA must not claim memory control itself; it must demonstrate a different supervision and decision object. |
| `{0,P,E,J}` action arbitration from paired controlled outcomes | Medium | [Best-of-Q](https://arxiv.org/abs/2601.22701), [FluxMem](https://arxiv.org/abs/2602.14038), [RSCB-MC](https://arxiv.org/abs/2604.27283) | No verified prior was found that trains directly on paired outcomes over this heterogeneous GUI intervention set. |
| Positive-gain joint teacher with predicted-gain same-object execution | Medium–high | No direct exact match found | This is the strongest novelty anchor, provided the lattice is empirically necessary and not merely bespoke tuning. |

## Closest prior work

| Paper | Year | Overlap | Key difference from CUMA |
|---|---:|---|---|
| [RUMS](https://arxiv.org/abs/2604.14473) | 2026 | Offline utility labels, lightweight deployment classifier, thresholded empty set | Predictive-entropy personalization over text items; no correctness-grounded GUI action effects or learned joint composition. |
| [FluxMem](https://arxiv.org/abs/2602.14038) | 2026 | Offline downstream-quality evaluation of complementary memory structures, followed by an MLP best-choice classifier | Scalar winner-class targets and fixed structures; no paired ordinal null-relative harm or continuous joint source. |
| [CMI](https://arxiv.org/abs/2605.17641) | 2026 | No/with/perturbed-memory interventions, improvement over no memory, harmful-memory rejection | Online task scoring and annotated text memories; no learned gold-free heterogeneous action controller. |
| [CICL](https://arxiv.org/abs/2606.08151) | 2026 | Action shift, outcome uplift, necessity, and negative-transfer risk | Judge/heuristic evidence-card ranking rather than controlled-outcome distillation and executable source composition. |
| [MementoGUI](https://arxiv.org/abs/2605.18652) | 2026 | Frozen GUI backbone with learned working/episodic selection, compression, and retrieval | Controls the memory lifecycle; does not use exhaustive paired source outcomes as the decision target. |
| [FocusMem](https://arxiv.org/abs/2608.04530) | 2026 | Frozen-policy state-conditioned readout and trust gating against harmful latent memory | Block-level latent trust, not source-level paired potential outcomes and joint gain distillation. |
| [Best-of-Q](https://arxiv.org/abs/2601.22701) | 2026 | Frozen proposer and offline value reranking of candidates | Candidates are sampled proposals, not controlled memory treatment arms with explicit composition. |
| [Mem-pi](https://arxiv.org/abs/2605.21463) | 2026 | Paired memory-use/abstain behavior | Generates memory; does not arbitrate fixed procedural/episodic representations or their joint latent intervention. |
| [Counterfactual Search Routing](https://arxiv.org/abs/2607.05752) | 2026 | Paired no-search/forced-search outcome supervision | Binary tool intervention rather than heterogeneous memory arms and interaction. |

## Verified facts versus inference

Verified from accessible paper abstracts/method sections:

- RUMS generates offline utility labels from response entropy, trains
  lightweight classifiers, and uses a held-out threshold to select an empty
  subset.
- FluxMem evaluates every candidate memory structure with downstream response
  and utilization reward, then trains a cross-entropy structure selector.
- CMI explicitly computes improvement over a no-memory response under
  controlled memory conditions, but its experimental loop uses task scoring and
  annotated harmful-memory roles.
- CICL defines conceptual action shift, outcome uplift, necessity, and negative
  transfer, estimated by judges/proxies rather than identified randomized
  effects.
- MementoGUI, FocusMem, and Mem-W already occupy broad frozen-GUI memory-control
  territory.

Inference from the combined landscape:

- Reviewers are likely to describe a broad CUMA pitch as “FocusMem/MementoGUI
  plus Best-of-Q or search routing.”
- Pairwise ranking, null abstention, or the relevance–utility slogan alone will
  not carry an ICLR method claim.
- The paper remains defensible only if heterogeneous intervention effects and
  learned joint composition produce a result that fixed fusion, trust gating,
  best-class CE, and action reranking cannot recover.

## Required positioning and experiments

1. Call the data **paired controlled intervention outcomes**; reserve causal
   claims for statements actually identified by the frozen executor.
2. Use RUMS/FluxMem-style best-choice classification, trust gating, semantic
   routing, and Best-of-Q-style action reranking as direct matched baselines.
3. Show a relevance–utility divergence table, but frame it as an empirical GUI
   finding rather than a new general principle.
4. Make `J` earn its place: report incremental exact successes, strict synergy,
   fixed `(1,1)` failure, gain calibration, and a no-lattice ablation.
5. Add backbone transfer if feasible; policy-to-policy transfer would separate
   CUMA from a benchmark-specific reranker.

## Stop rule

This audit alone does not justify abandonment. It does change the empirical stop
rule: if the held-out 500-state extension shows no meaningful joint increment or
strict synergy, the remaining novelty is too weak for the intended ICLR method
paper and the current direction should be declared seriously below expectation.
