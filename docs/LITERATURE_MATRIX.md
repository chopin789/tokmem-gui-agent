# Closest Work and Novelty Boundary

Snapshot date: 2026-08-14.

| Work | Mechanism | Closest overlap | CUMA boundary |
|---|---|---|---|
| [CMI](https://arxiv.org/abs/2605.17641) | Runs no/with/perturbed-memory responses and scores candidates by improvement over no memory | Directly establishes that causal usefulness, not similarity alone, should govern memory selection | CMI evaluates individual text memories online with task scoring and annotated harmful-memory signals; CUMA distills gold-free action-time arbitration over heterogeneous materialized sources and a learned joint intervention. The general relevance–utility thesis is prior art and is not claimed as novel. |
| [FluxMem](https://arxiv.org/abs/2602.14038) | Evaluates linear/graph/hierarchical memory structures offline, labels the best by a scalar response/memory reward, and trains an MLP classifier | Offline downstream-quality supervision for choosing among complementary memory mechanisms | CUMA uses paired ordinal potential outcomes rather than winner-class CE, includes an explicit null/harmful decision, arbitrates source-conditioned GUI action drafts, and learns continuous joint composition. FluxMem is the decisive best-source-classification baseline family. |
| [RUMS](https://arxiv.org/abs/2604.14473) | Uses offline entropy-reduction utility to label user-memory subsets, then trains lightweight classifiers with a thresholded empty-set option | Utility-distilled deployment, selection beyond query similarity, and abstention | RUMS is the closest supervision-pattern prior, but targets personalization with predictive entropy and independent/static text items; it does not use correctness-grounded paired GUI action outcomes, representation-heterogeneous source conflict, risk-calibrated harmful labels, or learned P/E composition. |
| [CICL](https://arxiv.org/abs/2606.08151) | Judge/ranker estimates action shift, uplift, necessity, and negative-transfer risk for retrieved evidence cards | Decision-aware evidence selection and explicit negative-transfer language | CICL ranks/compresses text evidence for tool/coding agents and does not learn a single no-gold controller from exhaustive source interventions or define a same-object joint memory action. |
| [Best-of-Q](https://arxiv.org/abs/2601.22701) | Frozen VLM proposer plus offline-trained value selector for inference-time candidate reranking | The closest non-memory analogy to policy-draft arbitration | CUMA's candidates are controlled memory interventions of one frozen policy, its targets are paired null-relative outcomes, and `J` is a learned executable composition rather than another sampled proposal. |
| [Mem-pi](https://arxiv.org/abs/2605.21463) | Paired generate/abstain rollouts learn when and what memory to generate | Memory non-use and paired intervention-style supervision | CUMA arbitrates fixed heterogeneous representation sources and distills a joint gain surface for GUI actions rather than deciding whether/what text memory to generate. |
| [Counterfactual Search Routing](https://arxiv.org/abs/2607.05752) | Paired no-tool and forced-search outcomes supervise tool routing | The closest general template for intervention benefit relative to null | CUMA studies multiple memory treatment arms and their composition under a frozen multimodal action policy; the search-routing template means paired null intervention is not independently novel. |
| [RSCB-MC](https://arxiv.org/abs/2604.27283) | Routes among no-memory, retrieval modes, abstain, and feedback | Explicit null/abstention-aware memory control | CUMA's remaining delta is outcome-supervised heterogeneous action utility and same-object joint composition, not the existence of a no-memory action. |
| [CoMEM](https://arxiv.org/abs/2510.09038) | Retrieved trajectories compressed into continuous prefix tokens | Episodic branch | CUMA treats CoMEM as a candidate source and learns source utility; continuous compression is not claimed as new. |
| [Mem-W](https://arxiv.org/abs/2605.09317) | Latent experiential and working memory with self-distillation/RL | Multiple latent memory types | CUMA targets counterfactual source selection and explicit no-memory abstention under heterogeneous-source conflict. |
| [FocusMem](https://arxiv.org/abs/2608.04530) | State-conditioned readout and block trust gating | Avoiding irrelevant latent memory | FocusMem estimates latent-block trust; CUMA supervises source decisions with measured intervention utility over `{none, procedural, episodic, composition}`. |
| [HyMEM](https://arxiv.org/abs/2603.10291) | Hybrid symbolic/continuous evolving memory | Hybrid memory | CUMA's claim is causal utility arbitration, not memory representation or graph evolution. |
| [MementoGUI](https://arxiv.org/abs/2605.18652) | Learned online memory selection, compression, and retrieval | Adaptive memory control | CUMA uses paired source interventions and a risk-aware abstention target to learn whether memory changes the action beneficially. |
| [AGMem](https://arxiv.org/abs/2606.14106) | Failure-mode study of visual memory and action-grounded crops | Memory can hurt grounding | AGMem motivates the problem; CUMA supplies a heterogeneous-memory arbitration method trained on counterfactual utility. |
| [Agent Workflow Memory](https://arxiv.org/abs/2409.07429) | Induced reusable workflows | Procedural knowledge | Existing Bank-12 codes are a learned action interface; CUMA's novelty is not workflow induction. |
| [MemP](https://arxiv.org/abs/2508.06433) | Build/retrieve/update procedural scripts | Procedural memory lifecycle | CUMA operates across abstract codes and continuous episodes and predicts their action utility. |
| [ReasoningBank](https://arxiv.org/abs/2509.25140) | Distilled reusable reasoning from successful/failed experience | Experience reuse | CUMA learns intervention-specific utility rather than retrieving textual strategies. |

## Claim language to protect

Do not claim that utility-aware memory selection itself is new, and do not claim
the first continuous, hybrid, procedural, working, or gated GUI memory. The
defensible method claim is:

> CUMA turns exhaustive, correctness-scored interventions over heterogeneous
> GUI memory sources into a gold-free action-time controller: paired ordinal
> supervision ranks `{0,P,E,J}`, explicit null-relative calibration bounds
> harmful use, and a distilled gain teacher makes procedural–episodic
> composition the same object in training and execution.
