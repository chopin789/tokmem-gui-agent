# Paper Plan: Support-Closed Candidate Verification for GUI Agents

## 1. Paper identity

- **Working title:** *Close the Bank Before You Verify: Support-Closed Candidate Verification for Memory-Augmented GUI Agents*
- **Venue / format:** ICLR, anonymous submission, 9-page main-text limit.
- **Paper type:** Method and empirical analysis. The central contribution is a simple candidate-support correction with controlled verifier evaluation; adaptive compute is secondary.
- **One-sentence thesis:** Test-time candidate verification cannot recover actions absent from its proposal support, and closing a memory-augmented GUI agent's candidate bank with a small, globally fixed interface grammar produces consistent accuracy gains across three mobile-GUI benchmarks.

## 2. Claims--evidence matrix

| ID | Claim | Required evidence | Available evidence | Status / wording constraint |
|---|---|---|---|---|
| C1 | Grammar closure materially improves candidate verification. | Fresh held-out and cross-benchmark paired comparisons with identical verifier protocol. | GUI-Odyssey fresh: 43.87 to 48.53, **+4.65 pp**, conservative seed-CI envelope [3.92, 5.37]. AndroidControl-High: **+2.18 pp**, [1.75, 2.63]. MobiBench extra: **+7.37 pp**, [5.97, 8.76]. | **Primary, fully supported.** Say “consistent across the three evaluated datasets,” not “universal.” |
| C2 | The gain is not only a HOME/RECENT action-space shortcut. | Strata excluding HOME and RECENT; dataset without HOME targets; mechanism-localization boundary. | Fresh GUI-Odyssey non-HOME/RECENT: **+3.73 pp**, all seed CIs positive. OOF non-HOME/RECENT: **+4.92 pp**. MobiBench has no HOME targets and gains **+7.37 pp**. OOF grammar-applicable: **+29.10 pp**; no-grammar-target: **-0.85 pp**. | **Primary mechanism evidence.** The -0.85 pp boundary must be shown, not hidden: closure helps where support is missing and can slightly perturb ranking elsewhere. |
| C3 | The closure gain is a support effect, not merely a verifier-score effect. | Candidate oracle/support diagnostics before and after closure. | Oracle support rises from 53.42 to 70.86 on official GUI-Odyssey; 3,332 unique grammar rescues. Prior frozen cross-benchmark support diagnostics are also available. | **Diagnostic, not deployable accuracy.** Keep out of the headline table; place a compact analysis in main text and full data in appendix. |
| C4 | Conditional extra verification recovers nearly full-bank accuracy at lower draft cost. | Cheap/full/adaptive matched protocol and full allocation frontier. | GUI-Odyssey: cheap 50.47, CEV@75 51.41 at 9.74 drafts/state, full 51.54 at 12; 18.8% fewer drafts. Similar cost reductions on AndroidControl and MobiBench. | **Secondary, partially supported.** Say “near-full operating point,” never “best allocator” or “dominates”: difficulty@75 is 0.14 pp higher on GUI-Odyssey. |
| C5 | Conclusions hold under episode-disjoint prediction and multiple seeds. | Fold construction, calibration isolation, seed dispersion and episode-cluster intervals. | Five episode-disjoint folds; independent calibration; seeds 17/29/43; paired episode-cluster bootstrap envelopes. | **Protocol claim.** Do not imply independent model backbones or online task success. |

## 3. Story spine

1. **Observation:** Memory and test-time scaling create more proposals, but a verifier can only choose from the bank it receives.
2. **Failure mode:** GUI proposal banks systematically omit a small class of interface-level actions (navigation, completion, waiting, scrolling), even when those actions are easy to specify without state-dependent labels.
3. **Method:** Add a globally fixed interface grammar, deterministically deduplicate, then apply a candidate-conditioned success verifier. The intervention changes support while holding scoring machinery fixed.
4. **Main result:** This closure yields the most direct headline: +4.65 pp on fresh GUI-Odyssey, +2.18 pp on AndroidControl-High, and +7.37 pp on MobiBench.
5. **Mechanism and boundary:** Gains remain after excluding HOME/RECENT and concentrate on grammar-applicable states; the -0.85 pp no-target result honestly bounds the mechanism.
6. **Efficiency extension:** A cheap-feature gate can skip some expensive joint candidates and retain near-full accuracy, but learned allocation is not uniformly superior to simple matched policies.

## 4. Contributions stated in the introduction

1. We identify **candidate-support incompleteness** as a distinct bottleneck in test-time verification for memory-augmented GUI agents and formulate support closure as a controlled intervention before scoring.
2. We instantiate the idea with a compact, globally fixed GUI action grammar and a leakage-controlled candidate-conditioned verifier, without additional model decoding for the closure candidates.
3. We provide matched evidence on GUI-Odyssey, AndroidControl-High, and MobiBench, including fresh episodes, episode-disjoint OOF evaluation, conservative seed-wise clustered intervals, non-HOME/RECENT strata, and a negative boundary stratum.
4. We report an adaptive-compute operating point that saves about 19% of drafts while approaching full-bank accuracy, together with the complete allocation frontier and its failure to dominate simple baselines.

## 5. Section outline and page budget

Target main text: 8.8--9.0 pages excluding references and appendix.

### Abstract (0.20 pages)

- Problem: verification is bounded by candidate support.
- Method: grammar-close the bank, then score; optionally gate expensive joint candidates.
- Results: exact three-dataset gains and GUI-Odyssey efficiency point.
- Scope: offline next-action success, not end-to-end execution.

### 1. Introduction (1.15 pages)

- Motivate memory-augmented proposal generation and test-time verification.
- Use the “missing correct action” thought experiment to expose the support bottleneck.
- State why GUI agents have a natural fixed grammar distinct from state-conditioned generated proposals.
- Preview the main table and mechanism localization.
- End with the four contributions above.

### 2. Related Work (1.00 pages)

- **GUI grounding and action generation:** SeeClick, CogAgent, UGround, OS-ATLAS.
- **GUI benchmarks and evaluation:** GUI-Odyssey, AndroidControl, AndroidWorld, MobiBench.
- **Agent memory:** Agent Workflow Memory and closely related experience-memory systems; distinguish storing/retrieving experience from ensuring action support after retrieval.
- **Test-time compute and verification:** scaling test-time compute; distinguish reasoning-sample selection from structured GUI candidate support.
- Positioning sentence: prior work improves proposal quality, grounding, memory, or scoring; this paper isolates the bank-support condition that precedes verification.

### 3. Support-Closed Candidate Verification (1.65 pages)

#### 3.1 Problem setup

- State context, generated candidate bank, binary candidate success, realized top-1 success, and oracle support.
- State the elementary limitation: realized success is upper-bounded by whether any successful candidate is present.

#### 3.2 Grammar closure

- Define generated bank: atomic, procedural-memory, episodic-memory, and nine joint candidates.
- Define the fixed grammar: HOME, RECENT, BACK, COMPLETE, INCOMPLETE, WAIT, and four scroll directions.
- Define deterministic canonicalization/deduplication and the closed bank.
- Stress that grammar entries are global and add no model decoding.

#### 3.3 Candidate-conditioned verifier

- Describe frozen state context, proposal embeddings/interactions, action syntax, UI geometry, and identity features.
- Balanced ExtraTrees classifier and fold-local training/calibration.
- Explain identical scoring protocol for generated and closed banks.

#### 3.4 Conditional extra verification

- Cheap bank versus nine expensive joint candidates.
- Define CEV target using the joint-candidate oracle advantage, cheap-only gate features, calibration quantile, and independent target decisions.
- Frame as a cost/accuracy operating point, not a new optimal allocation theorem.

### 4. Experimental Protocol (0.90 pages)

- Datasets, units, and split roles: GUI-Odyssey official/fresh, AndroidControl-High, MobiBench extra.
- Five episode-disjoint folds and no target outcome leakage.
- Seeds 17/29/43, metrics, paired episode-cluster bootstrap and conservative envelope.
- Comparisons: generated versus closed; cheap, full, CEV, random, difficulty, uniform-J, margin.
- Scope declaration: offline candidate-level next-action success under a single policy/checkpoint family; no live emulator execution.

### 5. Results (2.70 pages)

#### 5.1 Grammar closure improves realized accuracy

- Lead with Table 1, block A.
- Interpret absolute point gains and conservative intervals.
- Treat cross-benchmark consistency as the central external-validity evidence.

#### 5.2 Where does the gain come from?

- Lead with the lower-left mechanism panel of Figure 1.
- Fresh non-HOME/RECENT +3.73; OOF non-HOME/RECENT +4.92.
- Grammar-applicable +29.10 versus no-target -0.85.
- MobiBench no-HOME fact as an independent falsification of the shortcut explanation.
- Brief oracle-support analysis; direct full details to appendix.

#### 5.3 Accuracy--compute trade-off

- Lead with Table 1, block B and lower-right Figure 1.
- Report CEV@75 near-full result and 18.8% draft reduction.
- Show/mention complete matched allocation frontier.
- Explicitly state difficulty and uniform-J are competitive and CEV does not dominate.

#### 5.4 Robustness and ablations

- Seed stability and episode-cluster intervals.
- Generated-bank components and grammar support/rescue composition.
- Briefly summarize stopped negative variants, including typed override; move full tables to appendix.

### 6. Discussion and Limitations (0.85 pages)

- Interpretation: verification quality and candidate support are separate axes.
- Why fixed grammar is useful and where it may fail or require adaptation.
- No-target degradation indicates closure can alter finite-sample ranking even without support benefit.
- Offline next-action metric is not end-to-end task completion; one policy/checkpoint family limits backbone generality.
- CEV is a useful operating point but lacks universal allocation dominance.
- Future work: learned safe closure, executable environments, multiple policy architectures, and end-to-end latency.

### 7. Conclusion (0.30 pages)

- Restate the support-before-scoring principle, three-benchmark evidence, and bounded efficiency result.

## 6. Figure and table plan

### Figure 1 (main figure, top of page 2 or 3)

- Reuse `figures/main_result_story.pdf` as a 2x2 visual narrative:
  - method schematic;
  - three cross-benchmark gains;
  - OOF mechanism localization including the -0.85 pp boundary;
  - official compute-matched frontier.
- Caption must say which values are fresh versus OOF and that the efficiency block uses its own matched verifier protocol.

### Table 1 (main table, first results page)

- Reproduce `tables/main_results.md` as two blocks:
  - A: grammar-closure effectiveness;
  - B: adaptive-compute operating point.
- Do not compare levels across blocks because the matched protocols differ.

### Appendix tables/figures

- A1: complete dataset and split statistics.
- A2: exact candidate-bank construction and grammar canonicalization.
- A3: oracle-support and unique-rescue diagnostics.
- A4: per-seed estimates and episode-cluster intervals.
- A5: full compute frontier at all budgets and all allocation policies.
- A6: component ablations and stopped negative variants.
- A7: reproducibility checklist, feature list, hyperparameters, and artifact paths.

## 7. Citation plan

Every entry must be verified through an official arXiv, proceedings, or DBLP record before inclusion.

- GUI agents/grounding: SeeClick; CogAgent; UGround; OS-ATLAS.
- Datasets/environments: GUI-Odyssey; AndroidControl (`On the Effects of Data Scale on UI Control Agents`); AndroidWorld; MobiBench.
- Memory: Agent Workflow Memory; CoMEM only if its official record and relevance are verified.
- Test-time verification: `Scaling LLM Test-Time Compute Optimally Can Be More Effective than Scaling Model Parameters` and directly relevant verifier/reranking work if verified.
- Classical model citation: Extra-Trees.

## 8. Terminology and reporting rules

- Use **generated bank** and **grammar-closed bank** consistently.
- Use **realized next-action success** for the main metric; never call it end-to-end task success.
- Use percentage points (**pp**) for absolute differences.
- Call oracle results **support diagnostics**, not method performance.
- Call CEV@75 a **near-full operating point**; always disclose the strongest matched baseline.
- Do not claim second-backbone generality, online interaction, latency savings, or universal allocator dominance.
- Keep the paper anonymous; use no repository paths or institution-identifying statements in the main submission.

## 9. Drafting acceptance checklist

- [ ] Abstract contains exact headline gains and the offline-scope qualifier.
- [ ] Introduction claims match C1--C5 exactly.
- [ ] Main Figure 1 and Table 1 are referenced before detailed ablations.
- [ ] Fresh and OOF protocols are never conflated.
- [ ] Non-HOME/RECENT and no-target boundary results appear in the main text.
- [ ] Full compute frontier and the CEV non-dominance statement appear in the main text or direct adjacent caption.
- [ ] Related work is at least one full page and every BibTeX entry is verified.
- [ ] All labels, references, and citations compile without warnings that affect content.
- [ ] Appendix contains enough detail to reconstruct banks, folds, features, and statistics.

