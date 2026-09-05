# Experiment Tracker

| Run ID | Milestone | Purpose | System / variant | Split | Metrics | Priority | Status | Notes |
|---|---|---|---|---|---|---|---|---|
| R001 | M0 | Validate cache schema | Synthetic `{0,P,E,J}` | unit | validation errors | MUST | DONE | Covered by unit tests |
| R002 | M0 | Reproduce legacy atomic outcomes | 0 + Bank-12 P | AC-HL/LL | Step-SR, type, oracle union | MUST | DONE (partial gate) | Versioned 0/P caches and bootstrap reports produced; E/J remain required for the full oracle gate |
| R003 | M0 | Audit available assets | E/J legacy outputs | AC-HL/LL | per-state coverage | MUST | DONE | Old E/J artifacts contain aggregate logs but no aligned per-state predictions; official CoMEM source pinned for reconstruction |
| R004 | M0 | Rebuild version-aligned retrieval index | CLIP v5.5 + 3,396 AC trajectories | AC train bank | self-cosine, hash closure | MUST | DONE | New index under `artifacts/indices`; preserved stale index left untouched |
| R005 | M0 | Episodic encoder/injection sanity | frozen Qwen3-VL-4B + QFormer | 1 trajectory / 1 policy state | finite forward/backward, memory, shape | MUST | DONE | 8-token encoder and 24-token DeepStack-aware policy injection pass on H100 |
| R010 | M1 | Small aligned source pilot | `{0,P,E}` | AC-HL 500 | unique wins, headroom | MUST | DONE | 500-state causal cache: E adds 20 successes (+4.00 pp, 95% CI `[+2.40,+5.80]`) over `{0,P}` oracle; 29 lexicographic unique wins |
| R011 | M1 | Joint teacher pilot | 3x3 positive gain lattice | 56 strict natural conflicts in AC-HL 500 | J* synergy, tie mass | MUST | DONE | J* adds 3 successes (+5.36 pp) over atomic oracle; fixed `(1,1)` only 4/56 versus J* 12/56 |
| R012 | M1 | Full oracle gate | `{0,P,E,J*}` | AC-HL 500 | all oracle metrics + CI | MUST | DONE | 4,500 joint predictions; full oracle 61.20%; J adds 14/500 over atomic oracle (+2.80 pp, CI `[+1.40,+4.40]`) |
| R020 | M2 | Main controller | CUMA seed 1/2/3 | AC-HL 2,000 | success, regret, negative transfer | MUST | STOPPED AT LEARNABILITY GATE | 48.77% vs P 48.15%, CI crosses zero; E/J switches are net negative and gain comes from `P -> 0` abstention |
| R021 | M2 | Matched relevance baseline | same controller | AC-HL | same | MUST | DONE (1,000) | CUMA +1.40 pp over relevance, cluster CI `[+0.30,+2.47]` |
| R022 | M2 | Matched CE-only baseline | same controller | AC-HL | same | MUST | DONE (1,000) | Realized-J matched CE 43.40%; CUMA +7.97 pp, CI `[+5.86,+10.26]` |
| R023 | M2 | Similarity router | no learned utility | AC-HL/LL | same | MUST | NOT RUN AFTER STOP | No additional test-cache model selection after the substantive M2 failure |
| R030 | M3 | Fixed concat baseline | `(1,1)` | AC-HL 1,000 | success, grounding | MUST | DONE (oracle) | Fixed `(1,1)` 5.1% versus state-conditioned J* 14.7%; never called J |
| R031 | M3 | Joint closure ablations | categorical gain / realized-J / P-reference | AC-HL 1,000/2,000 | J regret, calibration | MUST | DONE (NEGATIVE REALIZATION) | Realized-J closes semantics; categorical gain and P-reference do not recover E/J utility |
| R040 | M4 | Shifted offline validation | CUMA + strongest baseline | Odyssey | task/step metrics | MUST | TODO | App/task-disjoint bank |
| R041 | M4 | Online validation | CUMA + strongest baseline | AndroidWorld/MobiBench | task success, risk | MUST | TODO | Gold-free trajectory rollout |
| R050 | M5 | Statistical package | selected runs | all | bootstrap/McNemar/ECE | MUST | TODO | Locks paper tables |
| R060 | VERA-M1 | Selective atomic recovery | `{0,P,E}` shared descriptors | AC-HL 2,000, episode OOF | success, net source gain | MUST | DONE | ExtraTrees absolute verifier reaches 50.70%, `+2.55 pp` over P; all five folds positive |
| R061 | VERA-M1 | Candidate evidence ablation | semantic/action/UI/crop | AC-HL 2,000, episode OOF | delta vs P | MUST | DONE | Action relations and UI geometry help; generic two-scale CLIP crops do not improve the full verifier |
| R062 | VERA-M2 | Scalable 12-candidate bank | explicit `0/P/E/9xJ` shared verifier | AC-HL 2,000, episode OOF, seeds 17/29/43 | success, beneficial/harmful, J net | MUST | DONE | `50.98 +/- 0.10%` vs P `48.15%`; `+2.83 +/- 0.10 pp`; J net positive in every seed |
| R063 | VERA-M2 | Ordered episode holdout | frozen sparse verifier | AC-HL ordered 60/20/20, seeds 17/29/43 | held-out success delta | MUST | DONE | Last 75 unseen episodes: `+2.33 +/- 0.26 pp`; all seeds positive |
| R064 | VERA-M3 | Prospective frozen-bank validation | VERA-Bank v1 | 326 unseen AC states / 48 episodes | step success, non-P net | MUST | DONE | Frozen pre-target verifier: `49.08 +/- 0.31%` vs P `46.63%`, `+2.45 +/- 0.31 pp`; all seed bootstraps positive |
| R065 | VERA-M4 | Second-benchmark pilot | VERA-Bank | GUI-Odyssey first 36 episodes | oracle and verifier gain | MUST | SUPERSEDED | Detected strict-parser mismatch during full evaluator audit; preliminary result files retained but excluded |
| R067 | VERA-M4 | Full second benchmark + evaluator closure | VERA-Bank | GUI-Odyssey 3,635 states / 200 episodes | fixed/oracle, OOF, ordered | MUST | DONE | Exact 0/P evaluator parity (0 mismatches); full bank oracle 54.83%; v1 OOF `+4.56 +/- 0.22 pp` vs strongest fixed 0 |
| R068 | VERA-M4 | Evidence-pruned VERA-v2 | no hand disagreement features | AC + full Odyssey, OOF/ordered, 3 seeds | success, bank-vs-atomic, bootstrap | MUST | DONE | Odyssey OOF `+5.21 +/- 0.19 pp`, ordered `+5.56 +/- 0.34 pp`; bank-vs-atomic OOF `+1.65 +/- 0.15 pp`; AC OOF `+2.60 +/- 0.09 pp` |
| R069 | VERA-M5 | Full third benchmark | frozen v2 + in-domain v2 | MobiBench, 790 states / 156 episodes / 20 apps | fixed/oracle, frozen, OOF, ordered | MUST | DONE | Bank oracle `66.33%`; in-domain OOF `+4.30 +/- 0.46 pp`; frozen zero-shot exposes prior shift at `-4.30 +/- 0.44 pp` |
| R070 | VERA-M6 | Candidate-Prior Transport | scalar per-candidate logit correction | AC + Odyssey + Mobi, nested calibration | success, shift correction, variance | MUST | DONE | Frozen Mobi becomes `+0.97 +/- 0.74 pp`; CPT preserves positive OOF on all three domains but is unnecessary in low-shift folds |
| R071 | VERA-M6 | Shift-triggered VERA-v3 | CPT iff mean absolute logit offset > 0.25 | three-benchmark OOF + frozen Mobi | strongest-fixed gain, trigger audit | MUST | DONE | AC `+2.60`, Odyssey `+5.21`, Mobi `+4.35 pp`; frozen Mobi ensemble `+1.77 pp`, full bank over atomic `+2.42 pp` |
| R072 | VERA-M6 | Action-conditioned prior diagnostic | candidate x proposed-action hierarchical correction | Mobi nested OOF | action breakdown, net gain | MAY | STOPPED | Improves type but trades away click; only `+0.08 pp` over v3, insufficient for added complexity |
| R073 | VERA-M7 | Training-size curve | v3 verifier at 10/25/50/75/100% source data | Odyssey fixed ordered calibration/test | success vs training episodes | MUST | DONE | Mean gain rises monotonically `+1.96/+3.47/+4.01/+4.47/+5.56 pp`; all seed CIs positive from 25% |
| R074 | VERA-M7 | Budgeted candidate expansion | atomic-score uncertainty gate | AC + Odyssey + Mobi nested OOF | success/drafts Pareto | MUST | DONE | 75% expansion preserves most v3 gain with 18.75% fewer drafts; motivates learned value gate |
| R075 | VERA-M7 | Counterfactual Expansion Value | source-trained atomic-only CEV gate | AC + Odyssey + Mobi nested OOF | strongest-fixed gain, full-v3 delta, cost | MUST | DONE | Batch-budget CEV reaches 50.83/45.10/53.97%; stronger than uncertainty at matched budget |
| R076 | VERA-M8 | Frozen cross-domain CEV | AC+Odyssey gate -> Mobi | first 20% episode calibration / last 80% test | target-blind expansion, success, cost | MUST | DONE | Gate hash frozen; 75% batch allocation preserves the full-v3 ensemble at 318/620 |
| R077 | VERA-M8 | Strict online CEV | calibration quantile, independent target decisions | three-domain OOF + frozen Mobi | success, actual expansion rate, draft reduction | MUST | DONE | Active v4: AC `+2.68`, Odyssey `+5.18`, Mobi `+4.56 pp`; about 19% fewer drafts; frozen ensemble remains 318/620 |
| R078 | VERA-M9 | Extra-trajectory replication | frozen transfer + in-domain online CEV | MobiBench 2,387 states / 375 episodes / 18 apps | fixed/oracle, frozen, OOF, compute | MUST | DONE (MIXED) | Bank oracle adds `+7.00 pp` over atomic oracle; in-domain OOF gains `+6.21 +/- 0.38 pp` with 19.22% fewer drafts; source-only frozen transfer fails at `-5.85 pp` and random calibration does not repair it |
| R079 | VERA-M9 | Compute-matched expansion frontier | random/margin/score/entropy/difficulty/uniform-J/CEV/oracle | MobiBench extra 2,387 states / 375 episodes | 0/25/50/75/100% success, paired bootstrap, accuracy--drafts area | MUST | DONE | CEV beats random by `+1.15/+1.12/+0.84 pp` at 25/50/75%; normalized area `42.8084` ties uniform-J `42.8083` for best deployable frontier; difficulty is best at the 50/75% points, so CEV is retained without a universal pointwise-dominance claim |
| R080 | VERA-M9 | Hybrid CEV/difficulty gate | calibration-standardized convex mixture | AC 2K + Odyssey + Mobi canonical + Mobi extra | online success at 25/50/75%, three seeds | MAY | STOPPED | Macro delta over CEV is `-0.006 pp` across 12 benchmark-budget cells (3 positive / 4 negative / 5 tied); fold-selected weights are unstable, so v4 remains active |
| R081 | VERA-M10 | Official full AndroidControl High | full `0/P/E/9xJ` bank + v4 | AC-High 7,708 states / 1,412 episodes | fixed/oracle, OOF, compute frontier | MUST | DONE | Online CEV `50.43 +/- 0.01%` vs fixed P `48.08%` (`+2.35 pp`); full J bank beats atomic verifier by `+0.272 pp` with all three episode-bootstrap intervals positive; 75% expansion matches full compute with about 19% fewer drafts |
| R082 | VERA-M9 | Cross-benchmark compute frontier | random/margin/score/entropy/difficulty/uniform-J/CEV/oracle | AC 2K + Odyssey + Mobi canonical + Mobi extra | 0/25/50/75/100% success and accuracy--drafts area | MUST | DONE | CEV beats random in all 12 benchmark-budget means and 32/36 seed comparisons; macro area `47.8503` is effectively tied with uniform-J `47.8621`, so CEV remains the online controller and uniform-J the strongest allocation baseline |
| R083 | VERA-M10 | Cached web benchmark bootstrap | official offline adapter + `0/P/E/9xJ` pilot | Multimodal-Mind2Web train + Cross-Task/Website/Domain | operation F1, element accuracy, step success, oracle/OOF | MUST | RUNNING (CROSS-TASK OOF PASSED) | Full Cross-Task bank oracle is 24.35%. Episode-disjoint shared verification reaches `17.72 +/- 0.38%`, `+4.58 +/- 0.38 pp` over fixed 0; every seed interval is positive. J adds a realized `+0.45 pp` over the atomic verifier with all seeds positive, pending larger shifted splits for tighter intervals. |
| R084 | VERA-M10 | Official GUI-Odyssey reconstruction | full cached screenshots + official annotations/splits | Task/App/Device test splits | fixed/oracle, OOF or frozen shift, action decomposition | MUST | RUNNING (P COMPLETE; BASE RUNNING) | All data are complete. An audit found 1,590 Task HOME states missing from the first prompt's allowed-action list; that incomplete run was stopped and home/recent support was added and tested. All six corrected Task P shards (19,103 states) are complete; two corrected base shards remain active without logged errors. A 7,199-episode train-only retrieval index is ready. |
| R085 | VERA-M11 | Grammar-Closed Counterfactual Verification | generated 12-bank + fixed zero-decoding legal primitives + shared verifier | Odyssey 3,635 + AC-High 7,708 + Mobi-extra 2,387 | closed-bank oracle, nested OOF, paired bootstrap, decoding cost | MUST | DONE (THREE-BENCHMARK + COST GATES PASSED) | Unified closure gains `+4.09 pp` on Odyssey, `+2.18 pp` on AC-High, and `+7.37 pp` on Mobi over matched generated verifiers; all nine seed intervals are positive. Staged CEV reaches `49.31/52.56/50.66%` on Odyssey/AC/Mobi using `9.82/9.79/9.71` model drafts, about 18--19% fewer than full compute and statistically tied with it. The typed override remains stopped. |
| R086 | VERA-M12 | Typed Factor Closure + Factorized Action Verification | six ordered atomic operation/value-to-target bindings + raw donor-product verification | Mind2Web Cross-Task, 1,339 states / 177 episodes | closed-bank oracle, realized selection, unique rescue, collateral harm | MUST | DONE (DEVELOPMENT POSITIVE; TRANSFER REALIZATION STOPPED) | Factor closure raises oracle from 326 to 353. FAV gains `+7/+7/+5` successes on Cross-Task and recovers 17--19 of 27 holes, but its unchanged raw-product transfer fails R087; factor support is retained while this realization is bounded to development evidence. |
| R087 | VERA-M12 | Frozen Cross-Website FAV gate | source-only Cross-Task component heads + unchanged raw donor product | Mind2Web Cross-Website, 1,019 states / 142 episodes | matched generated/closed selection, seed-averaged clustered interval, rescue/harm | MUST | DONE (FROZEN GATE FAILED) | Closure adds 28 unique oracle successes (209 to 237), but matched FAV changes realized success by `-1/+1/-1`; pooled mean `-0.03 pp`, interval `[-1.14,+1.14]`. No target repair is authorized. The source-trained holistic 12-bank verifier independently transfers at `+3.93 pp` over fixed 0 with all seed intervals positive. |
| R088 | VERA-v5 | Full official GUI-Odyssey Task grammar closure | corrected 0/P + train-only E/9xJ + fixed legal primitives + shared verifier | Task 19,103 states / 1,135 episodes | generated vs closed OOF, HOME/RECENT stratification, CEV cost | MUST | RUNNING (0/P COMPLETE) | Headline claim and success gate frozen before aligned E/J generation. A gain confined to HOME/RECENT is action-space repair, not method validation. |

## Current evidence checkpoint

- **R085 is the active v5 method direction.** It closes the generated candidate
  bank under a fixed ten-action mobile grammar and verifies generated and legal
  primitive candidates jointly.  The added candidates require no extra model
  decoding.  Candidate support rises from `54.83%` to `75.08%` on Odyssey and
  from `55.10%` to `70.77%` on full AC-High, adding 736 and 1,208 unique rescues.
  On the disjoint MobiBench extra block it rises from `54.00%` to `67.36%`,
  adding another 319 unique rescues.
- The unified 22-candidate Odyssey verifier recovers this support in realized
  selection: mean success rises from `45.15%` to `49.24%` (`+4.09 pp`) across
  seeds 17/29/43, and reaches `+9.30 pp` over fixed `0`.  Every paired
  episode-clustered interval is positive.  A separate primitive gate reaches
  `49.73%` but is not reliably better than the single verifier, so it remains a
  diagnostic.  The staged package is now complete on all three benchmarks:
  75% CEV retains full-compute accuracy with about 18--19% fewer model drafts.
- Cross-benchmark replications have now passed at full three-seed scale:
  unified closure adds `+2.18 +/- 0.03 pp` on AC-High and `+7.37 +/- 0.19 pp`
  on the disjoint MobiBench extra block.  Every one of the nine Odyssey/AC/Mobi
  paired episode intervals is strictly positive.  The Mobi block contains no
  HOME targets, ruling out the historical Odyssey prompt omission as a
  sufficient explanation for the method gain.
- In the rebuilt staged protocol, closure candidates are always present at zero
  decoding cost and CEV allocates only the nine joint drafts. Three-seed mean
  success is AC `52.56%`, Odyssey `49.31%`, and Mobi `50.66%` at approximately
  `9.79/9.82/9.71` model drafts per state. This is within `0.01/0.06/0.15 pp`
  of full compute in absolute magnitude while saving `18.46/18.20/19.07%` of
  model drafts. CEV improves the cheap closed bank in all nine runs.
- Multimodal-Mind2Web Cross-Task independently validates the general candidate-
  bank and verifier backbone outside the mobile grammar: full-bank OOF reaches
  `17.72 +/- 0.38%` versus fixed 0 at `13.14%`, a `+4.58 +/- 0.38 pp` gain with
  all three clustered intervals positive.  Joint candidates add `+0.45 pp`
  over the atomic verifier on average; all seeds are positive, with larger
  shifted splits retained to tighten this mechanism-specific interval.
- R086 confirms additional web support from typed factor recombination: six
  fixed zero-decoding bindings add 27 unique oracle rescues and a held-out
  verifier recovers eight.  Treating those candidates as ordinary holistic
  binary-success rows nevertheless gives `-2` net successes; one calibrated
  margin ties and a two-signal risk gate is `-1`.  That realization is stopped.
  The support hypothesis remains active. The preregistered Factorized Action
  Verification replacement uses separate operation/value and target correctness
  heads with a raw donor product. It gains `+7/+7/+5` successes over its matched
  generated-only control across seeds 17/29/43, a mean `+0.47 pp`, while
  recovering 17--19 of the 27 unique holes. All directions are positive, but
  their intervals cross zero, so shifted Mind2Web splits remain the decisive
  fresh-validation gate.
- R087 completed the frozen fresh-validation gate. Target labels remained
  absent from the inference view until both selections were fixed. Closure adds
  28 unique support successes, but matched FAV is `-1/+1/-1` across seeds and
  fails the registered non-positive-mean rule. The raw-product realization is
  stopped without target repair. The support hypothesis remains active, and a
  source-trained holistic 12-bank verifier still transfers at `+3.93 pp` over
  the strongest fixed candidate with all three clustered intervals positive.
- Round 4 method review scores the evidence-pruned proposal `8.7/10` with a
  `READY` verdict. VERA-v5 is frozen as grammar closure + one shared verifier +
  CEV; FAV is excluded from the headline and no additional factor-selector work
  is authorized for this paper.

- **VERA-Bank-v4 is the preserved fully completed predecessor.** It retains v3's evidence-pruned shared
  verifier and shift-triggered Candidate-Prior Transport, then adds an online
  Counterfactual Expansion Value gate. CEV is trained to predict J-oracle
  success unavailable to the atomic oracle, using atomic-only evidence.
- The fixed calibration 75% quantile yields independent per-state expansion.
  Three-domain success is AC `50.83 +/- 0.10%`, Odyssey `45.13 +/- 0.14%`, and
  Mobi `53.92 +/- 0.13%`, or `+2.68/+5.18/+4.56 pp` over strongest fixed. All
  seed-wise bootstrap lower bounds are positive, while drafts fall about 19%.
- A source gate trained only on the 5,635-state AC+Odyssey union preserves the
  frozen Mobi ensemble at `318/620=51.29%` and expands about 72% of target
  states under a calibration-only online threshold.
- R078 adds a disjoint 2,387-state / 375-episode MobiBench trajectory block.
  Its full-bank oracle is `54.00%` versus atomic oracle `47.00%`. In-domain
  episode-disjoint online CEV reaches `43.50 +/- 0.38%` versus best fixed
  `37.29%`, a `+6.21 +/- 0.38 pp` gain while reducing drafts by `19.22%`.
  Every seed-wise episode-bootstrap lower bound is above `+4.3 pp`.
- R078 also bounds the transfer claim: the AC+Odyssey-frozen online selector is
  `-5.85 pp` below best fixed on the ordered held-out block, and three seeded
  random complete-episode calibrations remain `-5.47` to `-6.43 pp`. Candidate
  headroom and in-domain learnability survive, but universal source-only frozen
  transfer is contradicted. At matched 75% budget CEV is `0.11 pp` below the
  uncertainty gate on this block, so its advantage is reported as aggregate,
  not universal per benchmark.
- R079 closes the strict compute-matched comparison on the R078 block. The
  atomic-only shared verifier is already `+3.00 pp` over the strongest fixed
  candidate; all deployable 75% allocators are at least `+5.03 pp`. CEV is
  `+0.84 pp` over random at 75% with all paired episode-bootstrap lower bounds
  positive, statistically ties uniform-J, and has the best normalized
  accuracy--drafts area by a negligible margin. Learned atomic failure is
  `+0.13 pp` above CEV at the 75% point, confirming that the candidate bank and
  verifier are the primary contribution while the gate is a cost controller.
- R080 tested a calibration-selected mixture of CEV and predicted atomic
  failure. Its macro effect is zero across AC, Odyssey, canonical Mobi, and
  extra Mobi at three budgets, with unstable fold choices. It is not promoted;
  this preserves online CEV as the active, simpler v4 gate.
- R082 extends strict compute matching to all four existing banks. CEV is
  positive over random at every 25/50/75% benchmark mean, ranks first on both
  Mobi blocks, and is within `0.012` macro accuracy--drafts area of uniform-J.
  The result supports CEV as a real online allocation signal while confirming
  that candidate-bank diversity and shared verification remain load-bearing.
- Odyssey scaling is monotone: 12/30/60/90/120 training episodes produce mean
  gains `+1.96/+3.47/+4.01/+4.47/+5.56 pp` on the same future test block.
- **VERA-Bank-v3 is the preserved full-compute endpoint.** It retains v2's
  shared verifier and adds shift-triggered Candidate-Prior Transport. The
  transport estimates only 12 Laplace-smoothed log-odds offsets and activates
  when their mean absolute magnitude exceeds `0.25`.
- Three-benchmark nested OOF gains over each benchmark's strongest fixed
  candidate are now AC `+2.60 +/- 0.09 pp`, Odyssey `+5.21 +/- 0.19 pp`, and
  MobiBench `+4.35 +/- 0.32 pp`. Every seed-wise episode-bootstrap lower bound
  is positive.
- The pre-target AC+Odyssey verifier revealed a real zero-shot MobiBench prior
  failure (`-4.30 +/- 0.44 pp`). With the separately declared first-20%-episode
  prior transport, all seeds become positive (`+0.97 +/- 0.74 pp` mean); the
  seed ensemble reaches `+1.77 pp`, and its full-bank gain over transported
  atomic-only selection is `+2.42 pp` with a positive bootstrap lower bound.

- **VERA-Bank-v2 is the preserved evidence-pruned predecessor.** On full GUI-Odyssey, its nested
  episode-disjoint OOF success is `45.15 +/- 0.19%` versus the strongest fixed
  candidate (`0`) at `39.94%`, a gain of `+5.21 +/- 0.19 pp`. The last-40-
  episode ordered test gives `43.05 +/- 0.34%` versus `37.48%`, or `+5.56 +/-
  0.34 pp`. Every main episode-bootstrap interval is positive.
- The full Odyssey candidate bank has `54.83%` oracle success versus `50.29%`
  for `{0,P,E}`. Realized VERA selection recovers this joint complementarity:
  full-bank OOF beats atomic-only selection by `+1.65 +/- 0.15 pp`, with all
  seed-wise cluster-bootstrap intervals positive.
- The GUI-Odyssey evaluator adapter exactly reproduces all 3,635 official 0
  labels (`1452` successes) and P labels (`860` successes), with zero row-level
  mismatches. R065 preliminary strict-parser results are explicitly superseded.
- The same v2 evidence layout remains positive on AndroidControl: nested OOF
  `50.75 +/- 0.09%` versus P `48.15%`, and ordered holdout `+2.16 +/- 0.15 pp`.
  Separately, the v1 verifier frozen before 326 later target states achieves
  `+2.45 +/- 0.31 pp`, closing the prospective validation gate.
- The exact v2 configuration is now serialized before any third-target result:
  three models trained on the ordered 5,635-state AC+Odyssey union, with raw /
  effective / materialized widths `1613 / 1605 / 5893`. The frozen verifier
  hash is `32e151927e235c7b9af1061156276b39325648f4141362537ce93a4d5552c4a6`.

- Historical v1 checkpoint after the stability-first SCOPE-BR stop: VERA-Bank
  keeps all 12 candidates explicit and trains one candidate-conditioned
  verifier from state context, action syntax, accessibility geometry, and
  cross-candidate agreement. No outcome-selected J is used at inference.
- With the fixed sparse configuration (400 ExtraTrees, `max_features=0.05`,
  leaf 2), episode-disjoint OOF success is 51.10/50.95/50.90% for seeds
  17/29/43 versus fixed P at 48.15%. The mean gain is `+2.83 +/- 0.10 pp`.
  Atomic candidates contribute `+39.3` net successes and J contributes `+17.3`
  on average, directly reversing the old controller's negative E/J realization.
- An ordered 226/75/75 episode train/calibration/test split remains positive in
  all seeds, with mean gain `+2.33 +/- 0.26 pp` on the final 386 states.
- In the original 2,000-state AC-only study, removing cross-candidate
  disagreement cost 0.35 pp and removing UI geometry cost 0.15 pp at 300 trees.
  The later 3,635-state Odyssey replication reversed the disagreement finding;
  R068 therefore supersedes that feature choice while preserving these numbers
  as the v1 development record.

- AC-HL, aligned legacy 0/P cache: fixed `0=12.60%`, fixed `P=48.08%`,
  oracle `{0,P}=50.74%`, absolute headroom over best fixed `+2.66 pp`.
- AC-LL, aligned legacy 0/P cache: fixed `0=32.85%`, fixed `P=74.03%`,
  oracle `{0,P}=76.91%`, absolute headroom over best fixed `+2.88 pp`.
- Bank-12 causes negative transfer on 362/7,708 AC-HL states and 290/7,708
  AC-LL states. This directly supports retaining the null/abstention source.
- These early `{0,P}` diagnostics are partial source-set evidence; the complete
  R012 `{0,P,E,J*}` gate is now closed below.
- A stale legacy CLIP index failed its own same-text identity check. Rebuilding
  the 3,396-trajectory index with the current frozen CLIP raised median top-1
  retrieval similarity on 95 AC-HL pilot instructions from the low-coverage
  bank's `0.21` to `0.85`. This is now a frozen part of `V`.
- The completed aligned 500-state `{0,P,E}` cache is positive: fixed
  `0=14.20%`, `P=51.00%`, `E=19.60%`; oracle `{0,P,E}=58.40%` with
  `+7.40 pp` headroom over fixed P (95% bootstrap CI `[+5.20,+9.80] pp`).
  E contributes 20 actual successes missed by both 0 and P, raising their
  oracle from `54.40%` by `+4.00 pp` (95% CI `[+2.40,+5.80] pp`). These gains
  span 18 high-level instructions. R010 is closed.
- On all 56 gold-free strict P/E action-family conflicts in the 500-state cache,
  `J*` succeeds on 12 states and adds 3 successes missed by all atomic sources,
  raising the conflict-set oracle from `60.71%` to `66.07%` (+5.36 pp; 95% CI
  `[0,+12.50] pp`). Fixed `(1,1)` succeeds on only 4/56, directly supporting
  state-conditioned gain calibration. R011 is closed.
- R012 evaluates all nine joint gain points on all 500 aligned states (4,500
  predictions) under frozen environment digest
  `cf91360366ddaad70d72cf6392bc122c2a47a864f1c91aa534df402b28a2bfba`.
  The atomic oracle is `58.40%`; adding `J*` raises the full oracle to `61.20%`.
  Joint composition contributes 14 successes unavailable to `{0,P,E}`
  (`+2.80 pp`, 95% bootstrap CI `[+1.40,+4.40] pp`) and has 19 strict
  lexicographic synergy states (`3.80%`, CI `[2.20,5.60]`). Fixed `(1,1)`
  succeeds on only 31/500 states versus 85/500 for the calibrated teacher.
  The joint-intervention premise therefore survives the full-cache gate; M2
  controller training is authorized.
- The versioned 1,000-state extension retains the mechanism: atomic oracle
  `56.4%`, full oracle `59.0%`, and J adds 26 successes (`+2.6 pp`, CI
  `[+1.7,+3.6]`). On the independently added states 500–999, J again adds
  exactly `+2.6 pp` with 16 strict-synergy cases. Corrected realized-J CUMA is
  `51.37 ± 0.25%` versus fixed P `50.80%`; its success delta is unresolved, but
  harm falls from `4.60%` to `2.50%` and it significantly beats matched
  relevance and CE. The next registered expansion is 2,000 states because the
  learned E/J switch counts remain too sparse for the paper's full method claim.
- The frozen 2,000-state cache confirms that the sparsity diagnosis is
  insufficient. E adds 55 atomic-oracle successes and J adds another 36, so
  the intervention headroom is real. Nevertheless null-relative E/J switches
  are net `-32` successes across three seeds, and the independently motivated
  P-reference diagnostic leaves E net `-8` while selecting J only five times.
  The current learned arbiter therefore fails its source-realization gate. R020
  is stopped; M4/M5 are not authorized from this implementation.
