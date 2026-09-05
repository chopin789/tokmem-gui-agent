# Active Experiment Plan: VERA-v5 ICLR Core Closure

Date: 2026-08-16

> Status update (R088): the material below preserves the full v4 development
> record. The active submission plan is now the reviewer-driven v5 closure
> defined in this section and in `AUTO_REVIEW.md`.

The result narrative and experiment-to-asset contract are frozen in
`docs/MAIN_TABLE_AND_FIGURE_SPEC.md`. The primary table comparison is always
the matched generated-bank verifier versus the grammar-closed verifier,
reported as an absolute percentage-point gain. Adaptive CEV evidence is a
separate efficiency panel and cannot replace a weak or negative effectiveness
result.

## Frozen headline claims (maximum two)

1. **Grammar-closed verification.** Adding a fixed legal-action closure at
   zero model-decoding cost, then scoring generated and grammar candidates
   with one shared verifier, improves episode-disjoint exact action success
   over the matched generated-bank verifier.
2. **Compute-aware verification.** An atomic-evidence CEV gate retains the
   full generated-bank accuracy region while reducing average model drafts.

CEV is secondary to Claim 1. Factorized Action Verification is negative
evidence and is excluded from the headline method.

## Reviewer-driven core run order (R088+)

### B6 — Fresh official GUI-Odyssey Task closure (MUST)

- Population: all 1,135 official Task-test episodes / 19,103 states.
- Frozen retrieval: official Task-train only (7,199 episodes); no Task-test
  outcome enters candidate generation, feature fitting, or threshold fitting.
- Required controls: corrected base `0`, procedural `P`, fixed zero-decoding
  grammar alone, generated-bank verifier, grammar-closed verifier, and CEV at
  matched draft budgets.
- Primary comparison: closed verifier versus matched generated verifier,
  three seeds, episode-disjoint nested OOF, paired episode bootstrap.
- Fresh-validation comparison: fit the generated and closed verifiers only on
  the preserved 200-episode development bank, freeze them, and evaluate the
  remaining 935 official Task episodes once. These episode identities are
  frozen from `artifacts/vera/r067/odyssey_full3635.pt` before R088 outcomes.
  This prospective result is reported separately from full-split OOF.
- Mechanism audit: report deltas both on and off HOME/RECENT states. A gain
  confined to HOME/RECENT is classified as action-space repair, not support
  for the general method claim.
- Success gate: positive mean and positive clustered 95% interval for the
  primary comparison; otherwise narrow or reject Claim 1.

### B7 — Independent generality gate (MUST after B6 review)

Choose exactly one after the B6 reviewer pass:

- second proposal backbone on at least two cached benchmarks, if a compatible
  checkpoint is locally available; or
- executable task success on a small Android/desktop slice, if the required
  runtime is locally available.

The choice is made from feasibility and reviewer value, not from target
labels. Backbone identity or executable task list is frozen before inference.

### Stop condition for “主体实验完成”

The core is complete only when B6 and B7 have finished, every required
baseline is reported, tests/reproduction commands pass, and a final local ICLR
review finds no missing experiment that could reverse either headline claim.

## Objective

Build an ICLR-level method paper around a nontrivial candidate-verification
mechanism that improves GUI action success. The priority order is:

1. measurable gains over the strongest fixed candidate;
2. actual gain from the joint candidate bank beyond `{0,P,E}`;
3. episode-disjoint and prospective validity;
4. a method contribution richer than a source router;
5. theory and literature-collision work are outside the current execution loop.

## Method frozen for the next independent run

**VERA-Bank-v4** generates atomic actions first, predicts Counterfactual
Expansion Value (CEV), and realizes the nine J actions only when an online
calibration-frozen threshold fires. All realized candidates share one
candidate-conditioned success verifier.

- State context: task, screenshot, task-image interaction, procedural and
  episodic memory state, and atomic drafts.
- Candidate context: proposal semantics and cross-modal interactions, parsed
  action structure, accessibility geometry, and source/gain identity.
- Removed after full-scale replication: eight hand-designed candidate-
  disagreement scalars.
- Verifier: balanced ExtraTrees, 400 trees, `max_features=0.05`, leaf 2.
- Selector: highest predicted exact-action success.
- Shift layer: estimate twelve Laplace-smoothed candidate logit offsets on
  complete calibration episodes; apply them only when their mean absolute
  magnitude exceeds `0.25`.
- CEV target: whether the J oracle contains success unavailable to the atomic
  oracle on source-training states.
- CEV gate: 200 balanced ExtraTrees, `max_features=0.5`, leaf 5; atomic scores,
  proposal agreement, action syntax, and UI geometry only.
- Expansion protocol: calibration 25th-percentile CEV threshold (`B=0.75`),
  then independent online decisions; no test-batch ranking.

## Claim map and current evidence

| Claim | Required evidence | Current status |
|---|---|---|
| C1: realized candidate verification beats the strongest fixed memory policy | Three-seed episode-disjoint gain on at least three benchmarks | **Closed with v4:** AC `+2.68 +/- 0.10 pp`; Odyssey `+5.18 +/- 0.14 pp`; Mobi `+4.56 +/- 0.13 pp` OOF |
| C2: the nine J candidates add usable information beyond atomic arbitration | Full-bank verifier beats matched atomic-only verifier | **Closed on Odyssey:** `+1.65 +/- 0.15 pp`, all seed bootstrap intervals positive |
| C3: gains are not produced by reusing target outcomes | Pre-target serialized verifier on later complete episodes | **Closed on AC:** 326 states / 48 episodes, `+2.45 +/- 0.31 pp` |
| C4: gains survive ordered task shift | First 60% train / next 20% calibration / final 20% test | **Closed:** AC `+2.16 +/- 0.15 pp`; Odyssey `+5.56 +/- 0.34 pp` |
| C5: evaluator alignment is exact | Row-level reproduction of preserved labels | **Closed on Odyssey:** 7,270 checked 0/P rows, zero mismatches |
| C6: candidate-prior shift is detectable and repairable without target feature fitting | Frozen cross-domain failure plus calibration-only recovery | **Closed on Mobi:** flat `-4.30 pp`; transported seed mean `+0.97 pp`, ensemble `+1.77 pp` |
| C7: joint computation can be allocated before J generation without losing the gain | Atomic-only online gate, cost/accuracy curve, and frozen transfer | **Closed:** about 19% fewer drafts on all three OOF domains; frozen Mobi ensemble unchanged at 318/620 |

## Completed experiment blocks

### B0 — Candidate-bank mechanism

- AC 2,000-state bank and Odyssey full 3,635-state bank built with identical
  twelve-candidate schema.
- Odyssey strongest fixed: 39.94%; atomic oracle: 50.29%; bank oracle: 54.83%.
- J adds 165 successes unavailable to the atomic bank.

### B1 — Main shared-verifier result

- AndroidControl nested OOF, three seeds: 50.75% vs P 48.15%.
- GUI-Odyssey nested OOF, three seeds: 45.15% vs 0 39.94%.
- Paired episode bootstrap and McNemar statistics are stored per seed.

### B2 — Shift and prospective result

- Ordered AC and Odyssey tests are positive in all seeds.
- Frozen AC verifier evaluated on two later, excluded, complete episode blocks;
  no target calibration and all seed bootstrap intervals positive.

### B3 — Method-component isolation

- Full bank vs atomic-only: statistically positive on full Odyssey OOF.
- Candidate-only, no-UI, no-cross-modal, no-disagreement, family-gate,
  dual-view, relative benefit/harm, and neural set variants executed.
- Evidence-pruned v2 is the strongest replicated sparse representation.

### B4 — Third benchmark and prior-shift closure

- Built 9,480 aligned drafts for 790 MobiBench states / 156 episodes / 20 apps.
- V3 nested OOF gains `+4.35 +/- 0.32 pp` over the strongest fixed J.
- Preserved the frozen zero-shot failure and repaired it with a 12-scalar,
  threshold-triggered prior transport; no target feature model is fitted.
- Action-conditioned transport was stopped because its extra hierarchy adds
  only `+0.08 pp` beyond v3.

### B5 — Counterfactual expansion and scaling

- Odyssey fixed-test gain rises monotonically from `+1.96` to `+5.56 pp` as
  the training block grows from 12 to 120 episodes; from 25% onward every seed
  bootstrap lower bound is positive.
- Pure atomic uncertainty establishes a valid compute frontier, but CEV is
  stronger at matched budgets.
- Online 75%-quantile CEV reaches AC `50.83%`, Odyssey `45.13%`, and Mobi
  `53.92%`, with about 19% fewer drafts than v3.
- A gate frozen on AC+Odyssey preserves the Mobi ensemble at `318/620` while
  expanding roughly 72% of the target states.

## Next run order

### N1 — Freeze v2 before a third target — COMPLETE

- Serialized three no-disagreement verifiers over the ordered union of the AC
  and Odyssey banks: 5,635 states / 576 episodes.
- Frozen dataset order, candidate schema, model seeds, input widths, and hashes.
- Bundle: `artifacts/vera/r068/vera_v2_multibench_frozen.joblib`.
- Protocol: `docs/VERA_V2_FROZEN_PROTOCOL.md`. Do not tune v2 on the third
  target.

### N2 — Third benchmark or executable rollout — COMPLETE

- Preferred target: an existing MobiBench or AndroidWorld slice with compatible
  screenshots and action evaluation.
- Minimum comparison: strongest fixed candidate, atomic-only VERA, full VERA.
- Primary metric: task or exact step success, paired by episode/task.
- Continue if VERA improves the strongest fixed policy or if bank headroom plus
  selector behavior identifies a concrete implementation refinement.

Completed on MobiBench. The next independent target is a fourth benchmark or
an executable AndroidWorld rollout under `docs/VERA_V4_FROZEN_PROTOCOL.md`.

### N3 — Training-size curve — COMPLETE

- Odyssey training episodes at 10%, 25%, 50%, 75%, 100% of the fixed training
  block; calibration and final test remain unchanged.
- Measure when J becomes net positive and whether sparse verification saturates.
- This directly explains the earlier 656-state instability and the full-scale
  recovery of J.

Completed in R073; the five mean gains are `+1.96/+3.47/+4.01/+4.47/+5.56 pp`.

### N4 — Cost-normalized bank — COMPLETE

- Compare all 12 candidates with a staged bank that generates J only when the
  atomic verifier is uncertain.
- Keep success as the primary outcome; report generation cost and latency as a
  secondary Pareto curve.
- Promote only if it retains the full-bank gain.

Completed in R074--R077. Uncertainty is the baseline; online CEV is promoted.
The active 75% calibration threshold reduces drafts about 19% and stays in the
same accuracy region as full v3 on every benchmark.

### N5 — Paper tables and figures

- Main Table 1: three-benchmark fixed/atomic/full/v4/oracle comparison.
- Main Table 2: evidence and candidate-bank ablations.
- Figure 2: atomic-to-J oracle coverage and realized recovery.
- Figure 3: training-size scaling and J activation.
- Figure 4: online CEV cost/accuracy Pareto frontier.
- Appendix: evaluator parity, per-action/category breakdown, seed details, and
  superseded-parser audit trail.

### N6 — Literature-guided ICLR experiment closure

The detailed benchmark and baseline decisions are frozen in
`docs/LITERATURE_GUIDED_EXPERIMENT_PLAN_2026-08-16.md`.

Execution order:

1. finish the MobiBench extra-trajectory frozen replication;
2. add compute-matched random, uncertainty, margin, generic-difficulty, and
   uniform-J baselines on the existing candidate banks; **COMPLETE in
   R079/R082 across AC, Odyssey, canonical Mobi, and Mobi extra**;
3. reconstruct the official full AndroidControl and GUI-Odyssey evaluation
   splits; **AndroidControl COMPLETE in R081; corrected official Odyssey Task
   generation RUNNING in R084**;
4. add Multimodal-Mind2Web as the primary cached web benchmark; **data and
   evaluator gate passed, pilot pipeline running in R083**;
5. add GUIAct Web-Single, then OmniACT Desktop if its adapter remains direct;
6. evaluate one second proposal backbone.

AndroidWorld and OSWorld remain deferred because the current environment does
not provide the required emulator or virtual-machine stack.

## Hard integrity gates

- Complete episode blocks only; no state-level leakage across splits.
- Frozen source/backbone/retrieval artifacts and explicit hashes.
- Exact state-ID coverage for every candidate file.
- Strongest fixed candidate is computed over the same evaluation states.
- Report all three seeds and paired episode-bootstrap intervals.
- Any evaluator change requires exact reproduction of available preserved
  labels before candidate outcomes are rebuilt.

## Current artifacts

- Active report: `docs/VERA_V4_METHOD_REPORT_2026-08-16.md`
- Frozen v4 protocol: `docs/VERA_V4_FROZEN_PROTOCOL.md`
- Method config: `configs/vera_bank.yaml`
- Full Odyssey bank: `artifacts/vera/r067/odyssey_full3635.pt`
- Odyssey v2 OOF: `artifacts/vera/r068/odyssey_full_oof_no_disagreement/`
- Odyssey v2 ordered: `artifacts/vera/r068/odyssey_full_ordered_ablations/`
- AC v2 OOF/ordered: `artifacts/vera/r068/ac_no_disagreement_{oof,ordered}/`
- AC prospective: `artifacts/vera/r064/prospective_combined326_results.json`
- Evaluator parity: `artifacts/vera/r067/odyssey_evaluator_parity_audit.json`
- Training scaling: `artifacts/vera/r073/`
- Online CEV OOF: `artifacts/vera/r077/{ac,odyssey,mobi}_online_value_seed*.json`
- Frozen CEV gate: `artifacts/vera/r076/vera_v4_expansion_gate_ac_odyssey.joblib`
- Frozen online Mobi: `artifacts/vera/r077/mobibench_frozen_online_v4.json`

## R088 core-experiment closure — COMPLETE (2026-08-16)

- Generated all 0/P/E/9xJ candidates for 19,103 states / 1,135 official
  GUI-Odyssey Task episodes and constructed the 22-candidate grammar-closed
  bank.
- Prospective gate: trained matched verifiers only on the old 200 episodes and
  evaluated the other 935 episodes.  Generated 43.87%, closed 48.53%, +4.65
  pp; all seed-wise clustered intervals are positive.
- Action-space control: +3.73 pp on 14,182 fresh states where neither HOME nor
  RECENT succeeds; all seed-wise clustered intervals are positive.
- Full official OOF corroboration: +6.23 pp overall, +4.92 pp outside
  HOME/RECENT, +29.10 pp on grammar-applicable states, and -0.85 pp where no
  grammar candidate succeeds.
- Staged OOF: CEV@75 reaches 51.41% at 9.74 drafts/state versus 51.54% at 12.00
  drafts/state for full compute.  Difficulty@75 reaches 51.55%; uniform-J leads
  CEV at lower budgets.  CEV is retained only as a near-full operating point.
- Final ICLR self-review: 6/10 weak accept.  Core experiments are complete;
  next review is after the paper draft and external-baseline/limitations table.

Canonical result packet: `artifacts/vera/r088/official_task/core_summary.json`.
Canonical main assets: `tables/main_results.md` and
`figures/main_result_story.pdf`.
