# Experiment Tracker — MemoryGate-CMAE

**Deadline countdown** (auto-update by editing): **27 days** (today: 2026-04-28; ARR cycle close: 2026-05-25 AoE).

## Phase 1: Infrastructure (D1-D5)

- [ ] D1 — Set up working dir under `/gfs/space/private/xb/gui-agent/workspace/prototypes/memorygate-cmae/`. Init `src/`, `scripts/`, `configs/`, `logs/`, `paper/`.
- [ ] D1 — Smoke-test Qwen3-VL-4B-Instruct inference (single screenshot → text output) from `/gfs/space/private/xb/gui-agent/workspace/models/Qwen3-VL-4B-Instruct`. Verify transformers ≥ 4.57.0.dev (model is Qwen3VLForConditionalGeneration).
- [ ] D1 — Clone AndroTMem-Bench harness (or build from scratch if not public yet) and verify a sample task can be replayed end-to-end with a dummy policy.
- [ ] D2 — Implement Q-Former scaffold (4 layers, 12 heads, 8 slots × hidden_dim).
- [ ] D2 — Wire LoRA adapters (rank 16) into Qwen3-VL-4B attention + MLP (target text-tower; leave vision encoder frozen).
- [ ] D2 — Implement structured action decoder (`<ui_action>{...}</ui_action><mem_action>{...}</mem_action>`).
- [ ] D3 — Throughput benchmark: Qwen3-VL-4B + LoRA + rollout on 4×H800, multimodal context ~8k tokens. Target ≥ 0.10 step/s (4B with GQA should exceed this).
- [ ] D3 — Confirm GPU-hour budget for full 4-arm pilot fits in D6-D11 window. Document in `logs/decisions/D3_throughput.md`.
- [ ] D4 — Curate AndroTMem-Bench memory-critical 96-task split (top 25% by step length × cross-screen dependency). Stratify across 10-12 apps.
- [ ] D4 — Generate 2k SFT demonstrations annotated with rule-based memory actions: WRITE at AndroTMem anchors, NOOP elsewhere, EVICT when slots full.
- [ ] D5-D7 — **NEW** [Phenomenon annotation, parallel CPU-only] Tag 60-100 eval tasks across {entity_carryover, constraint_carryover, cross_app_reference, deferred_argument_binding, plan_resumption}. Output `data/phenomenon_tags.json`. Goal: each category has ≥ 10 tasks.
- [ ] D5 — SFT warm-start: 1 epoch on 2k demos, 4×H800. Save checkpoint `ckpt/sft_v1.pt`.
- [ ] D5 — GRPO trainer smoke test: 4 episodes, 1 GRPO update.

**Phase 1 gate**: by end of D5, the system can run a single GRPO update on a real AndroTMem task. If not, flag as RED and reassess scope.

## Phase 2: Pilot (D6-D12)

- [ ] D6-D8 — **Arm 1 (CoMEM-supervised)**: train continuous memory with supervised LoRA on 72 train tasks. Eval on 24-task slice. Log `logs/pilot/comem_supervised/`.
- [ ] D6-D9 — **Arm 2 (RL-no-CMAE)**: GRPO from SFT init, 30k env steps. Standard advantages.
- [ ] D9-D11 — **Arm 3 (RL+CMAE)**: GRPO from SFT init, 30k env steps. CMAE branch-coupled estimator on WRITE actions only.
- [ ] D11 — Eval pass for each arm: success@1 on 24-task slice; record per-task results.
- [ ] D11-D12 — **UPGRADED Slot-drop specificity test** (was: just slot-drop). On all 3 arms × {drop-actual / drop-random / swap-actual / drop-padding}: from successful trajectories, replay each perturbation and record success@1.
  - Expected: drop-actual loss > drop-random loss > swap-actual ≈ drop-padding (small).
  - This is C1' (causal specificity) — primary defense against "slot-drop is just distribution shift" objection.
- [ ] D12 — **DECISION: Green / Yellow / Red.** Write `logs/decisions/D12_pilot_decision.md` with all four metrics:
  - Δ(RL+CMAE, CoMEM-supervised)
  - Δ(RL+CMAE, RL-no-CMAE)
  - Slot-drop loss
  - Train stability (last 3 ckpt eval std)
- [ ] D12 — Notify user with the decision; AUTO_PROCEED if Green.

## Phase 3: Main Run (D13-D22)

**Conditional on Green pilot.**

- [ ] D13-D15 — Scale to 240 train / 80 eval split. Retrain CoMEM-supervised, RL-no-CMAE, RL+CMAE.
- [ ] D16-D18 — Add full-replay upper-bound arm.
- [ ] D17-D19 — Sham-CMAE ablation: train RL with `WRITE → counterfactual against random unrelated slot` (sham). 1 GPU pair in parallel.
- [ ] D17-D19 — Extra-rollout baseline: RL-no-CMAE with 2× group size (matched compute).
- [ ] D19-D20 — Compute-matched comparison and report.
- [ ] D19-D21 — **NEW Token-budget frontier**: on best checkpoints of all 4 arms, evaluate at fixed total context-token budgets {1K, 4K, 16K, 64K, 256K}. Plot frontier curve. (C3' — defense against 262K-context attack.)
- [ ] D20-D22 — **NEW Phenomenon-tagged eval**: re-run all 4 arms' eval, splitting by phenomenon tags from `data/phenomenon_tags.json`. Heatmap arm × phenomenon. (C4 — EMNLP venue-fit.)
- [ ] D22 — **Branch-coupling validity diagnostic**: measure how many steps CRN-coupled branches stay aligned (action token agreement rate decay). Report in appendix.
- [ ] D22 — Variance ablation: 100 saved states, true-CMAE vs uncoupled-CMAE Â variance comparison. (C5, nice-to-have.)
- ~~[ ] D20-D22 — OOD transfer to MemGUI-Bench~~ **CUT** (per IDEA_DEEPER.md analysis: lower priority than C1'/C3'/C4).
- ~~[ ] D22-D23 — Memory-budget K-sweep~~ **CUT** (only K=8 used; K=16 in appendix if time).

## Phase 4: Writing (D17-D27)

- [ ] D17 — Skeleton paper: section headings, claim list, figure list. **Use updated 8-section structure from FINAL_PROPOSAL.md (note-taking framing).**
- [ ] D18-D20 — Methods + experiments draft (rough).
- [ ] D21-D22 — Tables + figures: 4-way main table; slot-drop specificity bar chart; token-budget frontier curve; phenomenon heatmap; sham-CMAE comparison.
- [ ] D22-D24 — Intro + related work + analysis sections. **Related work must include dialogue state tracking and note-taking literature, not just RL memory and GUI agents.**
- [ ] D24-D25 — **NEW Framing rewrite pass**: title/abstract/intro vocabulary audit. Reduce "RL/policy/GRPO" mentions in title+abstract+first paragraph; add "note-taking / structured memory / discourse state / phenomenon analysis." Pick final title from FINAL_PROPOSAL.md candidates.
- [ ] D24-D25 — Appendix: theorem-lite informal proposition, branch-coupling decay diagnostic, training details, additional ablations.
- [ ] D26 — Polish, citation check, ethics + reproducibility statements.
- [ ] D26 — **Internal NLP-flavor proofread**: does the paper read like an EMNLP paper or an RL paper? Aim for the former.
- [ ] D27 — Final formatting + ARR submission **before 5/25 11:59 PM AoE** (allow 24h buffer).

## Risk Log (update as encountered)

| Date | Risk | Severity | Mitigation taken |
|---|---|---|---|
| TBD | | | |

## Decision Log

| Date | Decision | Rationale | File |
|---|---|---|---|
| 4/28 | Commit to MemoryGate-CMAE for EMNLP 2026 main, ARR May | See REVIEW_REPORT.md, FINAL_PROPOSAL.md | refine-logs/FINAL_PROPOSAL.md |
| 4/28 | Skip Anchor-RL detour; go directly to MemoryGate pilot | Reviewer: ceiling too low for main conference | REVIEW_REPORT.md round 2 |
| 4/28 | Backbone = Qwen3-VL-4B-Instruct (local, 4B, 262K context) | User confirmed local availability; 4B fits 4×H800 budget more comfortably than 7B | FINAL_PROPOSAL.md |
| 4/28 | **三个 game-changer 加入主战实验：slot-drop specificity / token-budget frontier / phenomenon-tagged eval；OOD 与 K-sweep 砍掉** | GPT-5.4 二阶评审：不加新模块；加 causal specificity + 长上下文必要性证据 + NLP 现象分析；这三件比 OOD 优先 | idea-stage/IDEA_DEEPER.md |
| 4/28 | **Framing 从"RL paper"改为"multimodal note-taking under bandwidth limits"** | EMNLP venue-fit；标题/摘要/related work 全部 NLP 化；正文方法节仍用 GRPO 但不放 headline | FINAL_PROPOSAL.md (EMNLP-flavored framing 节) |
| 4/28 | Two-op action space (WRITE/EVICT) only | Reviewer warning: AgeMem-style 5-op is "rename" | FINAL_PROPOSAL.md |
| 4/28 | Theorem-lite informal only (appendix) | Time pressure | FINAL_PROPOSAL.md |
| 4/28 | OOD transfer is nice-to-have, not load-bearing | EXPERIMENT_PLAN.md priority list | EXPERIMENT_PLAN.md |

## Daily Standup Template

For internal use during the 27 days. Update at end of each day.

```
Day N (YYYY-MM-DD)
  Done: ...
  Blocked: ...
  Tomorrow: ...
  GPU-hours used today: ... / 96 total day-budget (4 GPU × 24 hr)
  Risk flags: ...
```

## Submission Checklist (D26-D27)

- [ ] Anonymized PDF (no author names, affiliations, links to non-anonymous repos)
- [ ] References complete (no anonymous refs)
- [ ] Ethics statement (memory of user-screen contents — discuss privacy)
- [ ] Reproducibility statement (compute, seeds, hyperparameters disclosed)
- [ ] Limitations section (in main text, mandatory at ARR)
- [ ] License-compatible model use (Qwen3-VL-4B-Instruct license — verify in model README; Qwen3 series is typically Apache 2.0)
- [ ] Compute disclosure (4×H800 × ~25 days ≈ 2,400 GPU-hr)
- [ ] Targeted conference: **EMNLP 2026 main** selected (binding)
- [ ] Submission ID recorded in this tracker
