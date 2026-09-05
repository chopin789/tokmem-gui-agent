# VERA-Bank: Candidate Verification for Memory-Augmented GUI Agents

This is the clean research workspace derived from two preserved GUI-agent
workspaces. The originals remain unchanged:

- `/gemini/space/private/xb/gui-agent`
- `/gemini/space/private/xb/guizhouh100/gui-agent`

The project treats Bank-12 procedural codes and CoMEM-style episodic latents as
complementary policy interventions. Its active method generates an explicit
`0/P/E/9xJ` action bank and verifies the realized candidates with one shared
state-candidate success model. The original CUMA router remains preserved as
the empirical path that led to VERA.

## Layout

```text
configs/                 Method and experiment configurations
docs/                    Positioning, hypotheses, literature, and execution notes
refine-logs/             Full ICLR method-refinement history
src/cuma/                Standalone CUMA method core
tests/                   Unit tests for the utility targets, router, and losses
legacy/procedural/       Copied Bank-12/TokMem code, checkpoints, and results
legacy/episodic/         Copied CoMEM integration assets, indices, logs, and results
external/                Copied benchmark implementations used by the prior work
artifacts/               Versioned caches, indices, oracle reports, and sanity results
```

## Core thesis

Memory source identity is not enough to decide the next GUI action. Retrieved
experience, an abstract procedure, and their joint doses can each help or hurt
depending on the realized proposal. VERA therefore verifies candidate actions,
not merely memory relevance.

## Current method

The frozen primary direction is **VERA-v5: Grammar-Closed Counterfactual
Verification**.  It appends ten fixed legal, zero-decoding mobile actions to
the `0/P/E/9xJ` memory-counterfactual bank and scores generated and closure
candidates with one candidate-conditioned verifier.  CEV remains the secondary
compute controller: the three atomic drafts and grammar closure are always
available, while CEV decides whether to generate the nine expensive joint
drafts.

Across three episode-disjoint seeds, unified grammar closure improves its
matched generated verifier by `+4.09 pp` on GUI-Odyssey, `+2.18 pp` on full
AndroidControl High, and `+7.37 pp` on MobiBench extra.  Every one of the nine
paired clustered intervals is positive.  The staged 75% CEV endpoint reaches
`49.31/52.56/50.66%` on Odyssey/AndroidControl/MobiBench while using
`9.82/9.79/9.71` model drafts per state, approximately 18--19% fewer than full
compute.

The higher-novelty **Factorized Action Verification** extension is now a frozen
boundary study. Six fixed operation/value-to-target donor bindings add 27
unique oracle rescues on Cross-Task and 28 on Cross-Website. FAV gains
`+7/+7/+5` successes on Cross-Task, but unchanged source-trained transfer is
`-1/+1/-1` on Cross-Website and fails its registered headline gate. No target
repair is performed. Independently, the holistic CrossTask-trained 12-bank
verifier transfers at `+3.93 pp` over the strongest fixed Cross-Website
candidate, preserving the general candidate-verification result.

Four rounds of method review conclude at `8.7/10, READY`.  The clean frozen
proposal and complete review record are in
`refine-logs/r086-action-closure/FINAL_PROPOSAL.md` and
`refine-logs/r086-action-closure/REFINEMENT_REPORT.md`.

See `docs/VERA_V5_FROZEN_PROTOCOL.md` for the primary method,
`docs/VERA_R085_GRAMMAR_CLOSURE_REPORT_2026-08-16.md` for the completed mobile
evidence, and `docs/VERA_R086_FACTORIZED_VERIFICATION_REPORT_2026-08-16.md` for
the development result. The frozen fresh-split decision is in
`docs/VERA_R087_CROSS_WEBSITE_FROZEN_REPORT_2026-08-16.md`. VERA-v4 remains the
preserved predecessor in
`docs/VERA_V4_METHOD_REPORT_2026-08-16.md`. Earlier CUMA, MOSAIC, SCOPE-BR, and
stopped closure variants remain documented as decision provenance.

## Quick check

```bash
PYTHONPATH=src python -m pytest -q
PYTHONPATH=src python scripts/audit_odyssey_evaluator.py \
  --result legacy/procedural/experiments/odyssey/base/task_split_fixed/results.json \
  --result legacy/procedural/experiments/odyssey/bank12/task_split_logit/results.json \
  --odyssey-root external/GUI-Odyssey \
  --output artifacts/vera/r067/odyssey_evaluator_parity_audit.json
PYTHONPATH=src python scripts/audit_trajectory_bank.py \
  --prefix legacy/episodic/data/trajectory_db/ac_traj \
  --image-dir legacy/episodic/data/trajectory_images
```

The historical CUMA proposal is in `refine-logs/FINAL_PROPOSAL.md`; it is kept
for provenance. Copy scope is documented in `docs/SOURCE_INVENTORY.md`, and the
latest idea-selection outcome is in `IDEA_REPORT.md`.
