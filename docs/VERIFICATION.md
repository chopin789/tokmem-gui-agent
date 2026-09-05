# Workspace Verification

Verification date: 2026-08-16 UTC.

## Method implementation

- `PYTHONPATH=src python -m pytest -q`: **103 passed**.
- `python -m compileall -q src tests scripts`: passed.
- The suite covers the preserved CUMA API plus VERA candidate banks, grammar
  closure, candidate-valid masks, staged expansion, clustered summaries,
  Mind2Web evaluation, typed factor construction, and Factorized Action
  Verification donor composition, source-only frozen transfer, and the pooled
  Cross-Website decision rule.
- R085's three-benchmark staged runs, R086's three-seed FAV development runs,
  and R087's frozen three-seed Cross-Website gate all produced complete
  state-aligned outputs.

## Copy integrity

- Recursive comparison found that `legacy/episodic/` preserves the H100 source
  and additionally closes its referenced `trajectory_images/` asset dependency;
  no copied source file differs.
- Recursive `diff -qr` found no difference for the procedural `scripts/`,
  `experiments/bank12/`, and `experiments/tokmem/` copies.
- Source/copy integrity details remain recorded in `SOURCE_INVENTORY.md`.

## Source preservation

- `/gemini/space/private/xb/gui-agent` remains preserved and unchanged.
- `/gemini/space/private/xb/guizhouh100/gui-agent` was only read and copied.
- No source file was moved, renamed, deleted, or edited.

## Method-review status

The support-closure refinement completed four consistent review rounds:
`7.6 REVISE -> 7.5 REVISE -> 8.4 REVISE -> 8.7 READY`.  The preregistered
Cross-Website FAV gate failed under the unchanged raw-product rule, so FAV is
frozen as a negative boundary study rather than repaired or promoted.  The
reviewer judges VERA-v5 grammar closure, its shared candidate verifier, and the
CEV cost controller method-ready within the bounded offline, simulator-free,
frozen-policy scope; no evidence-critical method experiment remains.

## Experiment-bridge sanity

- Qwen3-VL-4B + QFormer trajectory encoding produced finite
  `[1, 8, 2560]` bfloat16 memory and finite gradients through all trainable
  QFormer paths, with zero frozen-backbone gradients.
- The exact 24-token E object passed DeepStack-aware policy injection and
  produced finite `[1, 244, 151936]` logits.
- H100 peak allocated memory was 8.97 GiB for the injection sanity.
- The 3,396-row retrieval index was rebuilt under the current CLIP version and
  written separately; no legacy index was overwritten.
- A complete 256-step QFormer-only E pilot remained finite and wrote recoverable
  optimizer states every 32 steps. Four inference shards produced and strictly
  merged all 500 AC-HL states with exact global indices and no missing or
  duplicate IDs.
- The 500-state cache gives oracle `{0,P,E}=58.40%` versus `{0,P}=54.40%`.
  Removing E loses 20 successes (+4.00 pp contribution, bootstrap 95% CI
  `[+2.40,+5.80] pp`), distributed across 18 high-level instructions.
- The strict J pilot covers all 56 states where P and E both parse but predict
  different action families. Every row contains all nine gain points under one
  version digest. J* recovers three atomic-oracle failures; fixed `(1,1)` is
  retained only as a baseline.
- Joint v2 restores layer-normalized blocks to frozen atomic RMS values
  (`gamma_P=0.033323`, `gamma_E=1.0`). The v1 scale-mismatch outputs remain
  preserved as failed sanity artifacts and are not used for claims.
- The separately versioned 1,000-state cache gives atomic oracle `56.4%` and
  full oracle `59.0%`; J adds 26 exact successes. The new 500-state half
  independently retains the +2.6 pp J increment.
- Training-time J targets now follow the gain point actually instantiated by
  the controller, and held-out calibration/evaluation use the same point.
  Corrected 1,000-state CUMA reaches `51.37%` with `2.50%` harmful decisions,
  versus fixed P at `50.80%` and `4.60%` harm.
- The complete 2,000-state cache has fixed `P=48.15%`, atomic oracle `53.85%`,
  and full oracle `55.65%`. E adds 55 successes over `{0,P}` and J adds 36 over
  `{0,P,E}`; both paired bootstrap intervals exclude zero.
- The corresponding learned-controller gate fails: null-relative E/J decisions
  are net negative versus P, and a separately motivated P-reference diagnostic
  reproduces the failure. The evidence and stop decision are frozen in
  `docs/CONTROLLER_2000_STOP_REPORT.md`; no original source directory was
  modified during the expansion.
