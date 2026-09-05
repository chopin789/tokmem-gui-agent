# ICLR Self-Review and Adjustment Log

Date started: 2026-08-16

This file records local, adversarial ICLR-style reviews after each experiment
block. No review score is used as an experimental stopping criterion; the
predeclared evidence gates in `refine-logs/EXPERIMENT_PLAN.md` control claims.

## Round 1 — Pre-core-experiment review

**Recommendation:** 5/10, weak reject (confidence 4/5).

### Evidence already strong

- Grammar closure improves matched generated-bank verification on three mobile
  benchmarks, with all nine seed-level clustered intervals positive.
- The added grammar candidates require no model decoding.
- CEV saves roughly 18--19% of model drafts while remaining close to full
  compute on the current three-benchmark package.

### Load-bearing weaknesses

1. The 3,635-state Odyssey result is a development subset, not the full
   official Task split.
2. The original Odyssey prompt omitted HOME/RECENT. A reviewer may interpret
   closure as repairing an incomplete action space rather than a general
   verification contribution.
3. The long R001--R087 development history creates adaptivity risk on reused
   benchmarks.
4. All headline proposal drafts currently come from one Qwen3-VL-4B backbone.
5. Evidence is offline exact-step success; executable task success is absent.
6. CEV ties strong simple allocation baselines on aggregate and should remain
   secondary.

### Required adjustment

Run the full corrected official GUI-Odyssey Task split with frozen train-only
retrieval and explicit generated-versus-closed comparisons. Report HOME/RECENT
and non-HOME/RECENT strata separately. Then conduct a new review before choosing
one independent generality block: second backbone or executable task success.

### Claim discipline

- Do not call a HOME/RECENT-only improvement evidence for general grammar
  closure.
- Do not claim universal superiority for CEV over uniform-J or difficulty.
- Keep failed FAV transfer as bounded negative evidence.

## Design checkpoint — Main-table-first story

**Presentation score:** 6/10, borderline clarity; **paper recommendation remains
5/10 weak reject** until R088 supplies official prospective evidence.

### What improved

- The primary effect is now auditable as matched generated-bank versus
  grammar-closed percentage-point gain, instead of being buried among many
  VERA variants.
- The provisional main figure joins the method path, cross-benchmark gains,
  mechanism localization, and the compute-matched frontier.
- The plot exposes that Uniform-J can beat CEV at low budgets, preventing the
  visual from implying unsupported universal dominance.

### Reviewer objections to the first draft

1. The initial method panel was too text-dense and the gain legend occluded a
   benchmark row.
2. A conditional `grammar_applicable` gain can look cherry-picked without the
   corresponding no-target stratum.
3. The current Odyssey row is still a development preview and must not appear
   as an official main result.

### Implemented adjustment

- Simplified the method panel to one cheap path and one CEV branch, moved all
  gain values beside endpoints, and retained the no-target control bars.
- Added automatic artifact detection: once R088 finishes, the table and figure
  replace the Odyssey development gain with the frozen fresh-935-episode result
  and label official OOF mechanism/efficiency evidence separately.
- Added an explicit provisional footer so screenshots of the current figure
  cannot be mistaken for the final submission asset.

## Round 2 — R088 prospective-effectiveness review

**Recommendation:** 6/10, weak accept (confidence 4/5), pending the
compute-matched OOF block.

### Raw evidence reviewed

- Protocol: train both matched frozen verifiers only on the old 200 Odyssey
  development episodes; evaluate once on the other 935 official Task episodes
  (15,468 states), with no target calibration.
- Generated bank: 43.87% mean success over seeds 17/29/43.
- Grammar-closed bank: 48.53% mean success, a paired **+4.65 pp**.
- Seed-level paired gains are +4.68, +4.49, and +4.79 pp; their episode-cluster
  95% intervals are [4.12, 5.27], [3.92, 5.07], and [4.23, 5.37] pp.
- On the 14,182 states where neither HOME nor RECENT is a successful target,
  the mean gain remains **+3.73 pp**.  The three intervals are [3.15, 4.37],
  [2.96, 4.17], and [3.31, 4.52] pp.
- HOME/RECENT-successful states contribute a larger +14.80 pp, but comprise
  only 1,286/15,468 fresh states and do not explain the non-HOME/RECENT gain.

### Reviewer judgment

The primary objection from Round 1 is resolved.  This is a prospectively held
out, official-scale effect, and the non-HOME/RECENT control prevents the result
from being dismissed as merely repairing two omitted navigation commands.  The
most defensible headline is now: grammar-closed test-time verification improves
a matched generated-candidate verifier by 4.65 pp on fresh official Odyssey,
with 3.73 pp retained outside the HOME/RECENT repair stratum.

### Remaining objections and adjustment

1. This is offline exact-step success, not executable task success; state that
   scope in the abstract, table caption, and limitations.
2. The verifier comparison is the causal method comparison; oracle expansion
   from 53.42% to 70.86% is diagnostic headroom and must not be presented as
   realized performance.
3. The compute claim is not yet reviewed.  Keep it secondary until official
   OOF CEV, uniform-J, difficulty, random, and full-bank results are available.
4. Checkpoint robustness would be useful but is not load-bearing for the
   primary claim, which already has matched positive results on Odyssey,
   AndroidControl, and MobiBench.  Do not delay or dilute the main table with an
   under-specified checkpoint-only run.

### Official OOF corroboration added after the prospective decision

The full 1,135-episode Task OOF comparison gives 45.59% for the generated bank
and 51.81% for the closed bank, or **+6.23 pp** across seeds.  Excluding
HOME/RECENT-successful states retains +4.92 pp.  The mechanism is concentrated:
grammar-applicable states gain +29.10 pp, while states with no successful
grammar candidate lose 0.85 pp.  This strengthens the net-effect and
not-HOME-only conclusions, but it also requires explicit collateral-harm
reporting; the paper must not say closure is harmless on every state stratum.

## Round 3 — Core-experiment completion review

**Recommendation:** 6/10, weak accept (confidence 4/5).

### Evidence package

- Fresh official Odyssey: 43.87% generated versus 48.53% closed, **+4.65
  pp**, with the conservative seed-wise clustered-CI envelope [3.92, 5.37].
- Cross-benchmark matched gains: +2.18 pp on AndroidControl-High and +7.37 pp
  on MobiBench extra; every reported seed-wise clustered interval is positive.
- Full official Odyssey OOF: +6.23 pp overall and +4.92 pp outside successful
  HOME/RECENT states.  The no-grammar-target stratum is -0.85 pp and is shown in
  the main figure.
- CEV@75: 51.41% versus 50.47% for the cheap bank and 51.54% for full compute,
  using 9.74 rather than 12.00 drafts/state (18.8% reduction).
- Matched allocation boundary: difficulty@75 is 51.55% (+0.14 pp over CEV),
  while uniform-J leads CEV by 0.29--0.38 pp at the lower tested budgets.

### Final reviewer judgment

The primary empirical contribution is now credible: it is prospective on the
largest split, replicated across three mobile benchmarks, paired under matched
verifier protocols, and survives the action-space-repair control.  This moves
the work from the Round-1 weak-reject range to weak accept.

The compute component is useful systems evidence but not a standalone
algorithmic win.  The paper should describe CEV as one near-full operating
point and keep the complete frontier visible; it must not claim that learned
adaptive allocation beats simple matched allocation.  Remaining limitations
are offline exact-step evaluation, one policy architecture/checkpoint family,
and small collateral harm on no-target states.  These constrain wording but do
not require another core experiment for the current claim.

### Implemented final adjustment

- The main table is led by bold percentage-point gains and paired CI envelopes.
- The main figure shows the method path, three matched gains, the positive
  non-HOME/RECENT control, the -0.85 pp no-target boundary, and the complete
  compute-matched frontier.
- Checkpoint robustness is recorded as follow-up rather than mislabeled as a
  second-backbone experiment; executable success remains an explicit
  limitation because the environment is unavailable.
