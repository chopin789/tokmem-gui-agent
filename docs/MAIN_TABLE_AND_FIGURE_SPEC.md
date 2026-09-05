# Main-table-first story for VERA

Date: 2026-08-16

## One-sentence paper story

GUI test-time scaling works when the proposal bank is **closed over cheap GUI
actions**, a shared verifier selects among the resulting candidates, and
expensive joint-memory proposals are generated only when their counterfactual
expansion value is high.

The paper should make two claims and no more:

1. grammar closure improves a matched generated-bank verifier by positive
   percentage points across benchmarks;
2. CEV is a practical near-full operating point that reduces decoded drafts;
   it is not a claim of superiority over every compute-matched allocation.

## What the three local ICLR references imply

| Reference | Main-table / main-figure lesson | Decision for VERA |
|---|---|---|
| Scaling Test-Time Compute (ICLR 2025 Oral) | Its summary figure puts the compute frontier and the headline comparison together, annotates gains directly, and uses compute-matched curves rather than a method-only cartoon. | Put accuracy--draft curves in the main figure and annotate retained accuracy / saved drafts. |
| UGround (ICLR 2025 Oral) | Figure 1 combines cross-platform examples with a compact breadth/result view; the experimental tables keep the planner fixed and expose benchmark-specific gains. | Combine a compact proposal-bank schematic with cross-benchmark gain bars; keep controlled same-backbone comparisons in the main table. |
| OS-ATLAS (ICLR 2025 Spotlight) | Figure 1 communicates operating modes plus breadth, while Tables 4--5 expose Type, Grounding, and SR rather than only one aggregate. | The final table should add Type and Grounding diagnostics when the official evaluator supports them, but `Delta pp` in step success remains the visual anchor. |

Local sources: `literature/iclr_method_refs/`.

## Main table: required structure

The main table is a two-panel table with one row per official benchmark split.
The first panel is load-bearing; the second panel validates the efficiency
claim without competing with it.

### Panel A: effectiveness

| Dataset / split | States (episodes) | Best fixed | Generated-bank verifier | Grammar-closed verifier (ours) | **Gain (pp)** | Paired 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| GUI-Odyssey Task, fresh official | 15,468 (935) | report | 43.87 +/- 0.09 | 48.53 +/- 0.17 | **+4.65** | all seedwise CIs positive |
| AndroidControl-High | 7,708 (1,412) | report | report | report | **+2.18** provisional | all seedwise CIs positive |
| MobiBench extra trajectories | 2,387 (375) | report | report | report | **+7.37** provisional | all seedwise CIs positive |

Rules:

- the headline comparison is always matched generated bank versus
  grammar-closed bank;
- `Gain (pp)` is bold and directly adjacent to the two rates it subtracts;
- report mean plus/minus seed standard deviation in the rate columns and a
  paired episode-cluster interval for the difference;
- distinguish official held-out, OOF, and transfer rows with explicit split
  labels; do not pool them into an unqualified average;
- external published methods belong in a separate block and never share a
  column with a different evaluator/subset.

### Panel B: adaptive compute

| Dataset / split | Cheap bank | CEV@75% | Full bank | Gain over cheap (pp) | Drafts / state | Draft reduction |
|---|---:|---:|---:|---:|---:|---:|
| Each main split | report | report | report | **report** | report | report |

CEV@75% is the prespecified summary operating point. The full 0/10/25/50/75/100
frontier and compute-matched random, uncertainty, difficulty, and uniform-J
baselines remain visible in the main figure or the immediately following
figure.

On official Odyssey OOF, CEV@75 reaches 51.41% versus 51.54% for full compute
while reducing drafts by 18.8%.  Difficulty reaches 51.55% at the same budget,
and uniform-J leads CEV at the lower tested budgets.  Therefore this panel is a
cost/accuracy operating-point result, not an adaptive-allocation win.

## Main figure: 2 by 2 result-centric layout

### (a) Structured test-time scaling

Show one left-to-right decision path:

`GUI state -> {0, P, E} -> zero-decoding grammar closure -> shared verifier`

The CEV gate branches from cheap evidence to nine expensive joint-memory
proposals only when their predicted counterfactual value is high. This panel
must communicate the actual cost partition: grammar actions require zero model
decoding; joint-memory proposals do.

### (b) Cross-benchmark point gains

Use horizontal dumbbells from the matched generated-bank verifier to the
grammar-closed verifier. Print `+x.xx pp` at every endpoint. Order rows by a
fixed benchmark order, not by effect size. Include uncertainty, states, and
episodes in the caption/table rather than overcrowding the plot.

### (c) Where the gain comes from

Use the prospective official Odyssey decomposition because it answers the
load-bearing alternative explanation directly: all fresh states (+4.65 pp),
HOME/RECENT-successful states (+14.80 pp), and the 14,182 remaining states
(+3.73 pp).  Show seed-wise episode-cluster confidence bounds.  The positive
non-HOME/RECENT result is the important control; the larger navigation recovery
is mechanism evidence rather than the whole explanation.

### (d) Accuracy--compute frontier

Plot improvement over the cheap bank against decoded drafts per state. Show CEV
against compute-matched random, generic difficulty, and uniform-J allocation.
Mark the 75% operating point and the full-bank endpoint. The final paper should
show per-benchmark curves in the appendix and may show an unweighted
cross-benchmark mean in the main figure only when every constituent curve is
also reported.

## Experiment-to-asset contract

- R088 has replaced the 200-episode Odyssey development preview with the frozen
  935-episode official Task result and supplied the HOME/RECENT control.
- The same result JSON must feed the main table and panels (b)--(d).
- A second backbone adds a table block; it does not add another main-figure
  panel unless it changes the central conclusion.
- Negative CEV results remain visible. Do not claim universal dominance if a
  compute-matched baseline wins at an individual budget.
- Every displayed number must be generated by a script from a named result
  artifact. No hand-entered result values in LaTeX.

## ICLR reviewer gate after this redesign

This redesign improves clarity but does not itself close the empirical gap.
The story becomes defensible only if the prospective official Odyssey gain is
positive, not driven solely by HOME/RECENT actions, and the efficiency frontier
is competitive with compute-matched allocation baselines. If any of those
conditions fails, narrow the claim in the title/abstract rather than hiding the
failure in an appendix.
