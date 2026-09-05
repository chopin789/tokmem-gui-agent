# Literature-Guided Experiment Plan for VERA-Bank-v4

Date: 2026-08-16

## Decision

The strongest paper framing is no longer merely "memory-source arbitration."
VERA should be presented as **structured test-time scaling for GUI agents**:

- memory interventions alter the proposal distribution;
- the shared verifier estimates candidate action success;
- Counterfactual Expansion Value predicts whether additional structured
  proposals contain success unavailable to the cheap atomic bank;
- Candidate-Prior Transport repairs verifier priors under domain shift.

This framing directly connects the method to adaptive test-time compute while
retaining the GUI-specific contribution: the additional computation is not
generic repeated sampling, but a structured bank of procedural, episodic, and
joint memory interventions.

The current positive results establish the mechanism. To turn them into an
ICLR-complete empirical package, the highest-priority gaps are:

1. official full-split results instead of development-sized subsets;
2. at least one cached web benchmark, because all current main benchmarks are
   mobile;
3. strict compute-matched adaptive-expansion baselines;
4. a second proposal backbone or checkpoint family;
5. standard decomposition into action type, grounding, and overall step
   success, plus gate/verifier diagnostics.

## What the three selected papers teach us

### Scaling test-time compute optimally — ICLR 2025 Oral

The paper compares alternative ways of spending the same generation budget,
including Best-of-N, majority selection, beam search, and lookahead search. It
reports performance across several budgets and separates oracle difficulty from
model-predicted difficulty.

Implications for VERA:

- candidate count alone is not enough; report generated tokens, latency, and
  verifier/gate overhead as well;
- every CEV point needs random, uncertainty, margin, and uniform candidate
  allocation at the same realized budget;
- include an oracle expansion upper bound to show remaining gate regret;
- stratify results by empirical difficulty, atomic confidence, action type,
  and candidate disagreement;
- emphasize that CEV uses three already-required atomic drafts, avoiding the
  expensive pre-estimation procedure used by generic difficulty routing.

### OS-ATLAS — ICLR 2025 Spotlight

OS-ATLAS evaluates full standard splits across mobile, web, and desktop. It
reports action-type accuracy, grounding accuracy, and step success, uses both
zero-shot OOD and supervised settings, and includes two backbones and
component-isolating ablations.

Implications for VERA:

- the existing AndroidControl and GUI-Odyssey subsets should be expanded to
  official full evaluation splits;
- results should report Type, Grounding, and Step Success rather than only the
  final exact-action score;
- one web benchmark is load-bearing for a general GUI-agent claim;
- a second generator is more valuable than adding another classifier feature;
- benchmark evaluator parity and ambiguous annotations must be audited.

### UGround — ICLR 2025 Oral

UGround uses six benchmarks spanning grounding, cached offline agent
evaluation, and live evaluation. Its offline suite includes
Multimodal-Mind2Web, AndroidControl, and OmniACT. It fixes the planner while
changing the grounding module, reports training-data scaling, and manually
decomposes failures into planning and grounding errors.

Implications for VERA:

- cached offline evaluation is fully acceptable when it is broad and uses
  standard protocols;
- controlled same-backbone comparisons should remain the primary causal
  evidence;
- add a manual failure taxonomy separating proposal failure, verifier
  misranking, CEV under-expansion, and evaluator ambiguity;
- retain the existing training-size curve and extend it with bank-size and
  compute-budget curves.

## Benchmark selection without simulators

| Priority | Benchmark | Platform | Offline? | Fit to VERA | Decision |
|---|---|---:|---:|---|---|
| P0 | AndroidControl High and Low, official full test split | Mobile | Yes | Same action schema and cached histories; standard published reference numbers exist | Keep as a main benchmark and expand beyond the current 2,000-state subset. |
| P0 | GUI-Odyssey official Task, App, and Device splits | Mobile | Yes | Directly tests task/app/device shift and has history-aware action prediction | Keep Task as main; add frozen App and Device OOD evaluation. Random is optional if compute permits. |
| P0 | Multimodal-Mind2Web | Web | Yes | Cached screenshots, golden trajectories, histories, and cross-task/site/domain splits match candidate verification well | Add as the first new cross-platform benchmark. This is the best next benchmark. |
| P0 | MobiBench extra trajectories | Mobile | Yes | Already running and valuable for frozen replication | Finish, but describe it as within-benchmark extension rather than a fourth independent benchmark. |
| P1 | GUIAct Web-Single | Web | Yes | Only 1,410 test samples, standard action/grounding metrics, inexpensive cross-platform stress test | Add after Multimodal-Mind2Web or in parallel with full-split reconstruction. |
| P1 | OmniACT Desktop | Desktop | Yes | Static screenshots and gold PyAutoGUI programs provide desktop coverage | Use first-action evaluation for direct VERA compatibility; full-script evaluation is optional. |
| P1 | ScreenSpot-v2 or ScreenSpot-Pro | Mobile/Web/Desktop | Yes | Cheap and standard, but primarily isolates grounding and has weak episodic context | Appendix diagnostic, not a main method benchmark. |
| P2 | Android in the Wild | Mobile | Yes | Huge trajectory dataset with official OOD splits and offline action matching | Use only with an established standard subset/protocol; do not introduce another custom slice. |
| Deferred | AndroidWorld | Mobile | No | Requires Android emulators and app setup | Defer. |
| Deferred | OSWorld | Desktop | No | Requires virtual machines and live application state | Defer. |
| Deferred | WebArena / VisualWebArena | Web | No | Requires live or resettable browser environments | Defer until environment support exists. |

### Recommended final benchmark package

The main paper should target the following five evaluation blocks:

1. full AndroidControl High, with Low as a secondary setting;
2. GUI-Odyssey Task plus frozen App and Device shifts;
3. MobiBench canonical plus the extra-trajectory frozen evaluation;
4. Multimodal-Mind2Web Cross-Task, Cross-Website, and Cross-Domain;
5. GUIAct Web-Single or OmniACT Desktop as a low-cost fifth benchmark.

This gives mobile and web coverage without any emulator. OmniACT can add
desktop coverage if its action adapter is completed cleanly.

## Baseline selection

### Group A — controlled same-backbone baselines

These are the primary comparisons because they isolate VERA from generator
quality.

1. `0`: Qwen3-VL-4B without memory.
2. `P`: procedural memory only.
3. `E`: episodic memory only.
4. every fixed joint intervention, with the strongest fixed candidate selected
   on validation/calibration data rather than the test outcomes;
5. atomic oracle and full-bank oracle as non-deployable headroom references;
6. atomic-only VERA, full-compute VERA, and online CEV VERA.

### Group B — compute-matched allocation baselines

At expansion budgets of 0%, 25%, 50%, 75%, and 100%, compare:

1. random state expansion;
2. atomic-score uncertainty;
3. top-two atomic score margin;
4. predicted atomic failure or generic difficulty;
5. uniform/random J-subset allocation at the same average draft count;
6. CEV expansion;
7. oracle budgeted expansion, which expands states with known J-only rescue in
   hindsight and serves only as an upper bound.

All methods must be matched by actual generated drafts. The paper should also
report total output tokens, generation wall time, gate/verifier latency, and
end-to-end cost.

### Group C — selector and verifier baselines

1. random candidate selection;
2. canonical-action majority vote or self-consistency;
3. proposer token likelihood, where available;
4. Qwen3-VL self-verification over the realized candidates;
5. source-only routing without proposal content;
6. twelve independent source verifiers versus the shared verifier;
7. logistic regression or a small MLP using the same features, to show that the
   result is not only an ExtraTrees artifact.

### Group D — external GUI-agent references

On common official splits, include published or re-run results for:

- Qwen2-VL / Qwen2.5-VL at comparable scale;
- SeeClick and UGround for grounding-centric comparisons;
- OS-Atlas-4B/7B for action-model comparisons;
- one recent strong open GUI agent such as UI-TARS or ShowUI when its checkpoint
  and evaluator are compatible.

External numbers must be separated from controlled re-runs. A published number
using a different subset or evaluator must not be placed in the same comparison
column as a VERA result.

## Required experiment matrix

### E1 — full standard splits

- AndroidControl: full official High test; Low as auxiliary.
- GUI-Odyssey: full Task, then frozen App and Device.
- Report state count, episode count, app count, and exact evaluator version.
- Reproduce at least one published baseline result before evaluating VERA.

### E2 — compute-normalized frontier

- Budgets: 0/25/50/75/100% J expansion.
- Baselines: random, uncertainty, margin, generic difficulty, uniform J subset,
  CEV, and oracle.
- Metrics: success, drafts/state, output tokens/state, seconds/state, verifier
  overhead, and area under the accuracy-cost curve.
- Plot each benchmark separately and a normalized mean curve.

### E3 — gate and verifier diagnostics

- Candidate verifier: AUROC, AUPRC, Brier score, calibration error, top-1
  selection regret, and success-versus-score bins.
- CEV gate: AUROC/AUPRC, precision and recall for J-only rescue, missed rescue
  count, wasteful expansion count, and regret to the oracle budget gate.
- Break down by action type, app, episode length, visual density, atomic margin,
  and benchmark shift.

### E4 — cross-platform cached web benchmark

- Use Multimodal-Mind2Web's official Cross-Task, Cross-Website, and
  Cross-Domain test splits.
- Generate the same atomic and joint intervention bank using only the cached
  observation and permitted history.
- Freeze the mobile-trained verifier/gate for a zero-shot diagnostic, then run
  episode/task-disjoint OOF training for the primary result.
- Report element accuracy, operation F1, and step success or the benchmark's
  official combined metric.

### E5 — component isolation

- atomic bank versus full bank;
- no transport, global calibration, and Candidate-Prior Transport;
- no gate/full bank, random gate, uncertainty gate, generic difficulty gate,
  and CEV;
- source-only, no-UI, no-memory-state, no-action-syntax, no-geometry, and full
  verifier evidence;
- shared verifier versus independent candidate verifiers.

### E6 — second proposal backbone

Use one additional open checkpoint in the 4B--8B range. Preferred order:

1. a larger Qwen3-VL checkpoint, because the action format and memory adapters
   require the least change;
2. OS-Atlas-7B or Qwen2.5-VL-7B if the memory intervention interface can be
   adapted without changing VERA's decision rule.

The required comparison is base policy, strongest fixed intervention, atomic
VERA, and full/CEV VERA. One complete benchmark plus one frozen transfer block
is sufficient for the backbone claim.

### E7 — qualitative and manual error analysis

Sample at least 50 failures per main benchmark and assign each to exactly one
primary cause:

1. no correct action exists in the full bank;
2. correct action exists but the verifier misranks it;
3. J contains the rescue but CEV does not expand;
4. the selected action is semantically valid but rejected by the evaluator;
5. annotation or task ambiguity.

Also include positive cases where atomic candidates disagree and a joint
intervention repairs the action.

## Existing evidence that should be retained

- three-benchmark episode-disjoint gains;
- full-bank versus atomic-only gain;
- frozen prospective AndroidControl evaluation;
- frozen cross-domain failure and prior-transport recovery;
- online CEV accuracy-cost frontier;
- monotone Odyssey training-size curve;
- evaluator parity audit and paired episode bootstrap.

These already cover mechanism validity and statistical robustness. The new
experiments should broaden standardization, compute matching, and platform
coverage rather than replace the current evidence.

## Run order

1. Finish R078 and report it as MobiBench within-domain frozen replication.
2. Run compute-matched gates and verifier diagnostics on the existing three
   banks; this needs no new candidate generation.
3. Expand AndroidControl and GUI-Odyssey to official full splits.
4. Build Multimodal-Mind2Web as the new cross-platform target.
5. Add GUIAct Web-Single; add OmniACT Desktop if the adapter remains clean.
6. Run the second-backbone experiment after the benchmark/evaluator pipeline is
   frozen.

## Paper-facing table and figure plan

- Table 1: full standard benchmark comparison, grouped into controlled and
  external baselines.
- Table 2: atomic/full/CEV and component ablations.
- Table 3: frozen cross-domain and OOD transfer.
- Figure 1: method overview as structured adaptive test-time scaling.
- Figure 2: accuracy versus drafts, tokens, and wall time.
- Figure 3: CEV recovery/waste/regret by difficulty and action type.
- Figure 4: data-scale and candidate-bank-scale curves.
- Appendix: evaluator parity, full per-split results, confidence intervals,
  calibration plots, and failure cases.

