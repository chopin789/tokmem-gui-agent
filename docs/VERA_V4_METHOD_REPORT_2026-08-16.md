# VERA-Bank-v4: Shift-Aware Verification with Counterfactual Bank Expansion

Date: 2026-08-16

## Outcome

The active method is **VERA-Bank-v4**. It keeps v3's shared realized-candidate
verifier and shift-triggered Candidate-Prior Transport, then adds a
**Counterfactual Expansion Value (CEV)** gate. The gate predicts whether the
nine joint `J` interventions contain success unavailable to the atomic
`{0,P,E}` bank. It sees only atomic proposals and scores, so it can decide
whether to generate J before any J feature exists.

The main online protocol fixes a `0.75` expansion budget on complete
calibration episodes, converts it to a CEV-score quantile, and applies the
resulting threshold independently to every target state. It therefore does not
rank, batch, or inspect future target states.

| Benchmark | Strongest fixed | VERA-v4 online CEV | Gain | Mean J expansion | Draft reduction |
|---|---:|---:|---:|---:|---:|
| AndroidControl-high, nested OOF | P 48.15% | **50.83 +/- 0.10%** | **+2.68 +/- 0.10 pp** | 74.63% | 19.03% |
| GUI-Odyssey, nested OOF | 0 39.94% | **45.13 +/- 0.14%** | **+5.18 +/- 0.14 pp** | 75.31% | 18.51% |
| MobiBench, nested OOF | J(1,0.5) 49.37% | **53.92 +/- 0.13%** | **+4.56 +/- 0.13 pp** | 74.09% | 19.43% |

Every seed-wise episode-bootstrap lower bound against the strongest fixed
candidate is positive. Against the full-compute v3 endpoint, v4 changes mean
success by `+0.083`, `-0.028`, and `+0.211 pp` on AC, Odyssey, and Mobi. These
small paired differences are not significant; the contribution is that the
same accuracy region is reached with roughly one fifth fewer generated drafts.

At the more aggressive `0.50` calibration budget, v4 reduces drafts by about
37% and remains strongly above the best fixed candidate on all three domains:
AC `+2.60 pp`, Odyssey `+4.97 pp`, and Mobi `+3.92 pp`.

## Method

### 1. Atomic and joint intervention bank

For state `s`, the policy can realize three atomic drafts,

`A(s) = {a_0, a_P, a_E}`,

and nine joint drafts,

`J(s) = {a_(g_P,g_E) : g_P,g_E in {0.25,0.5,1.0}}`.

The joint drafts are ordinary generated actions. There is no outcome-selected
`J*` at inference.

### 2. Shared candidate verifier

One balanced ExtraTrees verifier estimates exact-action success for every
realized candidate. It uses state context, proposal semantics, action syntax,
accessibility geometry, and source/gain identity. The frozen representation
removes the eight hand-designed cross-candidate disagreement scalars.

The model has 400 trees, `max_features=0.05`, and leaf size 2. Candidate
parameter sharing is the load-bearing mechanism established by v2.

### 3. Shift-triggered Candidate-Prior Transport

On complete calibration episodes, candidate `c` receives the log-odds offset

`delta_c = logit((successes_c+1)/(states+2)) - logit(mean verifier_score_c)`.

The mean absolute offset over twelve candidates is the domain-shift statistic.
If it exceeds `0.25`, all target scores receive their candidate-specific
offset; otherwise inference preserves the original scores. This layer repairs
the frozen AC+Odyssey-to-Mobi prior collapse while leaving low-shift AC and
Odyssey decisions unchanged.

### 4. Counterfactual Expansion Value

The source-training target is

`z(s) = 1[max_{j in J} y_j > max_{a in A} y_a]`.

Thus CEV asks a generation decision, not an action-selection question: does
the joint bank contain a success that no atomic intervention contains?

The gate uses 194 pre-J features:

- the three atomic verifier scores and their margin statistics;
- three pairwise atomic-proposal cosine agreements;
- parsed syntax for the three atomic actions;
- atomic accessibility geometry.

It is a balanced 200-tree ExtraTrees model with `max_features=0.5` and leaf
size 5. No joint proposal, joint score, outcome, or future target state enters
the gate.

On calibration episodes, `tau` is the `(1-B)` quantile of CEV scores for a
fixed budget `B=0.75`. At each later state:

1. generate and verify `0/P/E`;
2. if `CEV(s) < tau`, execute the best atomic candidate;
3. otherwise generate the nine J candidates and select the best verified
   candidate over all twelve.

The expected number of generated drafts is `3 + 9*r`, where `r` is the actual
online expansion rate. The full bank uses 12 drafts.

## Three-benchmark evidence

### Online CEV versus strongest fixed

| Benchmark | Seed 17 | Seed 29 | Seed 43 | Mean gain | Seed-wise 95% episode-bootstrap intervals |
|---|---:|---:|---:|---:|---|
| AC | 1015/2000 | 1016/2000 | 1019/2000 | **+2.68 pp** | `[+1.85,+3.36]`, `[+1.87,+3.45]`, `[+2.01,+3.64]` |
| Odyssey | 1641/3635 | 1645/3635 | 1635/3635 | **+5.18 pp** | `[+3.98,+6.44]`, `[+4.17,+6.47]`, `[+3.79,+6.28]` |
| Mobi | 425/790 | 427/790 | 426/790 | **+4.56 pp** | `[+1.87,+7.08]`, `[+2.10,+7.29]`, `[+1.84,+7.22]` |

The exact summaries are under `artifacts/vera/r077/*_online75_best.json`.

### Cost/accuracy curve

| Expansion calibration budget | AC success | Odyssey success | Mobi success | Nominal draft reduction |
|---:|---:|---:|---:|---:|
| 0% (atomic verifier) | 50.63% | 43.50% | 51.18% | 75.0% |
| 50% online CEV | 50.75% | 44.92% | 53.29% | about 37% |
| 75% online CEV | **50.83%** | **45.13%** | **53.92%** | about 19% |
| 100% (full v3 bank) | 50.75% | 45.15% | 53.71% | 0% |

CEV is not merely an uncertainty heuristic. At the 75% batch-matched budget,
learned value gating beats atomic-score uncertainty gating by `+0.12 pp` on
AC, `+0.20 pp` on Odyssey, and `+0.38 pp` on Mobi. The online quantile version
then reproduces the same region without target-batch ranking.

## Scaling law for learning joint utility

The final Odyssey train/calibration/test partition was held fixed while only
the prefix of the 120-episode training block changed.

| Used train episodes | States | Mean success | Gain vs final-block best fixed |
|---:|---:|---:|---:|
| 12 (10%) | 237 | 39.44% | +1.96 pp |
| 30 (25%) | 533 | 40.95% | +3.47 pp |
| 60 (50%) | 1,046 | 41.50% | +4.01 pp |
| 90 (75%) | 1,592 | 41.95% | +4.47 pp |
| 120 (100%) | 2,157 | 43.05% | +5.56 pp |

From 25% onward, all three seed-wise bootstrap lower bounds are positive. The
monotone curve explains why early small-bank experiments could expose oracle J
headroom without learning a stable selector: conditional joint utility is a
data-scale phenomenon, not evidence against composition.

## Frozen cross-domain CEV

A three-seed CEV gate was trained only on the 5,635-state AC+Odyssey union and
serialized before its frozen evaluation. The gate hash is
`addaba0ac9fe0a5fbfefc75533063651a93486bebe7ff4b7988f0f5fe4d4e6c5`.

On the later 620-state Mobi test block, the first 31 complete episodes set the
v3 prior offsets and the CEV quantile. The strict online gate expands only
70.3--72.4% of test states. Its seed counts are 307/311/320, versus 309/312/318
for full v3. The probability-averaged ensemble is exactly unchanged at
`318/620 = 51.29%`, or `+1.77 pp` over the test-best fixed candidate, while
using about 21% fewer drafts.

The original no-calibration frozen failure remains preserved in R069. The
prior repair remains preserved in R071. V4 does not replace either result; it
adds a source-trained computation policy on top of the repaired verifier.

## Decisions retained from exploration

- Unconditional prior transport is weaker than the shift trigger on Odyssey.
- Action-conditioned prior transport adds only `0.08 pp` and is not promoted.
- Pure atomic uncertainty gives a valid Pareto curve but is consistently
  weaker than CEV at the main budget.
- A dual benefit/harm oracle gate and a calibration-selected gate family do not
  improve the cross-domain result; the single positive CEV target is retained.
- Exact batch-budget ranking is retained as a diagnostic only. Calibration-
  quantile CEV is the active online protocol.

## Reproducibility

- Active config: `configs/vera_bank.yaml`
- V3 report and full benchmark provenance:
  `docs/VERA_METHOD_REPORT_2026-08-15.md`
- V4 protocol: `docs/VERA_V4_FROZEN_PROTOCOL.md`
- Training-size runs: `artifacts/vera/r073/`
- Uncertainty and batch CEV runs: `artifacts/vera/r074/`, `r075/`
- Frozen source gate and cross-domain evaluation: `artifacts/vera/r076/`,
  `r077/mobibench_frozen_online_v4.json`
- Online CEV OOF: `artifacts/vera/r077/{ac,odyssey,mobi}_online_value_seed*.json`
- Core scripts: `scripts/eval_vera_staged_bank_oof.py`,
  `scripts/train_vera_expansion_gate.py`,
  `scripts/eval_vera_frozen_expansion.py`

Repository test status: **51 passed**.
