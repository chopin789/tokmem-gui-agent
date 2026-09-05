# Episodic Source Reconstruction and 500-State Causal Pilot

Date: 2026-08-14 UTC

## Decision

R010 passes. Under a frozen checkpoint, retrieval index, manifest, evaluator,
and 500-state AC-HL prefix, the reconstructed episodic source contributes 20
successful states that neither null nor Bank-12 solves. Adding E raises the
`{0,P}` success oracle from 54.40% to 58.40%, an absolute +4.00 pp contribution
with bootstrap 95% CI `[+2.40,+5.80] pp`.

This is direct intervention evidence for procedural/episodic complementarity.
It is not concentrated in one task: the 20 added successes span 18 distinct
high-level instructions, with at most two additions from any instruction. The
next method operation is therefore the pre-registered joint gain lattice R011,
not a retreat from the source hypothesis.

## Training closure

| Gate | Result |
|---|---:|
| One-step supervised CE | 2.7446 |
| E memory shape | `[1,24,2560]` |
| QFormer gradient tensors | 18, all finite |
| Frozen-backbone gradient tensors | 0 |
| 256-step pilot | 256/256 finite |
| Mean pilot CE | 2.0641 |
| Peak training memory | 22.59 GiB |
| 500-state predictions | 500/500, exact ID coverage |
| Parse-valid E predictions | 281/500 |

The checkpoint is
`artifacts/pilot/episodic_train_256_v2/qformer.pt`. The trajectory encoder is
Qwen3-VL-4B with a trainable 91.8M-parameter QFormer; the policy backbone stays
frozen. Three retrieved text trajectories produce the exact 24-token E object
used in both training and inference.

## 500-state intervention outcomes

| Quantity | Result |
|---|---:|
| Fixed null | 14.20% |
| Fixed P | 51.00% |
| Fixed E | 19.60% |
| Oracle `{0,P}` | 54.40% |
| Oracle `{0,P,E}` | 58.40% |
| Oracle headroom over best fixed | +7.40 pp |
| Headroom bootstrap 95% CI | `[+5.20,+9.80] pp` |
| E lexicographic unique wins | 29/500 |
| E-only added successes | 20/500 |
| E incremental oracle coverage | +4.00 pp |
| E incremental bootstrap 95% CI | `[+2.40,+5.80] pp` |
| P negative transfer vs null | 25/500 |
| E negative transfer vs null | 65/500 |

The 29 lexicographic unique wins include states where all sources fail the
primary success criterion but E wins a downstream outcome criterion. The
leave-one-source-out result uses the stricter paper-facing quantity: 20 actual
successes lost when E is removed. E is not proposed as an always-on fixed
policy—the high negative-transfer count is additional evidence for learned
utility arbitration and explicit abstention.

## Scale-up consistency

The earlier 64-state precursor gave fixed `0=14.06%`, `P=59.38%`, `E=25.00%`,
and oracle `{0,P,E}=67.19%`. E added two successes over the `{0,P}` oracle
(+3.13 pp). The larger result preserves the predicted direction, tightens the
E-specific interval away from zero, and expands the evidence across task types.

## Versioned artifacts

- Predictions: `artifacts/pilot/ac_high_E_256step_500.jsonl`
- Four strict inference shards:
  `artifacts/pilot/ac_high_E_256step_500_shard{0,1,2,3}.jsonl`
- Intervention cache: `artifacts/pilot/ac_high_0PE_500.jsonl`
- Oracle statistics: `artifacts/pilot/ac_high_0PE_500_oracle.json`
- Strict retrieval manifest:
  `artifacts/pilot/ac_high_retrieval_ac_train_v5_500_v2.jsonl`
- Training log: `artifacts/pilot/episodic_train_256_v2/steps.jsonl`

The manifest rejects empty trajectories, exact-task leakage, stale embeddings,
duplicate source indices, and source/version mismatches. The merged prediction
artifact validates exact global indices `0..499` with no omissions or
duplicates.
