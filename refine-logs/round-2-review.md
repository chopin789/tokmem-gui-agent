# Round 2 Review

<details open>
<summary>Raw GPT-5.4 re-evaluation</summary>

Problem Anchor 保持不变，H1–H4 没有被降调。上一轮四个 blocker 中三个基本解决：scalar utility 的尺度/策略依赖、严格 source/version 协议、以及与 FocusMem/MementoGUI 的机制边界。剩余唯一 blocking issue 是 joint branch 仍分裂成两个对象：pairwise ranking 的第四类是 full-gain corner `PE(1,1)`，推理执行的却是 `C(P,E;a_hat)`。当 `(1,1)` 有害而某个 calibrated gain 有益时，source label、gain head 和执行动作会互相冲突。

| Criterion | Score |
|---|---:|
| Problem Fidelity | 9.3 |
| Method Specificity | 6.8 |
| Contribution Quality | 7.8 |
| Frontier Leverage | 8.9 |
| Feasibility | 6.9 |
| Validation Focus | 8.4 |
| Venue Readiness | 7.8 |

**Weighted overall: 7.9/10. Verdict: REVISE.**

Required repair: replace the selectable fourth source `PE(1,1)` with calibrated
joint action `J(a*)`, where `a*` is the lattice teacher; pairwise labels and
inference must refer to that same joint object. The controller should not grow a
second composition network. The old scalar utility helper should leave the
public method API, and held-out selective calibration should become an explicit
versioned artifact.

Simplification: rename `PE` to `J`, make synergy an auxiliary label, and keep the
source family fixed. Modernization: teacher may later be softened over the gain
lattice, but this is not a blocker. Drift warning: do not re-expand into memory
writing/retrieval/graph modules and do not return to weighted scalar utility.

</details>

