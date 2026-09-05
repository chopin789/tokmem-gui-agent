# Round 1 Review

<details open>
<summary>Raw GPT-5.4 method review</summary>

## Verdict and scores

总体判断：这是一个明显比“再加一个 memory 模块”更对路的 proposal。主轴已经从“存什么/压什么”转到“同一个 state 下，不同 memory intervention 到底会不会把当前动作变对”。但当前版本还有三个 blocking 机制洞：counterfactual utility 是手工加权标量；`PE` 仍像被打分的 fixed-concat candidate；training–inference interface 对 target generation、source freeze 和 composition execution 的定义还不够硬。

| Criterion | Weight | Score |
|---|---:|---:|
| Problem Fidelity | 15% | 9.0 |
| Method Specificity | 25% | 7.5 |
| Contribution Quality | 25% | 6.5 |
| Frontier Leverage | 15% | 8.0 |
| Feasibility | 10% | 6.5 |
| Validation Focus | 5% | 8.0 |
| Venue Readiness | 5% | 6.5 |

**Weighted overall: 7.4/10. Verdict: REVISE.**

## Detailed review

### Problem Fidelity — 9.0

Proposal 紧扣 observed bottleneck：procedural prior 很强，episodic branch 单独弱，naive fusion 更差，因此问题应该定义为“如何判断 memory intervention 对当前动作是否有净正效用”。没有漂移成 benchmark 工程。

### Method Specificity — 7.5

Source set、controller 输入、训练目标、推理路径和 complexity budget 已经像 method，但 `J_s` 还不够稳定，`PE` 的执行语义没有真正落地。

### Contribution Quality — 6.5

最危险的 reviewer reading 是：“This is a memory controller/trust gate trained with a more elaborate supervision signal.”

Blocking issue A：`J_s = exact + type + coord + logp - cost` 量纲混合、跨 benchmark 不稳定、并且依赖 policy 版本。主监督应改成 pairwise intervention preference + helpful/harmful sign；可使用 lexicographic outcome，再用 Bradley–Terry/pairwise ranking，原始标量只作辅助。

Blocking issue B：当前 `PE` 是被打分的 fixed concat，最多只能 claim “learn when fixed fusion is useful”。若要保住 learnable composition，controller 应输出 P/E state-conditioned gain 或 mask，并用 `PE` 相对 best single/null 的 synergy target 监督 joint action。

### Frontier Leverage — 8.0

正确避开了重新竞争 continuous compression、latent-native representation 和 trust gating，把重心放在 utility arbitration；但需要把与 FocusMem、MementoGUI 的机制边界写得更硬。

### Feasibility — 6.5

Training–inference interface 目前半闭合。必须强制 stagewise：固定 P/E/backbone；缓存同一版本下的 interventions 与 descriptors；训练 arbiter；paper 内不再修改 sources；source 改动时全部重算并记录版本。`PE` 训练时评估的 object 必须与推理时执行完全一致。

### Validation Focus — 8.0

三个 claim 闭环较好。应增加 oracle-headroom-first 分析，先证明四种 intervention 存在足够 selection regret 空间。

### Venue Readiness — 6.5

Abstract/Intro 必须明确：not a new memory encoder；not online memory lifecycle control；not block-level latent trust gating。CUMA 是 fixed heterogeneous sources 上的 source-level intervention utility estimation，包括 explicit `none`。

## Simplification opportunities

- Dominant contribution 固定为 source arbitration with abstention；composition 是 conditional branch。
- 将 full variance regression 简化为 selective threshold calibration。
- 自然 disagreement mining 先于大规模 synthetic curriculum。
- 固定 source family，不扩到 working/graph/planner memory。

## Modernization opportunities

- Bradley–Terry/pairwise preference 替代手工 scalar utility。
- Abstention 写成 selective prediction/risk–coverage calibration。
- 可将 utility 离散成 harmful/neutral/helpful/synergistic ordinal bins。
- 用 intervention matrix 定义 oracle，再 distill 到轻量 controller。

## Drift warning

不要漂移回复杂 memory system，不要为了 `PE` 增加第二个大 interaction module，不要转成 retriever/compressor 工程，也不要退回 analysis-only paper。正确方向是把 intervention-supervised arbitration 做锋利、闭环。

## Remaining action items

P0：

1. 主监督改成 pairwise/ordinal intervention utility。
2. 明确 learnable `PE` execution semantics。
3. 固化 freeze → cache → train → no-upstream-change 协议。
4. 先做 oracle headroom。

P1：写硬与 FocusMem/MementoGUI/Mem-W 的边界；主图改成 intervention matrix；报告 oracle regret、negative transfer、risk–coverage。

P2：先做 natural disagreement mining；composition synergy mass 作为必须验证的 hypothesis；用 online return 校验 step target。

Bottom line：这不是该缩成分析论文的 proposal。要保住的是 heterogeneous fixed sources、explicit no-memory、paired intervention supervision，以及 utility not relevance。

</details>

