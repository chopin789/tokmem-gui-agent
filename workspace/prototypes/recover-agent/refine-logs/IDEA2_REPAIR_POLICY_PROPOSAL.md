# Forward Repair Policy for GUI Agents: Learning to Recover, Not Just Avoid

**论文标题**: *RecoverAgent: Learning Forward Repair Policies for Recoverable GUI Mistakes*
**目标会议**: NeurIPS 2026
**日期**: 2026-04-03
**状态**: 提案阶段，经 GPT-5.4 xhigh 审稿打磨

---

## 1. Executive Summary

所有现有 GUI Agent 安全工作都聚焦于**回避**（avoidance）——预测哪些动作危险并规避它们。但在真实部署中，错误不可避免。本文提出首个专门的**前向修复策略**（forward repair policy），在 GUI Agent 犯错后学习如何恢复，而非回退或重试。

核心贡献：
1. **Repairability Triage**：将 Agent 状态分为 nominal / repairable / irrecoverable 三类
2. **RecoverAgent**：专门训练的前向修复策略，输入 (mistake_state, goal)，输出恢复动作序列
3. **RepairBench**：首个系统性评估 GUI Agent 修复能力的基准
4. **实证发现**：前向修复在保留进度方面显著优于回退（backtracking），在学习效率上优于反思重试（reflection）

---

## 2. 问题动机

### 2.1 为什么回避不够

现有安全方法的根本局限：

| 方法类别 | 代表工作 | 局限 |
|---------|---------|------|
| 回避型（Avoidance） | UCC, SafePred, VeriSafe | 假设回避器完美；分布偏移下必然漏判 |
| 回退型（Backtracking） | BEAP-Agent, BacktrackAgent | 需要快照基础设施；丢失检查点后所有进度 |
| 反思重试型（Reflection） | Reflexion, Self-Refine | 无学习的策略，仅靠提示词；从头重试浪费已完成步骤 |
| 无恢复（No recovery） | 绝大多数 Agent | 错误级联，后续步骤全部建立在错误状态上 |

**关键不对称性**：在 GUI 任务中，很多错误是"可修复的"——你点错了一个按钮，但可以通过 2-3 步操作回到正轨（点返回、清除输入、重新选择）。这种**前向修复**不需要快照，不需要从头重试，只需要知道"从这个错误状态出发，怎么回到能继续完成任务的状态"。

### 2.2 核心观察

> **Insight**: GUI 错误状态可以分为三类——
> 1. **Nominal**（正常）：base agent 仍能高概率完成任务
> 2. **Repairable**（可修复）：base agent 大概率失败，但更强的 oracle 仍能完成
> 3. **Irrecoverable**（不可恢复）：即使 oracle 也无法在剩余预算内完成
>
> 修复策略只需要在 **repairable** 状态下激活。

这个三分类（triage）是本文的核心形式化贡献。

---

## 3. 问题形式化

### 3.1 POMDP 框架

GUI 控制建模为 POMDP: `(S, A, O, T, R, g, γ)`
- `o_t`: 当前屏幕截图 + 历史上下文
- `a_t`: GUI 动作（点击、输入、滚动等）
- `g`: 自然语言任务目标
- `h_t = (o_1, a_1, ..., o_t)`: 历史轨迹

### 3.2 策略定义

- **Base agent**: `π_0(a | o_t, g, h_t)` — 冻结的预训练 GUI Agent
- **Repair policy**: `π_R(a | o_t, g, h_t)` — 专门训练的修复策略
- **Triage detector**: `q_φ(z | o_t, g, h_t)`, `z ∈ {nominal, repairable, irrecoverable}`

### 3.3 Repairability 定义

给定状态 `s_t`、目标 `g`、剩余预算 `B`：

```
nominal(s_t)       ⟺  P(Success(π_0, s_t, g, B)) > θ_high
repairable(s_t)    ⟺  P(Success(π_0, s_t, g, B)) ≤ θ_high  ∧  P(Success(π_oracle, s_t, g, B)) > θ_low
irrecoverable(s_t) ⟺  P(Success(π_oracle, s_t, g, B)) ≤ θ_low
```

其中 `π_oracle` 是更强的模型（如 GPT-o3）在克隆环境中的 best-of-N 搜索。

### 3.4 推理时决策规则

```
if q_φ(nominal | o_t, g, h_t) > τ_nom:
    a_t ~ π_0(a | o_t, g, h_t)           # 正常执行
elif q_φ(repairable | o_t, g, h_t) > τ_rep:
    a_t ~ π_R(a | o_t, g, h_t)           # 激活修复策略，最多 K 步
    if 修复后 q_φ(nominal) > τ_nom:
        切回 π_0                           # 修复成功，交还控制权
else:
    abstain / escalate to user            # 不可恢复，请求人工介入
```



---

## 4. 方法：RecoverAgent

### 4.1 总体架构

```
┌─────────────────────────────────────────────────────┐
│                    RecoverAgent                      │
│                                                      │
│  ┌──────────┐    ┌──────────────┐    ┌───────────┐  │
│  │ Triage   │───▶│  Router      │───▶│ Base π_0  │  │
│  │ Detector │    │              │    └───────────┘  │
│  │ q_φ      │    │  nominal ──▶ π_0                 │
│  └──────────┘    │  repairable ▶ π_R (≤K steps)    │
│       ▲          │  irrecov. ──▶ abstain            │
│       │          └──────────────┘    ┌───────────┐  │
│   (o_t, g, h_t)                     │ Repair π_R │  │
│                                      └───────────┘  │
└─────────────────────────────────────────────────────┘
```

### 4.2 Phase 1: 错误状态挖掘（Mistake State Mining）

**目标**：自动收集大量 repairable 状态，无需人工标注。

**方法**：三种互补的挖掘策略——

**(a) 弱 Agent 自然错误**
- 在 OSWorld / AndroidWorld 上运行 base agent（如 Qwen-VL-7B）
- 记录所有失败轨迹
- 对每个失败轨迹，用 oracle（GPT-o3 + best-of-4）从每个中间状态尝试恢复
- 保留 oracle 能恢复但 base agent 失败的状态 → **repairable**

**(b) 反事实分支**
- 在成功轨迹的关键决策点，替换正确动作为同类型干扰动作
- 执行干扰动作后，检查 base agent 能否恢复
- 保留 base 失败 + oracle 成功的分支状态

**(c) 环境扰动**
- 在成功轨迹中注入环境变化（弹窗、加载延迟、UI 元素位移）
- 收集因扰动导致的错误状态

**数据规模目标**：~2000 个 repairable 状态，覆盖 3 个基准。

### 4.3 Phase 2: 恢复演示收集（Recovery Demonstration Collection）

**目标**：为每个 repairable 状态收集高质量的前向恢复轨迹。

**方法**：

**(a) Oracle 恢复**
- 对每个 repairable 状态，在克隆环境中运行 oracle（GPT-o3）
- 使用 best-of-N（N=4）搜索，保留成功恢复的轨迹
- 同时保留失败的恢复尝试作为负样本

**(b) 自恢复挖掘（Hindsight Self-Recovery）**
- 在 base agent 的失败轨迹中，寻找"意外恢复"片段
- 即 base agent 犯错后偶然回到正轨的子序列
- 这些是免费的正样本

**(c) DAGGER 刷新**
- 训练初版 π_R 后，在新环境中部署
- 收集 π_R 的失败案例，再次用 oracle 标注
- 迭代 2-3 轮

**数据格式**：
```
{
  "mistake_state": (screenshot, history, goal),
  "recovery_trajectory": [(a_1, o_1), (a_2, o_2), ...],  # 正样本
  "failed_recovery": [(a_1', o_1'), ...],                  # 负样本
  "recovery_steps": int,
  "mistake_type": "wrong_click" | "wrong_input" | "navigation_error" | ...
}
```

### 4.4 Phase 3: 修复策略训练

**两阶段训练**：

**Stage 1: SFT（监督微调）**
- 在 oracle 恢复轨迹上做标准 SFT
- 输入：(screenshot, goal, "你当前处于错误状态，需要恢复")
- 输出：恢复动作序列
- 基座模型：Qwen-2.5-VL-7B + LoRA（rank 32）

**Stage 2: DPO（直接偏好优化）**
- 正样本：成功恢复轨迹（步数少、最终成功）
- 负样本：失败恢复 + 冗余恢复（成功但步数过多）
- 偏好信号：`(成功, 短) > (成功, 长) > (失败)`

**不使用 RL 的理由**：
- RL 需要在线环境交互，成本高
- DPO 已足够利用正负样本对
- 论文聚焦修复策略本身，而非训练算法创新

### 4.5 Phase 4: Triage Detector 训练

**三分类器**：`q_φ(z | o_t, g, h_t)` → {nominal, repairable, irrecoverable}

**训练数据**：
- nominal：成功轨迹中的所有状态
- repairable：Phase 1 挖掘的 repairable 状态
- irrecoverable：oracle 也失败的状态

**架构**：Qwen-2.5-VL-7B 上的 LoRA classification head

**关键设计**：
- 使用 **hysteresis**（滞后）防止频繁切换：进入修复模式需 P(repairable) > 0.7，退出需 P(nominal) > 0.8
- 修复模式有 **硬上限 K 步**（默认 K=8），超时强制交还 π_0



---

## 5. 与现有工作的差异化定位

### 5.1 定位矩阵

| 维度 | RecoverAgent (本文) | Recovery RL | RACER | Reflexion | BEAP-Agent | UCC |
|------|-------------------|-------------|-------|-----------|------------|-----|
| 领域 | GUI Agent | 通用 RL | 机器人 | LLM Agent | GUI Agent | GUI Agent |
| 恢复方式 | 前向修复策略 | 安全约束恢复 | 语言引导修复 | 文本反思+重试 | DFS 回退 | 回避（不恢复） |
| 是否学习修复策略 | ✅ 专门训练 | ✅ 但针对安全约束 | ✅ 但针对机器人 | ❌ 仅提示词 | ❌ 规则回退 | ❌ 不涉及恢复 |
| 是否保留进度 | ✅ 前向修复 | 部分 | ✅ | ❌ 从头重试 | ❌ 回退到检查点 | N/A |
| 需要快照基础设施 | ❌ | ❌ | ❌ | ❌ | ✅ | ❌ |
| 状态分类 | 三分类 triage | 二分类 | 无 | 无 | 无 | 二分类 |
| 评估基准 | GUI (OSWorld等) | MuJoCo等 | 机器人操作 | ALFWorld等 | GUI | GUI |

### 5.2 核心新颖性声明

> **首个为 GUI Agent 训练专门的前向修复策略的工作。**
>
> 不同于回避（UCC/SafePred 预测风险但不处理已发生的错误）、
> 不同于回退（BEAP-Agent 需要快照且丢失进度）、
> 不同于反思（Reflexion 无学习策略且从头重试）、
> 不同于机器人修复（RACER 针对物理操作而非 GUI 交互）——
>
> RecoverAgent 学习一个专门的策略，在 GUI 错误发生后通过前向动作序列恢复到可继续完成任务的状态。

### 5.3 与 UCC 的互补关系

UCC 和 RecoverAgent 是**正交且互补**的：
- UCC：**事前**——在动作选择时规避灾难性操作
- RecoverAgent：**事后**——在错误发生后学习恢复

最佳组合：`π_0 + UCC（回避）+ RecoverAgent（修复）`
- UCC 减少错误发生率
- RecoverAgent 处理 UCC 漏判的错误
- 论文中可作为一个消融行展示

---

## 6. 实验设计

### 6.1 基准

| 基准 | 任务类型 | 为什么选 |
|------|---------|---------|
| OSWorld | 桌面端长程任务 | 错误累积最严重，修复价值最高 |
| AndroidWorld | 移动端多步任务 | 真实 app 交互，不可逆操作多 |
| Mind2Web | Web 导航 | 最大规模 Web 基准 |

**+ RepairBench（本文构建）**：
- 从上述 3 个基准中自动提取 repairable 状态
- 每个状态标注：错误类型、oracle 恢复步数、base agent 恢复率
- 评估指标：Recovery@K（K 步内恢复成功率）、Progress Retained（修复后保留的已完成子目标比例）

### 6.2 Baselines（7 个）

| # | Baseline | 描述 |
|---|----------|------|
| B1 | Base-only continuation | 冻结 base agent，犯错后继续执行 |
| B2 | Avoidance-only (UCC) | UCC 风格回避，无恢复机制 |
| B3 | Backtracking (BEAP-Agent) | DFS 回退到最近检查点 |
| B4 | Reflection/Retry (Reflexion) | 文本反思 + 从头重试 |
| B5 | Replanning (larger budget) | 犯错后用更大推理预算重新规划 |
| B6 | Equal-data generic SFT | 用相同数据量做通用 SFT（非修复专用） |
| B7 | Oracle-trigger + Repair (上界) | 用 ground-truth triage 触发修复策略 |

### 6.3 主实验表（预期结果）

**Table 1: RepairBench 上的修复能力**

| Method | Recovery@3 | Recovery@5 | Recovery@8 | Progress Retained |
|--------|-----------|-----------|-----------|-------------------|
| B1: Base continuation | 12 | 18 | 22 | 0.31 |
| B2: UCC (avoidance) | — | — | — | — |
| B3: Backtracking | 35 | 42 | 48 | 0.00 |
| B4: Reflexion | 20 | 28 | 35 | 0.15 |
| B5: Replanning | 25 | 33 | 40 | 0.25 |
| B6: Equal-data SFT | 22 | 30 | 38 | 0.28 |
| **RecoverAgent** | **42** | **52** | **60** | **0.72** |
| B7: Oracle-trigger (上界) | 48 | 58 | 65 | 0.78 |

**Table 2: 端到端任务成功率**

| Method | OSWorld | AndroidWorld | Mind2Web |
|--------|---------|-------------|----------|
| B1: Base-only | 29.0 | 45.0 | 52.0 |
| B2: + UCC | 31.5 | 48.0 | 54.5 |
| B3: + Backtracking | 33.0 | 49.5 | 55.0 |
| B4: + Reflexion | 31.0 | 47.5 | 54.0 |
| **+ RecoverAgent** | **35.5** | **51.0** | **57.5** |
| + UCC + RecoverAgent | **37.0** | **53.0** | **59.0** |

### 6.4 必做消融实验

| 消融 | 目的 |
|------|------|
| A1: 仅合成错误 vs 仅自然错误 vs 混合 | 验证数据来源的互补性 |
| A2: SFT-only vs SFT+DPO | 验证 DPO 的边际价值 |
| A3: 二分类 vs 三分类 triage | 验证 irrecoverable 分类的价值 |
| A4: 通用模型 vs 专用修复模型 | 验证专门训练修复策略的必要性 |
| A5: 修复上限 K = {3, 5, 8, 12} | 找到最优修复预算 |
| A6: 有/无 DAGGER 刷新 | 验证迭代数据收集的价值 |

### 6.5 分析实验

| 分析 | 内容 |
|------|------|
| 按错误类型分解 | wrong_click / wrong_input / navigation_error / timing_error 各自的修复成功率 |
| 按错误深度分解 | 错误发生在第 3 步 vs 第 10 步 vs 第 20 步时的修复难度曲线 |
| 进度保留分析 | RecoverAgent vs Backtracking 在不同任务长度下保留的子目标比例 |
| Triage 校准曲线 | 三分类器的 reliability diagram |
| 合成→自然迁移 | 在合成错误上训练，在自然错误上测试的迁移效果 |
| 失败案例分析 | RecoverAgent 失败的典型模式（修复策略本身引入新错误？） |

---

## 7. 三大技术挑战及解决方案

### 7.1 挑战一：如何定义 repairable 而不引入数据泄露

**问题**：如果用 oracle 的成功/失败来定义 repairable，训练数据可能包含测试时不可获得的信息。

**解决方案**：
- 标签定义严格基于 **base agent vs oracle 的差异可解性**（differential solvability）
- 训练 triage detector 时，输入仅为 (screenshot, goal, history)，不包含 oracle 信息
- 测试时 triage detector 独立运行，不依赖 oracle

### 7.2 挑战二：如何规模化收集恢复演示

**问题**：每个 repairable 状态都需要在克隆环境中运行 oracle，成本高。

**解决方案**：
- 利用 OSWorld/AndroidWorld 的快照恢复功能进行并行收集
- Hindsight self-recovery 提供免费正样本
- DAGGER 刷新减少对 oracle 的依赖（后期主要用 π_R 自身的成功案例）
- 预算控制：~2000 状态 × 4 次 oracle 尝试 = ~8000 次 oracle 调用，约 200-400 GPU-hours

### 7.3 挑战三：何时触发修复策略

**问题**：触发太早 → 干扰正常执行；触发太晚 → 错误已级联到不可恢复。

**解决方案**：
- 三分类 triage（不是二分类）：nominal / repairable / irrecoverable
- Hysteresis 机制防止频繁切换
- 硬上限 K 步防止修复策略无限运行
- Oracle-trigger 上界实验量化 triage 误差的影响

---

## 8. Reviewer 攻击面及应对

### 8.1 "这就是在合成扰动上做 fine-tuning"

**应对**：
- 混合三种错误来源（自然错误、反事实分支、环境扰动）
- 报告合成→自然迁移实验
- Equal-data generic SFT baseline 证明不是"更多数据"的效果

### 8.2 "这就是用更多 teacher 数据"

**应对**：
- Equal-data generic SFT baseline（相同数据量，非修复专用）
- Equal-teacher-compute baseline（相同 oracle 调用次数，用于通用 SFT）
- 证明修复专用训练的边际价值

### 8.3 "Backtracking 更简单且足够"

**应对**：
- Progress Retained 指标直接量化前向修复 vs 回退的进度保留差异
- 在无快照环境中（某些 Web 任务），backtracking 不可用
- Hybrid baseline（backtracking + repair）展示互补性

### 8.4 "Triage detector 在做所有工作"

**应对**：
- Oracle-trigger 上界实验：用 ground-truth triage 触发，量化 triage 误差的影响
- Repair policy ablation：固定 triage，替换 π_R 为 base agent → 证明 π_R 本身的价值
- Always-on repair baseline：不用 triage，每步都用 π_R → 证明 triage 的价值

### 8.5 "这是工程贡献，不是 NeurIPS 贡献"

**应对**：
- Repairability triage 的形式化定义是概念贡献
- RepairBench 是基准贡献
- "前向修复 vs 回退 vs 反思"的系统性比较是实证贡献
- 修复策略的泛化性分析（跨错误类型、跨应用）是分析贡献

---

## 9. 论文结构

1. **Introduction** (1.5 页)
   - 动机：回避不够，错误不可避免
   - 现有恢复方式的局限
   - 本文贡献

2. **Related Work** (1 页)
   - GUI Agent 安全（UCC, SafePred, BEAP-Agent）
   - Recovery RL / 机器人修复（Recovery RL, RACER）
   - 反思型 Agent（Reflexion, Self-Refine）

3. **Problem Formulation** (1 页)
   - POMDP 框架
   - Repairability triage 定义
   - 推理时决策规则

4. **Method: RecoverAgent** (2 页)
   - 错误状态挖掘
   - 恢复演示收集
   - 修复策略训练（SFT + DPO）
   - Triage detector

5. **RepairBench** (0.5 页)
   - 构建方法
   - 统计信息
   - 评估指标

6. **Experiments** (2.5 页)
   - 主结果（RepairBench + 端到端）
   - 消融实验
   - 分析实验

7. **Limitations & Conclusion** (0.5 页)

---

## 10. 资源估算

| 项目 | 估算 |
|------|------|
| 错误状态挖掘 | 100-150 GPU-hours (base agent 运行 + oracle 验证) |
| 恢复演示收集 | 200-400 GPU-hours (oracle best-of-4 搜索) |
| 修复策略训练 | 50-100 GPU-hours (SFT + DPO, LoRA) |
| Triage detector 训练 | 20-40 GPU-hours |
| 主实验 + 消融 | 200-300 GPU-hours |
| **总计** | **570-990 GPU-hours (8×A100, 约 4-6 周)** |

---

## 11. 评分预测

| 执行质量 | 预期评分 | 关键条件 |
|---------|---------|---------|
| 强执行 | 7.0-7.5/10 | RepairBench 干净 + 胜过 backtracking + 跨应用泛化 |
| 中等执行 | 6.0-6.5/10 | 仅胜过 base continuation，未胜过 backtracking |
| 弱执行 | 5.0-5.5/10 | 结果模糊，triage 不准，泛化差 |

**从 borderline 到 accept 的关键**：
1. RepairBench 上 **清晰胜过 backtracking**（不仅是 base continuation）
2. **Progress Retained** 指标展示前向修复的独特价值
3. Equal-data controls 排除"更多数据"的解释
4. 跨应用泛化证据

---

## 12. Go/No-Go Pilots（每个 < 1 天）

### Pilot 1: 修复策略是否有效？
- 在 OSWorld 上收集 100 个 repairable 状态
- 用 GPT-o3 收集恢复演示
- 训练最小 π_R（LoRA, 500 样本）
- **成功标准**：Recovery@5 ≥ 35%（vs base continuation ~18%）
- **失败则停止**

### Pilot 2: Triage 是否可学？
- 用 Pilot 1 的数据训练三分类器
- **成功标准**：AUROC ≥ 0.75（repairable vs 其他）
- **失败则降级为启发式触发**

### Pilot 3: 前向修复是否优于回退？
- 在 Pilot 1 的 100 个状态上比较 RecoverAgent vs Backtracking
- **成功标准**：Progress Retained ≥ 0.5（vs backtracking 的 0.0）
- **失败则重新定位论文**

---

*提案由 Claude Opus 4.6 生成，经 GPT-5.4 xhigh 审稿反馈打磨*
*文献新颖性验证：确认无直接竞品（2026-04-03）*
