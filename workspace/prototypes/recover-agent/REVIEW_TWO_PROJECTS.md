# Research Review: Two GUI Agent Projects
**Date**: 2026-03-26  
**Reviewer**: GPT-5.4 xhigh via Codex MCP  
**Codex Thread**: `019d291b-6e76-73e3-b535-8cf1c3cc831b`

---

## Project 1: UCC (Undo-Cost Critic) — Enhanced with Hazard Memory

### Mock Score: 6/10 (borderline accept)
**With clean execution**: 6.5-7/10

### Key Fixes Agreed (from reviewer feedback)

1. **Scoring rule**: 改用直接期望成本形式 `R(a,s) = q(a,s) × Σ_k p_k(a,s) × c_k`
   - 不再用 ad hoc 的 `q × (1+λB)`
   - λ 仅作为 appendix 中风险调优变体

2. **Policy-dependent burden**: 声明为 "under frozen repair protocol π_repair, horizon H, budget T"
   - 需加一个次要修复协议的鲁棒性表

3. **Selection bias**: 标注所有 N=4 候选动作（非仅已执行的）
   - 反事实标签解决主要顾虑

4. **Ordinal-to-cardinal**: 预测 burden class 分布 → 在声明的成本向量下计算期望
   - 消融：(0,1,3), (0,1,5), (0,2,5)

5. **Hazard memory**: 降为消融行/备选估计器，非共同标题

### 最高杠杆实验
**反事实 top-K 动作基准**:
- 150-200 决策状态 + 预注册的 hazard-heavy 子集 + OOD 网站/UI 拆分
- 每状态列举 K=4 候选，全部回滚标注
- 对比：critic-only vs UCC (q×期望成本) vs simulation baseline (匹配延迟)
- 报告：选中动作的期望修复成本、灾难性操作率、任务成功率、开销

### Mock NeurIPS Review

**Summary**: 研究 GUI agent 中被忽视的不对称性：同等 P(wrong) 的两个动作可能修复代价差异巨大。提出轻量推理时 reranker。

**Strengths**:
1. 识别了真实且未被充分探索的失效模式
2. 方法轻量且操作上比仿真替代方案更具吸引力
3. 反事实标注使评估更有说服力

**Weaknesses**:
1. 核心量依赖于协议，限制了泛化性
2. 仅在固定候选集内 rerank，增益取决于 proposer
3. 方法层面新颖性中等；接受取决于实验效果

**Questions**:
1. 为何分解评分优于直接期望成本预测器？对 q 校准质量有多敏感？
2. Burden 模型跨修复协议/代理骨干/OOD 网站的鲁棒性？
3. 增益是广泛的还是来自少量明显的高风险操作类型？

**Score**: 6/10  
**Confidence**: 4/5

**What Would Move Toward Accept**:
- 状态级反事实 top-K 基准
- 匹配预算的仿真 baseline 对比
- 不同成本向量和备选修复协议的鲁棒性
- 非策划任务和 OOD 网站上的持久增益证据

### Figure 1 设计
- **左**: 真实网页状态 + 两个候选动作高亮
- **中**: 显示 critic 给出相似 wrongness，但修复后果迥异
  - A: q=0.18, repair cost=1
  - B: q=0.13, repair cost=10
- **右**: correctness-only 选 B；UCC 选 A
- **插图**: 修复代价在错误动作中呈重尾分布的直方图
- **标题**: "Equal risk ≠ equal downside. UCC reranks by expected repair cost."

---

## Project 2: Observer-Indexed Memory + Freshness

### Mock Score: 4/10 (below threshold)
**With strong benchmark**: possibly 6/10

### 关键问题
1. **新颖性拥挤**: CoMEM + HYMEM + MGA + MAGNET 已占据大部分空间
2. **读起来像增量组合**: MGA 观察 + HYMEM 进化 + freshness
3. **Freshness 未充分定义**: 时间戳? 站点版本? 成功重用率? 语义有效性?
4. **基准是项目的核心**: 没有 UI 演化基准，方法不够
5. **学习编辑策略可能多余**: 简单启发式可能就够

### 最小可行实验
- 8-10 个网站，每个 ≥2 个界面版本（子集 3 版本）
- 150-200 任务，分为视觉重新风格化/布局变化/工作流变更
- 用旧版本轨迹构建记忆 → 在新版本零样本评估
- 对比四系统：截图 key vs 结构化 key vs 结构化+简单启发式 vs 完整学习策略
- 报告：任务成功、检索 hit@k、过时命中率、重复比率、记忆大小、延迟

### 最低生存条件
- 结构化 key + 简单启发式 能明显超过截图 key（在 UI 变化场景）
- 同时不损害稳定界面的性能

---

## 最终建议

### 执行顺序
1. **Project 1 (UCC) 优先** — 更清晰、更少拥挤、更容易验证
2. **Project 2 备选** — 需先构建基准，然后决定方法复杂度

### 两篇论文关系
- UCC: "选什么动作更安全"
- P2: "记什么更鲁棒"
- 正交贡献，互相引用

### UCC 论文的关键修改
1. ~~L(a,s) = q(a,s) × (1 + λ × B(a,s))~~ → `R(a,s) = q(a,s) × Σ_k p_k(a,s) × c_k`
2. 添加反事实 top-K 基准作为核心实验
3. Hazard memory 降为消融行
4. Figure 1 展示问题（等风险 ≠ 等后果），不展示架构

---

*Review conducted via Codex MCP, GPT-5.4 xhigh reasoning*
