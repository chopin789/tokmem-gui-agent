# 二阶反思：MemoryGate-CMAE 的深度升级

**Date**: 2026-04-28
**Trigger**: 用户「沿这个方向继续思考」 → 在 v1 主线（MemoryGate-CMAE / EMNLP 2026 main / 27 天 / 4×H800 / Qwen3-VL-4B）已锁定的前提下，找出还能升级的维度。
**Source**: GPT-5.4 xhigh review + 内部综合

## 总判断

> **v1 不要再加新模块。** 当前 MemoryGate-CMAE 已接近"合理上限"。继续加 trainable component 反而会稀释贡献。  
> 真正能抬升 EMNLP 主会接受概率的不是再发明一个方法，而是 (a) **更强的因果证据**和 (b) **更像 NLP 的问题刻画**。

## 必须加的三件事（v1 内补强，4-5 天）

### 1. Slot-Drop Specificity Control 【🎯 game-changer，1 day，high impact】

**当前漏洞**：slot-drop 只比"删 RL+CMAE 写入的 slot"vs"不删"。严格的 reviewer 会说："任何 distribution shift 都会让模型变差，你没证明 *这个* slot 内容真被用到了。"

**升级实验**：在 RL+CMAE / RL-no-CMAE / CoMEM 三个 arm 上都跑，每个跑四种扰动：
- **drop-actual**：删除 policy 实际写入的 slot
- **drop-random**：随机删同样数量的 slot（其中可能没有"实际写入的"）
- **swap-actual**：把这条轨迹的写入 slot 换成另一条轨迹的同 index slot
- **drop-padding**：删除从未写入过的 padding slot（应该几乎没影响）

**期望**：drop-actual 损失 >> drop-random > swap-actual > drop-padding。这才是因果记忆论证。

**风险**：如果 drop-random 也几乎同样伤害，整个因果叙事被削弱 → 但即使如此，这是 reviewer 一定会问的，必须先内审。

### 2. Token-Budget Frontier vs Full Replay 【🎯 game-changer，1.5-2 days，high impact】

**当前隐藏致命点**：Qwen3-VL-4B 有 **262K context**。Reviewer 一定问："直接 full replay 不就行了？为什么需要 8-slot memory？"

**升级实验**：固定**总 context token budget**（不是 episode 长度），画 4-arm 性能曲线：
- x 轴：context token budget (1K, 4K, 16K, 64K, 256K)
- y 轴：success@1
- 4 条曲线：full-replay / CoMEM-supervised / RL-no-CMAE / RL+CMAE

**期望**：在低 budget 区（1-16K），RL+CMAE 显著领先；在高 budget 区（64K+），full-replay 应该追上甚至超越（这是 honest finding）。  
**论证 reframing**：从"我们更强"→"我们在 budget-constrained regime 更强 + 在高 budget 时不变差"。这是 efficiency-frontier 叙事，比绝对优势叙事更难被攻击。

**风险**：如果 full-replay 在大部分 budget 下都更强 → memory story 变成"压缩 trick"而不是因果记忆。但这个发现本身仍可发表（要诚实写）。

### 3. Phenomenon-Tagged Evaluation Slice 【🎯 game-changer，1.5-2 days，high impact】

**当前 EMNLP 致命缺陷**：正文只有 TCR + ablation + variance plot → 看起来像"用 VLM 做 Android 控制的 RL paper"，不是 NLP paper。

**升级实验**：从 80-task 主 eval 集中挑 60-100 个有代表性任务，按 NLP 现象**手工**打标签：
- `entity_carryover`：早期屏幕里的实体（如商品名）后续再用。
- `constraint_carryover`：早期约束（如"晚于晚 8 点的航班"）在筛选时再用。
- `cross_app_reference`：跨 App 拷贝/引用。
- `deferred_argument_binding`：早期信息在多步后才作为 argument 绑定。
- `plan_resumption`：被打断后回到原子任务。

**报告**：每个 phenomenon 类别上各 arm 的 success；图 = 现象 × arm 的热力图。

**论证**：这是把任务集翻译成"长程多模态语言理解现象集"。EMNLP reviewer 会立刻认出这是真正的 NLP 问题。

**风险**：标注样本小（60-100），如果分桶后差异不显著会显得"用力过猛"。但现象类别本身的提出已经是 NLP-flavored 贡献。

## EMNLP Framing 升级（几乎免费，high impact）

**关键洞察**：当前 paper 被判定为"composition paper"的根本原因不仅是技术贡献薄，更是**问题刻画太 RL**。Framing 修改成本极低（0.5-1 天），收益极高。

### F1. Recast as Multimodal Note-Taking under Bandwidth Limits

把 WRITE/EVICT 讲成"什么时候记笔记、记什么、什么时候删笔记"，连到 NLP 中的 note-taking / structured summarization / memory editing 文献。

### F2. Recast as Latent Discourse-State Editing

把 8-slot memory 讲成跨 screen 的 latent state，WRITE/EVICT 是对 multimodal discourse state 的更新——这就把工作连到 task-oriented dialogue 的 dialogue state tracking、structured prediction、belief update 三十年传统。

### F3. Title / Abstract Vocabulary Shift

少说 RL，多说：
- "multimodal language agent"
- "structured memory actions"
- "long-horizon understanding"
- "note-taking under bandwidth constraint"
- "discourse state tracking across UI screens"
- "deferred reference resolution"

把 RL/GRPO/policy gradient 这些词从 abstract 和 intro 移到 method paragraph。

### F4. Related Work 桥接

显式增加这几支文献脉络（不只是 RL memory + GUI agent）：
- Dialogue state tracking
- Grounded instruction following
- Long-context note compression / memory editing
- Structured decision prediction

## 隐藏致命点（必须在论文里堵住）

| 盲点 | 严重程度 | 修复成本 | 怎么修 |
|---|---|---|---|
| **262K context 吊打 memory 必要性** | ⭐⭐⭐ | 1.5-2 d | 加 token-budget frontier（升级 #2） |
| **Slot-drop 不是因果证据** | ⭐⭐⭐ | 1 d | 加 drop-random / swap-actual（升级 #1） |
| **Rule-based SFT 模糊"学到的 memory" claim** | ⭐⭐⭐ | 1-2 d | 报告 RL 的 WRITE 模式与 rule-based anchor 的 KL 距离；做 "rule-only fine-tune" 对照 |
| **CMAE 依赖 replay determinism** | ⭐⭐ | 0.5-1 d | 在论文里实测 branch decoupling 速率（CRN 在多少步后失效），写在 estimator 节 |
| **EVICT 被欠解释** | ⭐⭐ | 0.5 d | 论文里诚实说明：当前 CMAE 主要为 WRITE 设计；EVICT 用标准 GRPO；列入 limitations |
| **WRITE 接口太弱（只能写 last-X）** | ⭐⭐ | 不改 v1 | 在 limitations / future work 里指明；正是 v2 的入口 |
| **没 phenomenon analysis → 不像 NLP paper** | ⭐⭐⭐ | 1.5-2 d | 加 phenomenon-tagged eval（升级 #3） |

## 二阶 idea：v2 paper 候选

不要塞进 v1。下次 cycle / 下篇 paper 的方向：

| Direction | 一句话 | Effort | 适配 venue |
|---|---|---|---|
| **Hybrid textual+continuous memory** | 每次 WRITE 同时产生短文本 note + 连续 slot；前者给可解释，后者给视觉 grounding | 10-14 days | EMNLP / ACL |
| **Schema-typed memory** | 8-slot 升级为类型化字段（entity / constraint / subgoal / credential / UI anchor）—— 真 dialogue-state 风格 | 14-21 days | EMNLP / ACL |
| **Five-op memory editing** | 扩展到 UPDATE / MERGE / RETRIEVE / SUMMARIZE，做真正的 "editable notebook for multimodal agents" | 14-21 days | EMNLP（高风险变 composition） |
| **Procedural memory / skill induction** | 从"记事实"→"记 procedure"——抽 UI flow 成可复用 skill | 14+ days | NeurIPS / RL 会议（EMNLP 适配差） |
| **Joint perception-memory budgeting** | "看哪些 token"+"记哪些到 slot" 统一为 budget allocation policy | 12-16 days | EMNLP / token compression 文献 |

最自然的下一篇是 **hybrid textual+continuous memory** 或 **schema-typed memory**——都是 v1 工作的直接 NLP 化升级。

## 调整后的 v1 论文计划增量

加 4-5 天工作量到现有 27 天计划：

| 调整 | 时间槽 | 增加天数 |
|---|---|---|
| Slot-drop specificity（drop-random / swap-actual control） | D17-D18（与主实验并行） | +1 d |
| Token-budget frontier 曲线 | D18-D20 | +1.5-2 d |
| Phenomenon-tagged eval | D20-D22 | +1.5-2 d |
| Framing rewrite（标题/摘要/related work） | D24-D25（写作期吸收） | +0.5 d |
| Branch-coupling validity diagnostic（appendix） | D22 | +0.5 d |

**总增量**：~5 天，需要从其他地方挤出来。建议**砍 OOD transfer 到 MemGUI-Bench**（GPT-5.4 没把它列进 game-changer，且这三件事比 OOD 更紧迫）。

## 优先级总结

如果只能做最少：
1. **Slot-drop specificity**（1 天，必做，不做的话 reviewer 一击致命）
2. **Token-budget frontier**（2 天，必做，不做的话 262K context 反向打脸）
3. **Phenomenon-tagged eval**（2 天，必做，不做的话不像 NLP paper）
4. **Framing rewrite**（0.5 天，必做，几乎免费但价值极大）

= 5.5 天工作量。从 OOD（2 天）+ memory-budget K-sweep（已是 nice-to-have，1 天）+ variance ablation（1 天）等 lower-priority blocks 挤。

如果 pilot D12 是黄灯：仍然做这三件，因为它们能让 paper 从"borderline reject"变成"borderline accept"；但要做好降级到 Findings 的准备。

如果 pilot D12 是红灯：放弃 ARR May cycle，转 ARR August，把这三件作为下一轮迭代的核心。
