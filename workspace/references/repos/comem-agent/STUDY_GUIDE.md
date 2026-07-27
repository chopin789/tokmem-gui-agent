# CoMEM 学习重点与后续计划

## 到目前为止做了什么

### 已完成的工作

1. **环境搭建**: 在 H800 服务器上搭建了完整的 CoMEM 推理环境
   - comem 虚拟环境（Python 3.10）: 项目依赖（beartype, playwright, faiss, transformers 等）
   - infer 虚拟环境（Python 3.10）: vLLM 0.17.1 + torch 2.10.0 推理服务
   - Playwright + Chromium headless shell: 无头浏览器环境

2. **模型部署**: 通过 vLLM 部署了两个模型服务
   - Qwen2.5-VL-7B-Instruct（主模型，端口 8008）
   - UI-TARS-1.5-7B（grounding 兜底模型，端口 8009）

3. **数据准备**: 下载了 MMInA 测试数据（6 个 domain）

4. **Baseline 实验验证**: 成功跑通了 wikipedia domain 的 baseline
   - 整个 pipeline 验证通过: 任务加载 → 浏览器启动 → 模型推理 → 动作执行 → 结果评估
   - 任务失败主要是网络超时导致，不是代码/模型问题

---

## 你需要重点理解和掌握的内容

### 第一层：理解系统架构（本周）

#### 1. 推理时的数据流

这是整个系统的核心流程，你需要能画出来并向别人讲清楚：

```
用户任务指令
    ↓
[当前截图] → CLIP 编码 → FAISS 检索 top-k 相似轨迹
    ↓                              ↓
    ↓                    Q-Former 编码为连续 embedding
    ↓                              ↓
    └──────── 拼接到 VLM 输入层 ←──┘
                   ↓
              VLM 推理（Qwen2.5-VL-7B）
                   ↓
            输出结构化动作（CLICK/TYPE/SCROLL...）
                   ↓
            Playwright 执行动作
                   ↓
            获取新截图 → 重复直到 STOP 或达到 max_steps
```

**重点文件**: 
- `agent/agent.py` — Agent 的决策循环
- `agent/llm_config.py` — 模型加载与调用
- `memory/experience_memory.py` — 记忆检索逻辑

#### 2. 连续记忆 vs 文本记忆

这是论文的核心 contribution，你需要理解为什么连续记忆比文本记忆好：

- **文本记忆**: 把轨迹压缩为文字描述 → 上下文长度膨胀 + 丢失视觉细节
- **连续记忆**: 把轨迹编码为 8 个固定长度的 embedding → 上下文极短 + 保留视觉信息
- **关键发现**: 连续记忆的性能随 memory size 和 retrieval depth 单调递增，文本记忆在超过 ~10 个检索项后反而下降

**对应论文**: Figure 1 的 scaling law 曲线

#### 3. 记忆编码器的训练

理解 Q-Former + LoRA 是怎么把轨迹压缩成 8 个 token 的：

- Q-Former 来自 BLIP-2，本质是一组可学习的 query token
- 输入: 完整轨迹（截图 + 动作序列）
- 输出: 8 个固定维度的连续向量
- 训练: LoRA rank=16，共享所有 Q-Former 层，只训练 1.2% 参数
- 数据: 1500 条高质量轨迹，每个 step 配 top-3 检索记忆
- 硬件: 单卡 H100，20 小时

**对应代码**: `CoMEM-Agent-train/` 目录

### 第二层：理解评估体系（下周）

#### 4. 三个 Benchmark 的差异

| Benchmark | 环境 | 评估方式 | 特点 |
|-----------|------|----------|------|
| MMInA | 真实网站（Wikipedia/Shopping） | string_match + LLM-as-Judge | 多跳推理，需要跨网站操作 |
| Mind2Web | 缓存网页快照（离线） | 动作匹配 | 137 个真实网站，测试 OOD 泛化 |
| WebVoyager | 15 个真实网站（在线） | LLM-as-Judge | 高度动态的多模态环境 |

#### 5. SOM 标注与 Grounding

Agent 需要在截图上精确定位 UI 元素。CoMEM 的做法：
- 主模型输出动作意图（"点击搜索框"）
- SOM（Set-of-Mark）方法给截图上的每个 UI 元素标注 ID
- 如果主模型输出的 ID 无效 → 用 UI-TARS 做兜底 grounding

**对应代码**: `tools/gui_tools.py`，`agent/agent.py` 中的 grounding 逻辑

### 第三层：为后续工作做准备

#### 6. 数据飞轮的四个阶段

这是论文的第二个 contribution，理解它对你后续做改进很重要：

1. **环境发现**: SerpAPI 搜索 → 发现新网站
2. **任务生成**: VLM 看截图 → 生成可执行的任务描述
3. **轨迹执行**: Agent 模型执行任务 → 收集轨迹
4. **质量检查**: SEAgent-1.0-7B 判断任务是否成功 → 保留成功轨迹

**对应代码**: `data_preparation/` 目录，`CoMEM-Agent-train/`

#### 7. 论文的 Limitation（你的改进方向）

论文自己提到的局限性，这些都是潜在的研究切入点：

- **检索漂移**: 极端 UI 变化时检索可能失效 → 可以引入自适应检索策略
- **记忆新鲜度/去重**: 大规模记忆库缺乏淘汰机制 → 参考 HyMEM 的图演化
- **仅截图输入**: 忽略了非视觉状态（DOM 结构等）→ 可以做多模态记忆
- **单调检索**: 所有 step 用相同的 top-k → 可以根据 uncertainty 动态调整

---

## 接下来的行动计划

### 本周剩余时间
- [ ] 精读 `agent/agent.py` 和 `memory/experience_memory.py`，理解推理循环
- [ ] 在网络稳定时跑完 wikipedia domain 的完整评估（308 tasks）
- [ ] 尝试开启 CoMEM（连续记忆），对比 baseline 效果

### 下周
- [ ] 精读 HyMEM 论文，对比它和 CoMEM 在记忆设计上的差异
- [ ] 跑 Mind2Web（离线评估，不依赖网络）
- [ ] 开始搭建 OSWorld Docker 环境（为 MGA 方向做准备）

### 两周后
- [ ] 确定自己论文的改进方向，和导师讨论
- [ ] 开始实现改进方案的原型

---

## 关键论文阅读顺序

1. **CoMEM** (已读) — 你当前在复现的工作
2. **HyMEM** — 图结构记忆，CoMEM 的直接改进方向
3. **CoMEM 原版** (Wu et al., 2025, "Towards General Continuous Memory for VLMs") — Q-Former 编码器的原始设计
4. **BLIP-2** (Li et al., 2023) — Q-Former 的来源，理解编码器架构
5. **SeeAct** (Zheng et al., 2024) — 截图式 GUI Agent 的范式
6. **Agent Workflow Memory** (Wang et al., 2025) — 另一种记忆方案，做对比用
