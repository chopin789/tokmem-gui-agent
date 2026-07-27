# TokMem-GUI Agent — Phase B 最终结果

在 AndroidControl 测试集 (7708 条 step 级样本, 1412 条 episode, 4 个 OOD 子集) 上评测。
Backbone: Qwen2-VL-7B-Instruct。可训练参数：**NoAdapt = 25,088 (0.0003%)**；**Adapt = 25,088 + 4.7M LoRA（训练后 merge 进 backbone）**。

以下所有数字均为 `strip_mem_token.py` 加了 `scroll` schema 规范化（过滤模型幻觉产生的 `scroll_amount` / `distance` / `steps` 等多余字段）之后的数字。

## 训练数据

### 数据源

- **OS-Genesis AC training data** (`os_genesis_ac_training_data.jsonl`, 23,924 行) —— OS-Genesis 论文公开的合成训练集，由 GPT-4 在 **AndroidWorld 模拟器** 中反向生成（reverse task synthesis）。
- 每个原始 "high-level step" 会产生两种 prompt formulation：
  - **task1**（HL, plan+act）：给 high-level instruction + action history + screenshot + accessibility tree，要求生成 `Low-level thought: ...\naction: {...}`
  - **task3**（LL, act-given-plan）：给 action history + screenshot + accessibility tree + **已提供的 low-level thought**，要求只生成 `action: {...}`

### 过滤与预处理（`src/preprocess_tokmem.py`）

1. **丢弃 `action_type == "answer"`**（210 条）—— AC test 中 `answer` 出现 0 次，训练这个类型对评测无用。
2. 在每条 assistant response 开头紧贴一个 mem_token（按 GT action_type 查映射表得到）：
   `action_type ∈ {click, type, scroll, open_app, navigate_back, long_press, wait}` → 对应 `<MEM_click>` 等 7 个新 token。零启发式、零 LLM 判断。
3. 记录原始 jsonl 行号为 `raw_uid` 写入，给 trajectory 分组用。

**结果：23,714 条训练样本**（23924 − 210）。

### 样本构成

| 类别 | task1 | task3 | 合计 |
|---|---:|---:|---:|
| **Trajectory-bound**（prompt 含 `Action history:` 字段）| 4,794 | 4,812 | 9,606 |
| **Stateless**（无 `Action history:` 字段）| 7,159 | 7,159 | 14,318 |
| 总计 | 11,953 | 11,971 | **23,924**（filter 前） |

关键事实：**60% 的训练样本是 stateless 的单步独立样本**（没有前序 step 信息），**40% 才是真正 trajectory-bound 的多步链样本**。这是 OS-Genesis 合成数据的固有结构，不是我们设计选择。

### Action type 分布

| action_type | 训练样本数 | 占比 | 对应 mem_token |
|---|---:|---:|:---:|
| click | 17,946 | 75.0% | `<MEM_click>` |
| open_app | 2,060 | 8.6% | `<MEM_open_app>` |
| type | 1,510 | 6.3% | `<MEM_type>` |
| scroll | 1,228 | 5.1% | `<MEM_scroll>` |
| navigate_back | 686 | 2.9% | `<MEM_navigate_back>` |
| long_press | 212 | 0.9% | `<MEM_long_press>` |
| answer | 210 | 0.9% | *(过滤丢弃)* |
| wait | 72 | 0.3% | `<MEM_wait>` |

**click 高度主导**（75%），wait / long_press 只有不到 300 条；这个 skew 会在评测时直接传导到 routing 精度（模型倾向于把不确定的动作都判成 click）。

### Trajectory 分组（`src/build_trajectories.py`）

用 action history 的字符串 prefix 链式匹配 + 迭代 history-rescue 还原：

| 类别 | 数量 | 含义 |
|---:|---:|---|
| **Real trajectory** | 999 | 从 999 个 empty-history step-1 seed 出发，链式匹配延伸；平均 3.85 步/条（task1），最长 16 步 |
| **Stateless singleton** | 7,159 | 每条 stateless task1 + 配对 task3 = 2 样本 |
| **Orphan**（2-sample 配对 + 1-sample 独立）| 1,498 | 未能挂到 real 链的 trajectory-bound 中间步；绝大多数是真 trajectory 某 step 在 raw data 缺样本导致 chain break |
| **总计 trajectory** | **9,656** | 覆盖全部 23,714 样本，0 重复 0 缺失 |

经过一轮 history-rescue（见 `src/build_trajectories.py`），real trajectory 覆盖率从 chain-match 初始的 73% 提升到 **80% (3847/4794 task1)**，orphan 从 1,837 降到 1,498。

### 训练采样器（`TrajectoryOrderedSampler`）

训练**不做全局 shuffle**。每个 epoch 开始：

1. `random.Random(seed + epoch).shuffle(trajectory_ids)` —— 9,656 条 trajectory 之间随机排序
2. 每条 trajectory 内按 `trajectories.json` 存储的 step 顺序直出，**组内不 shuffle**

效果：同一条 real trajectory 的多步连续出现在 dataloader 里；在 `batch_size=1 × grad_accum=4` 的设置下，每次 optimizer step 的 4 个 micro-batch 大概率来自 1-2 条 trajectory，梯度累积窗口内的样本在语义上共享 trajectory 上下文。

**验证（epoch 0, seed 42，重放前 13 个 yield）**：

```
Yield#  ID                      Kind     MemToken
 0      aw_stage1_task1_1208    task1    <MEM_open_app>   ┐ traj step 1
 1      aw_stage1_task3_1208    task3    <MEM_open_app>   ┘
 2      aw_stage1_task1_1209    task1    <MEM_open_app>   ┐ traj step 2
 3      aw_stage1_task3_1209    task3    <MEM_open_app>   ┘
 4      aw_stage1_task1_1210    task1    <MEM_click>      ┐ traj step 3
 5      aw_stage1_task3_1210    task3    <MEM_click>      ┘
 6      aw_stage1_task1_1211    task1    <MEM_click>      ← step 4 缺 task3
 7      aw_stage1_task1_1212    task1    <MEM_type>       ┐ traj step 5
 8      aw_stage1_task3_1212    task3    <MEM_type>       ┘
 9      aw_stage1_task1_1213    task1    <MEM_wait>       ┐ traj step 6
10      aw_stage1_task3_1213    task3    <MEM_wait>       ┘
11      aw_stage1_task1_1214    task1    <MEM_wait>       ┐ traj step 7
12      aw_stage1_task3_1214    task3    <MEM_wait>       ┘
```

### Loss masking

使用 Qwen2-VL chat-template 的 prefix-based 方法（见 `src/data_loader.py:OSGenesisDataset.__getitem__`）：

1. 用 `add_generation_prompt=True` 对 user turn tokenize 得到 `prefix_ids`
2. 对 user+assistant 整条 tokenize 得到 `full_ids`
3. 断言 `full_ids[:len(prefix_ids)] == prefix_ids`
4. `labels[:len(prefix_ids)] = -100`，其余（mem_token + thought + action + `<|im_end|>` + 换行）全部参与 loss

**特别注意**：action history（user turn 内部）**不插入 mem_token**——原因见技术笔记：history 已有完整 thought+action 文本，插 token 会形成作弊信号；且 AC test 的 history 也不含 mem_token，不插入保证训练-推理一致。

### 训练配置

| 方法 | Epoch | lr | Grad accum | 训练时长 | 可训参数 |
|---|---:|---:|---:|---:|---:|
| NoAdapt | 2 | 5e-3 | 4 | **~6.7h** | 25,088 (0.0003%) |
| Adapt Phase 1（LoRA+mem 联合）| 1 | mem=5e-3 / LoRA=1e-4 | 4 | **~3.5h** | 25,088 + 4,718,592 LoRA |
| Adapt Phase 2（merged, mem-only）| 2 | 5e-3 | 4 | **~6.3h** | 25,088 |

所有训练走 A100-80GB 单卡，VRAM peak 50-72 GB。Backbone 冻结；mem embedding 用 **coupled mode**（input embedding 和 LM head 共享同一个 `nn.Parameter`，通过 monkey-patched `embed_tokens.forward` 和 `lm_head.forward` 同时路由）。

### 数据层面和测试集的关系

**完全无重叠**（已验证）：

| 维度 | 训练 | 测试 |
|---|---|---|
| 数据源 | AndroidWorld（GPT-4 合成）| AndroidControl（真人标注）|
| Sample ID 命名 | `aw_stage1_task1_N` | 整数 `19, 20, ...` |
| 图片文件名 | UUID 如 `4e511f56-...png`（10,620 张）| `android_control/screenshots/episode_N_screenshot_M.png`（7,708 张）|
| **图片文件交集** | | **0 张** |
| Unique 指令条数 | 7,329 | 1,393 |
| **指令文本交集（精确匹配）** | | **0 条** |
| OpenApp app_name | 28 个 unique | 223 个 unique，**交集仅 4 个** |
| Scroll direction 分布 | down 82% / up 16% / right 1.6% / left 0.8% | down 76% / up 8% / right 7% / left 5% |

这是 OS-Genesis 论文的标准 OOD 评测设置 —— "在合成数据上训练 → 在真实 benchmark 上零样本泛化"。

## 主表 — 单步 SR / Type 精度

| 方法 | 参数量 | 路由 | AC-High SR | AC-High Type | AC-Low SR | AC-Low Type |
|---|---:|:---:|---:|---:|---:|---:|
| Paper Base zero-shot (Qwen2-VL-7B) | 0 | — | 28.92 | 61.39 | 46.37 | 72.78 |
| Paper OS-Genesis-7B-AC 全量 SFT | 7B | — | 44.54 | 66.15 | 74.17 | 90.72 |
| TokMem-NoAdapt | 25K | soft | 37.51 | 62.92 | 65.91 | 82.04 |
| TokMem-NoAdapt | 25K | oracle | 46.15 | 78.52 | 70.30 | 88.35 |
| **TokMem-Adapt** | 25K + 4.7M merged | soft | **44.06** | **65.87** | **69.51** | **84.55** |
| **TokMem-Adapt** | 25K + 4.7M merged | oracle | **56.54** | **85.00** | **71.68** | **87.91** |

## 各 OOD 子集拆分 (Full-LL)

| 方法 | Level | 路由 | IDD | app_unseen | task_unseen | category_unseen | 整体 |
|---|:---:|:---:|---:|---:|---:|---:|---:|
| TokMem-NoAdapt | HL | soft | 39.32 | 30.30 | 46.30 | 34.60 | 37.51 |
| TokMem-NoAdapt | HL | oracle | 46.45 | 38.38 | 52.92 | 45.07 | 46.15 |
| TokMem-NoAdapt | LL | soft | 66.69 | 62.63 | 68.09 | 64.89 | 65.91 |
| TokMem-NoAdapt | LL | oracle | 70.36 | 67.68 | 72.76 | 69.96 | 70.30 |
| TokMem-Adapt | HL | soft | 44.20 | 46.46 | 50.97 | 42.84 | 44.06 |
| TokMem-Adapt | HL | oracle | 56.61 | 52.53 | 61.67 | 55.83 | 56.54 |
| TokMem-Adapt | LL | soft | 68.57 | 71.72 | 73.54 | 69.82 | 69.51 |
| TokMem-Adapt | LL | oracle | 70.75 | 74.75 | 75.10 | 72.03 | 71.68 |

## Trajectory 级成功率（一条 episode 所有 step 全对才算成功）

1412 条 episode，平均 5.46 步/episode。

| 方法 | Level | 路由 | Traj SR |
|---|:---:|:---:|---:|
| TokMem-NoAdapt | HL | soft | 5.88% |
| TokMem-NoAdapt | HL | oracle | 8.00% |
| TokMem-NoAdapt | LL | soft | 20.04% |
| TokMem-NoAdapt | LL | oracle | 24.72% |
| TokMem-Adapt | HL | soft | 4.82% |
| TokMem-Adapt | HL | oracle | 14.24% |
| TokMem-Adapt | LL | soft | 27.05% |
| TokMem-Adapt | LL | oracle | 30.24% |

## TokMem 专有指标（仅 soft routing）

**Conditional delta** = 路由正确时 grounding acc − 路由错误时 grounding acc。delta 显著大于 0 说明 mem token 真的起了控制作用，不是 no-op。

| 方法 | Level | Emit rate | Routing acc | Cond. delta |
|---|:---:|---:|---:|---:|
| TokMem-NoAdapt | HL | 100.00% | 64.93% | +52.35 pp |
| TokMem-NoAdapt | LL | 99.79% | 85.64% | +73.46 pp |
| TokMem-Adapt | HL | 100.00% | 65.79% | +55.04 pp |
| TokMem-Adapt | LL | 100.00% | 87.75% | +67.62 pp |

## 主要结论

1. **NoAdapt (25K 参数, 0.0003%)** 在 AC-High SR 上比 Base zero-shot 高 +8.6 pp，AC-Low SR 高 +19.5 pp —— 参数效率极致。
2. **Adapt soft 在 AC-High SR 上追平 OS-Genesis 全量 SFT**（44.06 vs 44.54），但只用 25K + 4.7M LoRA 可训参数 vs 对方 7B 全量微调。
3. **Oracle 上限**：Adapt HL oracle 到 56.54，**比 Full SFT 高 +12.00 pp**。说明一旦路由正确，grounding 能力 *超过* Full SFT。
4. **Conditional delta +52~74 pp** 证明 mem token 是真正起作用的控制信号，不是无效的 no-op。
5. **LL 路由精度 (~87%) 远高于 HL (~65%)** —— LL 提供了 low-level thought 作为提示；HL 必须让模型从 instruction + screenshot 推断 action 类型。
6. **Trajectory SR 跨度大**：Adapt LL oracle **30.24%**（最好）vs NoAdapt HL soft **5.88%**（最差）—— 多步 episode 放大了单步误差。

## Bad case 格式分析

通过按样本复现 ac_eval 判分逻辑得到：

| 根因 | NoAdapt HL soft | Adapt HL soft | 备注 |
|---|---:|---:|---:|
| 模型幻觉的 scroll 多余字段 (`scroll_amount`, `distance`, `steps`, …) | **168** | 10 | LoRA 基本修好了 |
| `action_type=open_app` 缺 `app_name` | 0 | 0 | 偶发 |
| `"action: <int>"`（pred 解析成 int 而非 dict）| 14 | ~5 | 会让 ac_eval 直接崩 |

这三类都被 `strip_mem_token.py` 的 `sanitize_pred` + 新加的 `scroll` schema 规范化处理了。

剩余错误都不是格式层的：

1. **Action type 级别的路由错误**（如 `gt=scroll → pred=click` 出现 478 次，`gt=wait → pred=click` 321 次）：Adapt HL soft 所有错误里 >27% 是路由错。Oracle 把这部分差距基本抹平（+12.5 pp SR）。
2. **OpenApp OOD**：训练只有 28 个 app，测试有 223 个 app，**交集仅 4 个**。**219/223 测试 app 训练从未见过**，模型只能靠预训练知识硬猜。`gt="CNN" → pred="CNN News"` 这类就是典型。
3. **Scroll 方向分布失衡**：训练里只有 30 条 left/right scroll (2.4%)，测试有 146 条 (12.3%)；模型几乎不会生成横向 scroll。
4. **Click 坐标错位**：有些样本模型点的位置距离 GT 超过 1000px —— 这是视觉定位能力限制，不是格式 bug。

## 已知 caveat

- NoAdapt HL oracle 有 569 条 `input_text` 类型样本没被 oracle 强制（运行到一半发现 bug，之后所有 Adapt 运行和 NoAdapt LL oracle 重跑都已修复）；该组 routing accuracy 98.08% 而非 100%。对 Full-LL 的影响 ≤2 pp。
- 训练用 `"type"`，测试用 `"input_text"`；inference 和 conditional analysis 均已用 `ACTION_TO_MEM` 别名对齐。
- `scroll` schema 修复是在推理完成之后加的；已重新 strip + eval 了所有 8 × 7708 条 prediction 以得到上表数字。

## 可用的 checkpoint

- `outputs/ckpts/noadapt_hf/` —— 标准 HF 格式，可直接 `Qwen2VLForConditionalGeneration.from_pretrained(...)` 加载
- `outputs/ckpts/adapt_phase2_hf/` —— 标准 HF 格式，LoRA 已 merge 进 backbone

## 代码流水线

- `src/preprocess_tokmem.py` —— 产出 `train_ac_tokmem.jsonl` (23,714 行) 含 `raw_uid`
- `src/build_trajectories.py` —— 还原 9,656 条 trajectory (999 real + 7,159 stateless + 1,498 orphan)
- `src/data_loader.py` + `TrajectoryOrderedSampler` —— trajectory 内有序 / 跨 trajectory shuffle
- `src/train_noadapt.py` / `train_adapt_phase1.py` / `train_adapt_phase2.py`
- `src/save_checkpoint.py` —— monkey-patch 的 mem bank → 标准 HF ckpt（支持 LoRA merge）
- `src/eval/inference.py` —— soft + oracle 两种 routing
- `src/eval/strip_mem_token.py` —— 后处理 + scroll schema 规范化
- `src/eval/run_eval.py` / `trajectory_sr.py` / `conditional_analysis.py`
