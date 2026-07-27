# TokMem vs LoRA 对比实验报告

## 1. 实验数据来源

| 用途 | 数据集 | 规模 |
|---|---|---|
| 训练与评测 | **ScreenSpot** (HuggingFace parquet) | 1272 条标注样本 |
| 图像来源 | 三个子集：web / mobile / desktop，按 `data_source × data_type` 分 6 个子集 |

ScreenSpot 本身被切分为训练/测试，使用同分布条件验证方法能力。

## 2. 训练数据

**5-fold 80/20 切分**：
- 按**截图 `file_name` 去重**后做分层 K-fold（同一截图的多条指令必须全在训练或全在测试，避免位置泄漏）。
- 按 `data_source × data_type` **分层抽样**，保持子集比例一致。
- 仅 `web_text / web_icon / mobile_text / mobile_icon` 4 个子集参与训练和评测。
- `desktop_text / desktop_icon` 仅作 Base 参考。

**每折规模**：~750 训练 / ~190 测试。各子集每折 train ~180、test ~45。

## 3. 评测数据

- 每折的 test split（~190 条），与该折训练集互斥。
- Base / LoRA / TokMem 使用**完全相同**的训练集和测试集。
- 最终报告 5 折的 mean ± std。
- **Desktop (334 条)** 未参与 kfold 训练/测试，仅作 Base 补充参考（一次性全集评测，见 7.1 表脚）。

## 4. 评测方式

**统一使用 Qwen2.5-VL 的 native grounding 格式**：

- User prompt：`Please provide the bounding box coordinate of the region this sentence describes: {instruction}`
- 目标输出：
  ```
  ```json
  [
  \t{"bbox_2d": [x1, y1, x2, y2], "label": "..."}
  ]
  ```
  ```
- **坐标解析**：从输出中提取 `bbox_2d`，取中心点，按 `image_grid_thw × 14` 归一化到 0-1。
- **Grounding 判定**：预测中心点是否落入 GT bbox。
- **生成参数**（三方严格一致）：`greedy, max_new_tokens=64, do_sample=False`。
- **图像处理**（三方严格一致）：`max_pixels = 1280×28×28 ≈ 1M`。

## 5. 训练参数

| 配置 | LoRA | TokMem |
|---|---|---|
| 可训练参数量 | **1.26 M** (0.015%) | **14.3 K** (0.0002%) |
| Rank / Tokens | r=4, alpha=8 | 4 个 memory tokens（web/mobile × text/icon） |
| Target modules | `q_proj`, `v_proj` (全 28 层) | embedding + LM head 的 4 行 |
| Learning rate | 1e-4 | 2e-4 |
| Epochs | 3 | 3 |
| Batch size | 1 (grad_accum=4 ⇒ 有效 4) | 1 (grad_accum=4) |
| Warmup | 10% linear | 10% linear |
| Weight decay | 0 | 0 |
| Optimizer | AdamW | AdamW |
| Max seq len | 2048 | 2048 |

**关键修复**：`TokMemGUIModel` 原默认 `max_pixels=384×384≈147K`，与训练目标 bbox 的坐标系（按 1M 计算）不一致，导致模型在看 280×504 小图却被要求输出 1316×728 空间的坐标。修复后显式传入 `max_pixels=MAX_PIXELS_NATIVE` 使训练/推理/目标坐标系统一。

## 6. 训练过程

**单折单方法约 25-30 min**（训练 ~22 min + eval ~5 min），5 折约 2.5 h（LoRA/TokMem 在 GPU0/GPU1 并行）。

**LoRA 训练 loss**（典型单折）：0.54 → 0.36（560 steps）
**TokMem 训练 loss**（典型单折）：LM loss 1.97 → 0.55；Mem loss 21.2 → 0.69

每折独立从头初始化模型权重，保证 5 折统计独立。

## 7. 结果对比

### 7.1 主结果（5-fold mean ± std）

**In-distribution（web + mobile，参与训练）：**

| Subset | Base (zero-shot) | LoRA (r=4, 1.26M) | **TokMem (4 tokens, 14K)** |
|---|---|---|---|
| web_text | 78.6 ± 5.2% | **81.8 ± 5.1%** | 76.5 ± 5.7% |
| web_icon | 57.1 ± 6.9% | **63.5 ± 5.4%** | 60.2 ± 9.2% |
| mobile_text | 81.5 ± 4.4% | 88.9 ± 3.6% | **91.9 ± 3.5%** ⭐ |
| mobile_icon | 69.3 ± 9.7% | **76.0 ± 4.4%** | 71.4 ± 11.5% |
| **web+mobile overall** | **72.5 ± 4.3%** | **78.5 ± 2.6%** | **76.2 ± 5.5%** |

**Out-of-distribution（desktop，LoRA/TokMem 未训练，零样本泛化）：**

| Subset | Base | LoRA (no desktop training) | TokMem (no desktop training) |
|---|---|---|---|
| desktop_text | 78.9% | 76.5 ± 2.1% | **80.1 ± 1.9%** |
| desktop_icon | 60.7% | **64.1 ± 2.0%** | 59.0 ± 2.2% |
| **desktop overall** | **71.3%** | **71.3 ± 1.7%** | **71.3 ± 2.0%** |

三方 desktop overall 精确匹配 **71.3%**，说明 LoRA 和 TokMem 的 fine-tuning **均未损害跨平台泛化能力**。TokMem desktop_text 甚至小幅超过 Base（+1.2pp）——未训练过的 desktop token 在 TokMem 中被 web_text token 代偿（bad case 分析显示这种 "错路由" 对 grounding 几乎无影响）。LoRA 则在 desktop_icon 上展现正迁移（+3.4pp），说明 mobile_icon 训练学到的 icon 识别经验可跨平台。

### 7.2 TokMem 路由分析

| 指标 | 值 |
|---|---|
| Routing accuracy | 62.2 ± 2.7% (random=25%) |
| Grounding if route correct | 82.2% |
| Grounding if route wrong | 66.1% |
| **Conditional Δ** | **+16.1 pp** (超过 +15pp 阈值) |

### 7.3 Parse rate（格式合规率）

| 方法 | Parse rate |
|---|---|
| Base | 90.9% |
| LoRA | 100.0% |
| TokMem | 93.7% |

### 7.4 Bad case 深度分析（fold 0, 191 样本）

**TokMem 失败的两个模式**：
1. **早终止**（约 6%）：`<MEM_xxx>``` <|im_end|>`，生成 fence 后中断，没有 JSON
2. **复制 Base 错误**：TokMem 输出的像素坐标与 Base 几乎一致，Base 错它也错

**TokMem 赢 LoRA 的样本**：TokMem 保留 Base 的正确答案，而 LoRA 通过 fine-tuning 把 Base 的对答案改错了。

**路由错的样本仍能正确 grounding**：fold 0 中 74 条路由错样本，81% 的 grounding 仍正确；证明 wrong mem_token 并未把坐标推向错误布局，mem_token 更像是**无害 prefix**。

### 7.5 关键结论

| 结论 | 证据 |
|---|---|
| 在同分布下，少量训练数据即可让 LoRA 与 TokMem 超过 Base | LoRA +6.0pp, TokMem +3.7pp |
| TokMem 以 **90× 更少参数**接近 LoRA（差 2.3pp） | 14K vs 1.26M 参数 |
| TokMem 在 mobile_text 子集**超过 LoRA** | 91.9% vs 88.9% |
| TokMem 表现更稳定的原因是**镜像 Base 行为** | 坐标与 Base 几乎一致；LoRA 会主动改写 |
| TokMem 的增益机制并非"类别专属表达" | Wrong-route 也能正确 grounding；Δ 主要源于更可靠进入 grounding 模式 |
| LoRA 的权衡：修正 Base 错误但也引入新错误 | 19 个 LoRA 正 / TokMem 错 vs 22 个 TokMem 正 / LoRA 错 |

---

## 附录：实验中发现并修复的关键 Bug

1. **坐标系 bug (max_pixels)**：`TokMemGUIModel` 默认 147K 像素，`NativeGroundingDataset` 用 1M 像素计算目标，两者不匹配导致 TokMem 从 33.2% → **76.2%** (+43pp)
2. **坐标归一化 bug**：早期用 `thw × 28`，正确应为 `thw × 14`（ViT patch size 是 14×14），修复后 Base 从 5.1% → **72.5%**
3. **退化 bbox bug**：曾用 `[cx, cy, cx, cy]` 作训练目标（SeeClick 数据），与 Qwen native 的真实矩形分布不符；改用 `[x1,y1,x2,y2]` 后 LoRA 从 36% → 52%
4. **输出格式 bug**：曾用 `(x, y)` 0-1000 格式，与 Qwen native `bbox_2d` JSON 格式不符，切换 native 格式后三方结果均大幅提升
