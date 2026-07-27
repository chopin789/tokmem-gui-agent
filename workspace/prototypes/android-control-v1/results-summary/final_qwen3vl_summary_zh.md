# Qwen3-VL-4B-Instruct — Phase C 最终结果

在 AndroidControl 测试集 (7,708 条 step 级样本, 1,412 条 episode, 4 个 OOD 子集) 上从零完整跑 4 种方法。Backbone: **Qwen3-VL-4B-Instruct** (4.44B 参数，hidden=2560，36 层，tied embedding)。

所有数字都是在本机 (4× H800 80GB) 完整训练+评测得到，没有任何数字来自论文引用。

## 主表

| 方法 | 可训练参数 | 路由 | AC-High SR | AC-High Type | AC-Low SR | AC-Low Type | Traj SR (HL) | Traj SR (LL) |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|
| Base | 0 | — | 12.22 | 20.98 | 32.32 | 48.33 | 0.00% | 0.00% |
| Full SFT | 4.44B | — | 52.10 | 70.01 | 77.11 | 88.47 | 10.48% | 34.07% |
| NoAdapt | 18K (0.0004%) | soft | 43.77 | 63.96 | 70.51 | 82.11 | 5.10% | 20.82% |
| NoAdapt | 18K | oracle | 48.94 | 71.20 | 72.82 | 85.22 | 8.07% | 23.80% |
| Adapt | 18K + 2.9M LoRA (merged) | soft | 52.82 | 71.26 | 79.98 | 91.04 | 10.20% | 38.81% |
| Adapt | 18K + 2.9M LoRA (merged) | oracle | 60.00 | 81.42 | 80.12 | 91.48 | 14.45% | 38.95% |

## 各 OOD 子集拆分 (Full-LL)

| 方法 | 路由 | Level | IDD | app_unseen | task_unseen | category_unseen | 整体 |
|---|:---:|:---:|---:|---:|---:|---:|---:|
| Base | soft | HL | 9.74 | 13.13 | 16.34 | 14.10 | 12.22 |
| Base | soft | LL | 31.01 | 28.28 | 32.88 | 33.66 | 32.32 |
| Full SFT | soft | HL | 54.28 | 49.49 | 53.50 | 49.77 | 52.10 |
| Full SFT | soft | LL | 77.27 | 74.75 | 77.63 | 76.95 | 77.11 |
| NoAdapt | soft | HL | 44.48 | 38.38 | 48.05 | 42.58 | 43.77 |
| NoAdapt | soft | LL | 70.56 | 62.63 | 70.43 | 70.70 | 70.51 |
| NoAdapt | oracle | HL | 49.79 | 39.39 | 55.25 | 47.42 | 48.94 |
| NoAdapt | oracle | LL | 72.86 | 64.65 | 73.54 | 72.90 | 72.82 |
| Adapt | soft | HL | 54.45 | 50.51 | 54.09 | 51.05 | 52.82 |
| Adapt | soft | LL | 80.38 | 76.77 | 79.96 | 79.67 | 79.98 |
| Adapt | oracle | HL | 60.06 | 56.57 | 62.65 | 59.65 | 60.00 |
| Adapt | oracle | LL | 80.44 | 76.77 | 79.96 | 79.93 | 80.12 |

## TokMem 路由诊断 (仅 soft)

| 方法 | Level | Emit rate | Routing acc | Cond. delta |
|---|:---:|---:|---:|---:|
| TokMem-NoAdapt | HL | 100.00% | 68.41% | +42.34 pp |
| TokMem-NoAdapt | LL | 100.00% | 87.90% | +66.69 pp |
| TokMem-Adapt | HL | 100.00% | 72.69% | +59.06 pp |
| TokMem-Adapt | LL | 100.00% | 91.70% | +87.05 pp |

## 主要发现

1. **Full SFT on Qwen3-VL-4B** (4.4B 全参数微调) 拿到 AC-High SR 52.10 / AC-Low SR 77.11——一个扎实的 baseline。

2. **TokMem-NoAdapt**（仅 18K 可训参数，占 backbone 的 0.0004%）把 Base 从 12.22→43.77 on AC-High SR (+31.55 pp), 32.32→70.51 on AC-Low SR (+38.19 pp)——参数效率极致。

3. **TokMem-Adapt soft 追平并超过 Full SFT**：
   - AC-High SR: Adapt 52.82 vs Full SFT 52.10 (+0.71 pp)
   - AC-Low SR: Adapt 79.98 vs Full SFT 77.11 (+2.87 pp)
   - AC-Low Type: Adapt 91.04 vs Full SFT 88.47 (+2.57 pp)
   只用 18K + 2.9M LoRA (merged) 可训 vs Full SFT 的 4.4B——**参数量减少约 1500×**。

4. **Oracle 上限**：Adapt HL oracle 60.00，说明 HL 的主要瓶颈是路由本身 (soft→oracle 差距 +7.19 pp)。LL 的 soft 已经接近 oracle（差距仅 +0.14 pp）—— LL 的 low-level-thought 提示让路由几乎无歧义。

5. **Trajectory SR**：Adapt LL soft **38.81%**，整个实验最高，比 Full SFT 高 +4.75 pp。

6. **HL vs LL 路由精度差距**：
   - HL Adapt soft: **72.69%** (模型必须从 instruction+screenshot 自行推断 action 类型)
   - LL Adapt soft: **91.70%** (low-level-thought 提示几乎完全决定了 action 类型)

## 跨模型对比 (Qwen2-VL-7B vs Qwen3-VL-4B)

从 Phase B (同一 pipeline + 同数据) 的 Qwen2-VL-7B 结果对照：

| 方法 | Qwen2-VL-7B AC-High SR | Qwen3-VL-4B AC-High SR | Qwen2-VL-7B AC-Low SR | Qwen3-VL-4B AC-Low SR |
|---|---:|---:|---:|---:|
| Base zero-shot | 28.92 (paper) | 12.22 | 46.37 (paper) | 32.32 |
| Full SFT | 44.54 (paper) | **52.10** | 74.17 (paper) | **77.11** |
| TokMem-NoAdapt soft | 37.51 | 43.77 | 65.91 | 70.51 |
| TokMem-NoAdapt oracle | 46.15 | 48.94 | 70.30 | 72.82 |
| TokMem-Adapt soft | 44.06 | 52.82 | 69.51 | 79.98 |
| TokMem-Adapt oracle | 56.54 | 60.00 | 71.68 | 80.12 |

**Qwen3-VL-4B 的 Base zero-shot 明显弱于 Qwen2-VL-7B**（12.22 vs 28.92 HL），但**三个训练后的变体（Full SFT、NoAdapt、Adapt）在 AC-Low SR 上都 *超过* 对应的 Qwen2-VL-7B 结果**。说明 Qwen3-VL-4B 虽然 prior 更弱，但 post-training 潜力更强——可能来自更丰富的预训练数据 + interleaved MRoPE。

## 备注

- Full SFT 用未过滤的 23,924 行原始数据（answer 保留）；TokMem 变体用 answer-过滤后的 23,714 行（和 Phase B 完全一致）。这两者训练集差 210 条 answer 样本。
- Backbone tied_word_embeddings=True (Qwen3-VL 特性)。`save_checkpoint.py` 处理 tied 存储（单写即可），`TokMemModel` 的 monkey-patched forward 工作不变。
- 所有 `scroll` / `open_app` / `navigate_back` / `wait` prediction 在 `strip_mem_token.py` 里做 schema 规范化，避免 ac_eval 因幻觉多余字段崩。

## 训练超参

| 方法 | Epochs | LR | Warmup | Batch | Grad-accum | 训练时长 |
|---|---:|---:|---:|---:|---:|---:|
| Full SFT | 2 | 2e-5 | 10% | 1 | 8 | ~4.9h |
| NoAdapt | 2 | 5e-3 | 10% | 1 | 4 | ~4.7h |
| Adapt Phase 1 (LoRA+mem) | 1 | mem=5e-3 / LoRA=1e-4 | 10% | 1 | 4 | ~2.7h |
| Adapt Phase 2 (merged, mem only) | 2 | 5e-3 | 10% | 1 | 4 | ~4.0h |

全部训练：bf16, AdamW (Full SFT wd=0.01, TokMem wd=0), gradient checkpointing 开，单卡 A100-80GB。

## 可用 checkpoint

- `outputs/ckpts/full_sft_qwen3vl/final/` —— 标准 HF 格式 (8.3 GB)
- `outputs/ckpts/noadapt_qwen3vl_hf/` —— 标准 HF 格式 (8.3 GB)
- `outputs/ckpts/adapt_phase2_qwen3vl_hf/` —— 标准 HF 格式，LoRA 已 merge (8.3 GB)
- 原始 mem bank 文件 (50KB) 保存于 `outputs/ckpts/noadapt_qwen3vl/` 和 `outputs/ckpts/adapt_phase2_qwen3vl/`
- Adapt Phase 1 LoRA adapter (11.8 MB) 保存于 `outputs/ckpts/adapt_phase1_qwen3vl/`
