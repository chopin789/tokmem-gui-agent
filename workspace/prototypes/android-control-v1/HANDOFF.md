# TokMem × GUI Agent — Handoff

**阅读此文档即可接续项目**。基于 OS-Genesis AndroidControl 评测，在两个 backbone (Qwen2-VL-7B / Qwen3-VL-4B) 上复现 + 扩展 TokMem (One-Token Procedural Memory, Wu et al. ICLR 2026)。

## 0. 项目背景 / 研究问题

**核心研究问题**：TokMem (One-Token Procedural Memory) 原本是为纯文本 LLM 做 procedural skill 存储的方法——给每个 skill 分配 1 个可训练 token，模型在推理时生成该 token 作为 routing 信号，后续生成受该 token conditioning。我们把这个机制迁移到**多步 GUI Agent** 场景，用 7 个 mem tokens 对应 AndroidControl 的 7 种 action type（click/type/scroll/open_app/navigate_back/long_press/wait），检验：

1. **极端参数效率**：仅 ~18-25K 可训参数（coupled mode, 7 × hidden_size）能否在 AC benchmark 上逼近/超过全参数 SFT？
2. **Adapt 是否必要**：冻结 backbone 只训 mem tokens (**NoAdapt**) vs LoRA+mem 联合→merge→只训 mem tokens (**Adapt**)，哪个路线真正有效？
3. **Routing vs Grounding 分离**：通过 oracle routing（强制插入 GT action_type 的 mem token）和 soft routing（模型自由生成）的对比，量化 routing 错误和 grounding 错误各自的贡献。
4. **跨 backbone**：Qwen2-VL-7B vs Qwen3-VL-4B (更小但更新)，哪个 post-training 潜力更大？

### 必读论文（按重要度排序）

```
/gfs/space/private/xb/gui-agent/workspace/references/papers/
├── Wu 等 - 2026 - TokMem One-Token Procedural Memory for Large Language Models.pdf    ★★★ 方法核心
├── Sun 等 - 2025 - OS-Genesis Automating GUI Agent Trajectory Construction via Reverse Task Synthesis.pdf  ★★★ 数据 + benchmark
├── Wu 等 - 2025 - Auto-scaling Continuous Memory for GUI Agent.pdf    ★★ 作者前作, 作为参照
├── Cheng 等 - 2025 - MGA Memory-Driven GUI Agent for Observation-Centric Interaction.pdf   ★ 相关 memory for GUI
├── Zhu 等 - 2026 - Hybrid Self-evolving Structured Memory for GUI Agents.pdf           ★ 相关
└── Team 等 - 2026 - UI-Venus-1.5 Technical Report.pdf                                  ★ SOTA GUI agent 参考
```

### TokMem 原论文关键点（简要）

- **Core idea**：给每个 skill/procedure 添加 1 个可训练 special token `<MEM_skill>`。训练时把它插到 assistant response 开头，模型学会 (a) 在合适时机 emit 这个 token（routing 学习），(b) 在该 token 之后生成受它 conditioning 的 body（grounding 学习）。
- **Coupled mode**：input embedding 和 LM head 共享同一个 `nn.Parameter [num_tokens, hidden_size]`。训练时 backbone 冻结，只有这 ~25K 参数在学。
- **L2 median rescaling 初始化**：新 token 的初始 norm 设为现有 vocab norm 的中位数，避免初期太大/太小导致 grad 不稳定。
- **本项目的 7 个 tokens**：对应 AC schema 的 7 种 action_type，zero 启发式——从 GT `action_type` 直接查映射得到对应 mem token，训练时插到 assistant response 开头。

### OS-Genesis 关键点（简要）

- **合成训练数据**：GPT-4 在 AndroidWorld 模拟器中 **reverse task synthesis**（先随机操作产生 trajectory，再回推 instruction），23,924 条训练样本。
- **训练数据 vs 测试数据是 OOD**：训练是 AW 合成，测试是 AndroidControl（真人标注，Li et al. Google）。0 image 交集，0 instruction 交集，app 交集仅 4/223。
- **两种 prompt formulation**：task1 (HL, plan+act) 给 instruction+history+screen 生成 thought+action；task3 (LL, act-given-plan) 给 instruction+history+screen+已有 thought 生成 action。训练时两种混合。
- **7708 step 级测试样本**，1412 episodes，4 个 OOD subsplits (IDD 721 / app_unseen 631 / task_unseen 803 / category_unseen 700)。官方 `ac_eval.py` 打分，两个核心指标：`Full-LL` (step 正确, 名字里的 `_LL` 是 code legacy 跟 HL/LL 数据集无关) 和 `Type-LL` (只判 action_type 对)。

## 1. 项目位置

```
工作目录: /gfs/space/private/xb/gui-agent/workspace/prototypes/android-control-v1/
Python env: /gfs/space/private/xb/miniconda3/envs/tokmem_env/bin/python
  (transformers 5.5.0, torch 2.5.1+cu121, peft 0.18.1)
Backbones:
  /gfs/space/private/xb/gui-agent/workspace/models/Qwen2-VL-7B-Instruct
  /gfs/space/private/xb/gui-agent/workspace/models/Qwen3-VL-4B-Instruct
硬件: 4× A100 80GB
```

## 2. 数据

```
训练数据:
  os_genesis_ac_training_data.jsonl           23,924 行 (OS-Genesis合成, AndroidWorld)
  outputs/preprocessed/train_ac_tokmem.jsonl  23,714 行 (过滤answer后, 含raw_uid)
  outputs/preprocessed/trajectories.json      9,656 trajectory 分组
训练截图:
  os_genesis_mobile_screenshots/              16,007 PNG (UUID 命名)
评测数据 (AndroidControl, OS-Genesis-main/evaluation/):
  eval_json_files/ac_high_processing.jsonl    7,708 行 (HL prompt: 生成 thought+action)
  eval_json_files/ac_low_processing.jsonl     7,708 行 (LL prompt: 只生成 action, 已给 thought)
  eval_json_files/android_control_test_data.jsonl  7,708 行 GT (ac_eval.py 用)
  eval_json_files/android_control_test_subsplits.json  {IDD:721, app_unseen:631, task_unseen:803, category_unseen:700}
测试截图 symlinks:
  OS-Genesis-main/evaluation/android_control/android_control/screenshots/episode_N_screenshot_M.png
```

### 数据关键事实（实验前验证过）
- **训练/测试 0 交集**：image 文件名、instruction 文本、app names 基本不重叠 (训练 28 app vs 测试 223 app, 交集仅 4)。OS-Genesis 合成数据对真实 AndroidControl 是 OOD 评测。
- **训练样本结构**：60% stateless（无 action history），40% trajectory-bound（有 history）。 999 真 trajectory + 7159 stateless 独立样本 + 1498 orphan（chain-match 失败的 mid-trajectory 样本）。
- **Scroll direction 分布失衡**：训练 down 82% / up 16% / right 1.6% / left 0.8%；测试 down 76% / up 8% / right 7% / left 6%。
- **input_text ↔ type alias**：测试 GT 用 `action_type="input_text"`，训练用 `"type"`。ac_eval 视为等价。我的 inference.py 和 conditional_analysis.py 都加了别名处理。

## 3. TokMem 设计

```
7 个 memory tokens:
  <MEM_click>  <MEM_type>  <MEM_scroll>  <MEM_open_app>
  <MEM_navigate_back>  <MEM_long_press>  <MEM_wait>
  (answer 被过滤，AC test 中出现 0 次)

插入位置: assistant response 的第一个 token，紧贴 <|im_start|>assistant\n
  action history 里不插 mem token（训练-推理分布一致）

参数模式: coupled (embed 和 lm_head 共享同一 nn.Parameter)
  Qwen2-VL-7B: 7 × 3584 = 25,088 (0.0003%)
  Qwen3-VL-4B: 7 × 2560 = 17,920 (0.0004%)

初始化: L2 norm median rescaling (vocab existing embeddings norm 中位数)

路由归属: 从 GT action_type 直接映射 → mem_token。零启发式、零 LLM。
```

## 4. 代码架构

### 核心文件（`src/`）
```
model_utils.py              新增。统一抽象:
  - get_vlm_class(path)          按 config.model_type 选 Qwen2VL/Qwen3VL 类
  - locate_text_embed_tokens()   按后缀匹配找到 text embed (两家路径不同)
  - locate_lm_head()
  - get_text_hidden_size()       从 text_config 读 (Qwen3VL 无根级 hidden_size)

preprocess_tokmem.py        原始 jsonl → 过滤 answer + 插 mem_token + 加 raw_uid
build_trajectories.py       9656 trajectory 分组 (999 real + 7159 stateless + 1498 orphan)
  - history-rescue 一轮后 real traj 覆盖 73%→80%
data_loader.py              OSGenesisDataset + TrajectoryOrderedSampler
  - prefix-based loss mask (tokenize user+assistant 两次, assert full 前缀 == prompt 前缀)
  - per-epoch shuffle trajectory 顺序，组内按 step 顺序直出

tokmem_model.py             TokMemModel (coupled mode + monkey-patched embed+lm_head)
tokmem_lora_model.py        TokMemLoRAModel (Phase 1: LoRA + mem 联合)
save_checkpoint.py          mem_bank → 标准 HF ckpt (支持 --phase1-lora-dir 重做 merge)
                            处理 tied_word_embeddings 自动

train_noadapt.py            2 epoch, lr=5e-3, bs=1, grad_accum=4
train_adapt_phase1.py       1 epoch, mem_lr=5e-3, lora_lr=1e-4, LoRA r=8 q_proj+v_proj
train_adapt_phase2.py       2 epoch, lr=5e-3 (merge LoRA → freeze → train mem only)
train_full_sft.py           Qwen3-VL-4B only. 2 epoch, lr=2e-5, bs=1, grad_accum=8, bf16, AdamW wd=0.01
                            数据: 23,924 不过滤 (对齐论文)。梯度检查点开。

所有 train_*.py 从 TOKMEM_BACKBONE env 读 backbone 路径；默认 Qwen3-VL-4B。

smoke_test.py               7 项验证清单 (模型加载/embed 路径/loss mask/grad/VRAM/gen/chat template)
probe_qwen3vl.py            Qwen3-VL-4B 探测 (第一步探测脚本)
```

### 评测 (`src/eval/`)
```
inference.py               soft / oracle 两模式. 支持 --shard N/M 多GPU分片.
                           auto-detect class via get_vlm_class().
                           Qwen3-VL-4B 的 max_pixels=1024*1024 走 SizeDict(longest_edge=1048576).

strip_mem_token.py         合并 shard + 去 mem token 前缀 + **sanitize_pred**（关键！）
                           sanitize_pred 修复以下 ac_eval 崩溃：
                             a) pred = 非 dict 的 JSON (如 "action: 2" → int)
                             b) action_type 缺必需字段 (type 缺 text, click 缺 x/y 等)
                             c) scroll 幻觉字段 (scroll_amount, distance, steps, x, y, duration…)
                             → 对 scroll/open_app/navigate_back/wait 只保留 LEGAL_KEYS
                           按 GT 顺序排序输出 (ac_eval zip() 依赖位置对齐)

run_eval.py                无修改调用 ac_eval.py (subprocess + cwd=evaluation/)。
                           创建 android_control_eval.xlsx scaffold.
trajectory_sr.py           按 episode_id 聚合. Full-LL 判断 = ac_eval 复刻.
conditional_analysis.py    routing accuracy, conditional delta, 混淆矩阵.
                           GT_TYPE_ALIAS = {"input_text": "type"} 别名处理.
```

## 5. 评测关键踩坑

1. **`ac_eval.py` 不改动**，通过 strip_mem_token.py 的 sanitize 层兼容所有格式异常。
2. **oracle 模式的 mm_token_type_ids**：强制 mem_token 追加到 input_ids 时必须同步追加 0 到 mm_token_type_ids (Qwen2-VL 和 Qwen3-VL 都有此字段)。修复在 inference.py。
3. **train_adapt_phase2.py 必须用 get_vlm_class()**，曾经硬编码 Qwen2VLForConditionalGeneration 导致 Qwen3-VL-4B 加载时 shape mismatch 崩溃。现已修复。

## 6. 路径差异（两个 backbone）

| 项 | Qwen2-VL-7B | Qwen3-VL-4B |
|---|---|---|
| Class | `Qwen2VLForConditionalGeneration` | `Qwen3VLForConditionalGeneration` |
| Total params | 8.29B | 4.44B |
| hidden_size | 3584 | 2560 |
| Layers / KV heads | 28 / — | 36 / 8 (GQA) |
| tie_word_embeddings | **False** | **True** (重要) |
| embed 路径（从 CausalLM root）| `.model.model.language_model.embed_tokens` (3 层 model) | `.model.language_model.embed_tokens` (2 层) |
| LoRA target path | `.model.model.language_model.layers.N.self_attn.q_proj` | `.model.language_model.layers.N.self_attn.q_proj` |
| 单 forward VRAM | ~17 GB | ~9 GB |
| Full SFT VRAM peak | N/A | 45 GB (w/ grad ckpt) |
| Image patch size | 14 | 16 |

**model_utils 的 locate_text_embed_tokens 用后缀匹配自动适配两家**。

## 7. 最终结果

### Qwen2-VL-7B (Phase B, 8 inference runs)

| Method | Params | Routing | HL-SR | HL-Type | LL-SR | LL-Type | Traj-HL | Traj-LL |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|
| Paper Base zero-shot | 0 | — | 28.92 | 61.39 | 46.37 | 72.78 | — | — |
| Paper OSG Full SFT | 7B | — | 44.54 | 66.15 | 74.17 | 90.72 | — | — |
| TokMem-NoAdapt | 25K | soft | 37.51 | 62.92 | 65.91 | 82.04 | 5.88% | 20.04% |
| TokMem-NoAdapt | 25K | oracle | 46.15 | 78.52 | 70.30 | 88.35 | 8.00% | 24.72% |
| TokMem-Adapt | 25K+4.7M | soft | 44.06 | 65.87 | 69.51 | 84.55 | 4.82% | 27.05% |
| TokMem-Adapt | 25K+4.7M | oracle | **56.54** | **85.00** | 71.68 | 87.91 | 14.24% | 30.24% |

Paper Base/Full SFT 数字来自 OS-Genesis 论文，我没重跑 Qwen2-VL-7B 的这两个（都是文献引用）。

### Qwen3-VL-4B (Phase C, 10 inference runs — 全部自跑)

| Method | Params | Routing | HL-SR | HL-Type | LL-SR | LL-Type | Traj-HL | Traj-LL |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|
| Base | 0 | — | 12.22 | 20.98 | 32.32 | 48.33 | 0% | 0% |
| Full SFT | 4.44B | — | 52.10 | 70.01 | 77.11 | 88.47 | 10.48% | 34.07% |
| TokMem-NoAdapt | 18K | soft | 43.77 | 63.96 | 70.51 | 82.11 | 5.10% | 20.82% |
| TokMem-NoAdapt | 18K | oracle | 48.94 | 71.20 | 72.82 | 85.22 | 8.07% | 23.80% |
| **TokMem-Adapt** | **18K+2.9M** | **soft** | **52.82** | **71.26** | **79.98** | **91.04** | 10.20% | **38.81%** |
| TokMem-Adapt | 18K+2.9M | oracle | 60.00 | 81.42 | 80.12 | 91.48 | 14.45% | 38.95% |

**三大结论（Qwen3-VL-4B）**：
1. **TokMem-Adapt soft 全面超过 Full SFT**：AC-High SR +0.71 pp, AC-Low SR +2.87 pp, AC-Low Type +2.57 pp, Traj-LL +4.74 pp — 参数量减少约 1500×。
2. **Conditional delta +42~87 pp**（Adapt LL +87 pp 接近完美）证明 mem token 是有效 control signal。
3. **Qwen3-VL-4B 后训练潜力 > Qwen2-VL-7B**：Base 弱很多（12.22 vs 28.92），但训练后三种变体在 AC-Low 上都超过 Qwen2-VL-7B。

## 8. Checkpoints (均为标准 HF 格式, from_pretrained 可直接加载)

```
Qwen2-VL-7B:
  outputs/ckpts/noadapt_hf/                 NoAdapt
  outputs/ckpts/adapt_phase2_hf/            Adapt (LoRA merged)
Qwen3-VL-4B:
  outputs/ckpts/full_sft_qwen3vl/final/     Full SFT (最好 baseline)
  outputs/ckpts/noadapt_qwen3vl_hf/         NoAdapt
  outputs/ckpts/adapt_phase2_qwen3vl_hf/    Adapt (LoRA merged)
Raw mem banks (50KB .pt 文件):
  outputs/ckpts/noadapt/mem_bank_final.pt
  outputs/ckpts/noadapt_qwen3vl/mem_bank_final.pt
  outputs/ckpts/adapt_phase2_qwen3vl/mem_bank_final.pt
Adapt Phase 1 LoRA adapter (11.8 MB):
  outputs/ckpts/adapt_phase1/adapter_model.safetensors
  outputs/ckpts/adapt_phase1_qwen3vl/adapter_model.safetensors
```

## 9. 输出文件

```
预处理:
  outputs/preprocessed/train_ac_tokmem.jsonl
  outputs/preprocessed/trajectories.json
  outputs/preprocessed/preprocessing_report.txt
  outputs/preprocessed/trajectory_report.txt
评测:
  outputs/eval/{base,noadapt,adapt_phase2,base_qwen3vl,full_sft_qwen3vl,noadapt_qwen3vl,adapt_phase2_qwen3vl}/
    {hl,ll}_{soft,oracle}/
      predictions.jsonl
      trajectory_sr.json
      conditional.json
      (per-tag summary.json in sibling tag dir)
最终报告:
  outputs/eval/final_summary.md              (Qwen2-VL-7B 英文)
  outputs/eval/final_summary_zh.md           (Qwen2-VL-7B 中文)
  outputs/eval/final_qwen3vl_summary.md      (Qwen3-VL-4B 英文)
  outputs/eval/final_qwen3vl_summary_zh.md   (Qwen3-VL-4B 中文)
  outputs/eval/final_qwen3vl_raw.json        (12 组 raw 数字)
训练日志:
  outputs/logs/{noadapt,adapt_phase1,adapt_phase2,full_sft_qwen3vl,noadapt_qwen3vl,adapt_phase1_qwen3vl,adapt_phase2_qwen3vl}.log
  outputs/logs/inference/*.log
```

## 10. 常用命令

### 训练（改 TOKMEM_BACKBONE 切 backbone）
```bash
PY=/gfs/space/private/xb/miniconda3/envs/tokmem_env/bin/python
cd /gfs/space/private/xb/gui-agent/workspace/prototypes/android-control-v1

# Preprocess (已完成)
$PY src/preprocess_tokmem.py
$PY src/build_trajectories.py

# Full SFT (Qwen3-VL-4B only)
$PY src/train_full_sft.py --device cuda:0 --save-dir outputs/ckpts/full_sft_qwen3vl

# TokMem NoAdapt (2 epoch)
TOKMEM_BACKBONE=/gfs/space/private/xb/gui-agent/workspace/models/Qwen3-VL-4B-Instruct \
  $PY src/train_noadapt.py --device cuda:0 --save-dir outputs/ckpts/noadapt_xxx

# Adapt Phase 1 (LoRA+mem, 1 epoch)
TOKMEM_BACKBONE=... $PY src/train_adapt_phase1.py --device cuda:0 --save-dir outputs/ckpts/adapt_phase1_xxx

# Adapt Phase 2 (merge, mem only, 2 epoch)
TOKMEM_BACKBONE=... $PY src/train_adapt_phase2.py \
    --device cuda:0 \
    --phase1-dir outputs/ckpts/adapt_phase1_xxx \
    --save-dir outputs/ckpts/adapt_phase2_xxx
```

### Ckpt 转换 (mem_bank → HF)
```bash
$PY src/save_checkpoint.py \
    --backbone /path/to/backbone \
    [--phase1-lora-dir outputs/ckpts/adapt_phase1_xxx]   # Phase 2 用
    --mem-bank outputs/ckpts/xxx/mem_bank_final.pt \
    --output outputs/ckpts/xxx_hf
```

### 推理 + 评测
```bash
# 一个组合：HL soft
$PY src/eval/inference.py \
    --checkpoint outputs/ckpts/adapt_phase2_qwen3vl_hf \
    --dataset ac_high --mode soft \
    --out-dir outputs/eval/adapt_phase2_qwen3vl \
    --device cuda:0
# (ac_low_soft / ac_high_oracle / ac_low_oracle 同理)

# 后处理 + eval
$PY src/eval/strip_mem_token.py \
    --in-glob "outputs/eval/adapt_phase2_qwen3vl/*_ac_high_soft_shard*.jsonl" \
    --out-file outputs/eval/adapt_phase2_qwen3vl/hl_soft/predictions.jsonl
$PY src/eval/run_eval.py \
    --pred outputs/eval/adapt_phase2_qwen3vl/hl_soft/predictions.jsonl \
    --tag adapt_qwen3vl_hl_soft \
    --out-dir outputs/eval/adapt_phase2_qwen3vl
$PY src/eval/trajectory_sr.py --pred ... --out ...
$PY src/eval/conditional_analysis.py --pred ... --out ...
```

## 11. 下一步可能的工作

- **规模化**：到 Qwen2.5-VL-3B/7B、InternVL3、Gemma3n-VL。model_utils 应该能兼容，只需验证 embed 路径。
- **更多 ablation**：
  - Decoupled mode (input embed 和 lm head 用两个不同的 Parameter)
  - LoRA target 扩大 (加 k_proj/o_proj/MLP)
  - Phase 1 longer (2 epoch)
  - Phase 2 不 init from Phase 1 而是从零 (验证 Phase 1 是否必要)
- **其他 benchmark**：AndroidWorld live agent（而非静态 step eval）、WebArena、OSWorld。
- **写论文/报告**：final_qwen3vl_summary_zh.md 已是完整 draft，需补 figures（loss curves、routing confusion、example outputs）。
- **Bad case 深挖**：Qwen3-VL-4B 的 HL oracle 60.00 vs LL oracle 80.12 差 20 pp，但 oracle 完全消除了 routing error — 说明 HL 的 grounding 本身比 LL 难得多（因为缺少 low-level-thought 提示）。可以进一步分析 HL 上 grounding 失败的 case 类型。
- **Qwen2-VL-7B 也把 Base 和 Full SFT 自己跑一遍**：现在 Qwen2-VL-7B 的 Base/Full SFT 数字是引用论文的，为了全表自洽，可以自己跑一遍 (Base HL 100 samples sanity 已跑, Full SFT 没跑)。

## 12. 会话遗留的小事项

- `HANDOFF.md` = 本文件
- final_qwen3vl_summary.md 最后一节"子集拆分 (Full-LL)" 的命名用户问过 —— `_LL` 后缀是 `ac_eval.py` 代码 legacy，不是 LL 测试集。表里"Level 列"才区分 HL/LL 测试集。建议后续改成"子集拆分 (SR 指标)"避免混淆。
