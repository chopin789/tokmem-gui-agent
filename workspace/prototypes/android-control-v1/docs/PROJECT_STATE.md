最后更新：2026-04-28

# PROJECT_STATE

## 项目目标
把 TokMem (one-token procedural memory, Wu et al. ICLR 2026) 迁移到多步 GUI Agent 场景，在 AndroidControl benchmark 上量化 mem token 相对 LoRA / Full SFT 的真实贡献并定位机制。

## 模型 / 数据 / 评测
- Backbone：`Qwen3-VL-4B-Instruct`（`/gfs/space/private/xb/gui-agent/workspace/models/Qwen3-VL-4B-Instruct`）。36 layers / hidden 2560 / GQA 8 KV / `tie_word_embeddings=True`。
- 训练数据：OS-Genesis 合成 AndroidWorld 23,924 行；预处理后 23,714 行（`outputs/preprocessed/train_ac_tokmem.jsonl`）。
- 评测数据：AndroidControl `ac_high_processing.jsonl` / `ac_low_processing.jsonl`，各 7,708 step、1,412 episodes，subsplits `{IDD: 721, app_unseen: 631, task_unseen: 803, category_unseen: 700}`。
- 评测脚本：`OS-Genesis-main/evaluation/android_control/ac_eval.py`（upstream 不改）。指标 `Full-LL`（step SR）/ `Type-LL`（type-only）；trajectory SR 由 `src/eval/trajectory_sr.py` 复刻 ac_eval 的判定。
- 推理：`src/eval/inference.py`，soft / oracle 两模式；coupled mem bank 经 `save_checkpoint.py` 转 HF ckpt。

## 完整结果表（v1 layout, soft routing, Qwen3-VL-4B）
数字精确取自 `outputs/eval/<run>/<level>_<mode>/summary.json` 与 `trajectory_sr.json`；`Full SFT` HL/LL 来自 `outputs/eval/full_sft_qwen3vl/full_sft_qwen3vl_{hl,ll}_soft/summary.json`。

| Method | Trainable Params | HL-SR | HL-Type | LL-SR | LL-Type | Traj-HL | Traj-LL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base (zero-shot) | 0 | 12.22 | 20.98 | 32.32 | 48.33 | 0.00 | 0.00 |
| TokMem-NoAdapt (mem only) | 17,920 (7 × 2560) | 43.77 | 63.96 | 70.51 | 82.11 | 5.10 | 20.82 |
| TokMem-Adapt (LoRA→merge→mem) | 17,920 + 2.9M | 52.82 | 71.26 | 79.98 | 91.04 | 10.20 | 38.81 |
| LoRA-only (no mem) | 2.9M | 54.85 | 71.81 | 78.19 | 89.06 | 10.13 | 34.77 |
| Full SFT | 4.44B | 52.10 | 70.01 | 77.11 | 88.47 | 10.48 | 34.07 |

参数量备注：
- mem token：coupled mode，`7 × hidden_size = 17,920`。
- LoRA：`r=8, alpha=16, target=q_proj+v_proj, all 36 layers`，约 2.9M（vision tower / merger / lm_head 全冻）。
- TokMem-Adapt = Phase 1 (LoRA + mem 联合) → merge LoRA → Phase 2 (冻结 backbone, 只训 mem)；推理时只剩 17,920 个 mem 参数 + 已合入的 backbone。

Oracle 数据（NoAdapt / Adapt，仅 step 指标）：
- NoAdapt：HL-SR 48.94 / HL-Type 71.20 / LL-SR 72.82 / LL-Type 85.22
- Adapt：HL-SR 60.00 / HL-Type 81.42 / LL-SR 80.12 / LL-Type 91.48

## 已确认的机制结论

### 1. 失败模式分桶：86% parse / 45% coord
证据：`src/eval/failure_mode_analysis.py` 输出（`Base / NoAdapt / LoRA-only × HL/LL × 7708 step`，与 `ac_eval.py` 解析逻辑一致；coord 容差 = 14% × √(1080²+2400²) = 368.45 px）。
- **Base→NoAdapt 提升的来源**（HL）：rescue-to-correct 共 2,550 例，其中 **2,193 例 (86.0%)** 来自 `parse_fail` → `correct`，仅 281 例来自 `coord_*`。LL 同方向，2,036 / 3,109 = 65.5% 来自 parse_fail。结论：mem token 的提升 ≈ JSON 格式 / routing 修复，几乎不动 spatial。
- **NoAdapt→LoRA 提升的来源**（HL）：parseable-but-wrong → correct 共 910 例，其中 **411 例 (45.2%)** 来自 `coord_imprecise + coord_far` → `correct`。LL 同方向，275 / 592 = 46.5%。
- **coord 错误率随 LoRA 下降**：HL `coord_*` rate 16.55% (NoAdapt) → 12.17% (LoRA)；LL 9.87% → 7.89%。
- 全部 6 项预期断言在 `failure_mode_analysis.py` 中 PASS。

### 2. coord 改善是 spatial readout，不是 visual grounding
证据：`src/train_lora_only.py:58-65` `LoRAConfig(target_modules=["q_proj","v_proj"], task_type="CAUSAL_LM")`，PEFT `get_peft_model` 默认只注入 `task_type` 对应模块，匹配命中 LLM 36 层 self-attn 的 q_proj/v_proj，**vision tower（ViT）/ patch merger / lm_head / MLP 全冻**。
- 视觉编码 0 改动，但 NoAdapt→LoRA 的 coord 错误率仍降 4–5 pp（条目 1）。
- 含义：LoRA 修复的不是图像理解，而是 LLM 端把已有视觉特征**读出为 (x, y) 数字**的 spatial readout 通路。术语修正见 `DECISIONS.md`。

### 3. mem token = additive 干预；LoRA = multiplicative 干预 → 解释 coord 修复力差距
- mem token：在 assistant 位置 0 注入一个新 token embedding；该 embedding 只能 **加一个固定向量** 进入 KV cache 与 attention 输入，但 attention `Q/K/V` 的投影矩阵不变，路由权重 `softmax(QKᵀ)` 的几何不动。属于 additive bias。
- LoRA on q_proj/v_proj：`W ← W + α·BA`，**改写 Q 与 V 的投影矩阵本身**，等价于 multiplicative perturbation 到 attention routing 与 value lookup（即视觉特征读出通路）。
- 后果：coord readout 是 attention-driven 的 multi-token 检索过程，必须改投影矩阵；mem token 即使 conditioning 整段 body，无法重写读出几何 → coord 修复主要来自 LoRA。
- 量化证据：表格中 NoAdapt HL-SR 43.77 → LoRA-only 54.85（+11.08），其中 ≈45% 来自 coord 桶（条目 1）。Adapt 在 HL 上 52.82 vs LoRA-only 54.85 = −2.03，说明 mem 在 LoRA 之上对 coord 任务无净增益。

### 4. soft routing 机制与 accuracy
mem token 由 backbone 自由 emit，没有外部分类器。Routing accuracy 定义：emitted mem 对应的 action_type 与 GT action_type 一致的 step 比例（`src/eval/conditional_analysis.py`）。
- v1 NoAdapt：HL routing 68.41% / LL 87.90%；conditional delta（routing 正确 vs 错误时的 step SR 差）HL +42.34 pp / LL +66.69 pp。
- v1 Adapt：HL routing 72.69% / LL 91.70%；conditional delta HL +59.06 / LL +87.05。
- soft vs oracle gap（NoAdapt）：HL 43.77 → 48.94（+5.17）；LL 70.51 → 72.82（+2.31）。soft 距 oracle 上限的 gap 与 routing accuracy 一致，HL gap 大几乎完全由 routing error 解释。
- LL routing 87–92% 远高于 HL 68–73%，因为 LL 任务 user prompt 已含 low-level thought，emit 哪个 mem 信息更明确。

## 待完成实验

### A. Single Generic mem token
- 设计：把 7 个 type-specific `<MEM_X>` 替换成 1 个 `<MEM>`，所有 step 一律插同一个。其余训练 / 推理 pipeline 不变；coupled mode `1 × 2560 = 2,560` params。
- 训练：`train_noadapt.py` 改 mem_bank 大小为 1，重做预处理（所有样本插 `<MEM>`），2 epoch lr=5e-3。
- 评测：HL/LL × soft/oracle 四档；新加一个对照 `oracle_generic`（只能选这唯一 token，等同 soft）。
- 预期：若 mem token 主要起 "format scaffold / routing prior" 作用 → step SR 接近 NoAdapt。若 type-specific 信息 critical → 大幅退化到 Base 附近。

### B. Prefix Tuning
- 设计：去掉 mem token，改用 prefix tuning（PEFT `PrefixTuningConfig`，`num_virtual_tokens=7`，`token_dim=hidden_size`）。prefix 注入到每一层 KV cache 头部，不通过 lm_head；assistant 起始位置无 special token。
- 训练：lr=5e-3, 2 epoch；冻结 backbone；可训参数量 ≈ `7 × 36 × 2 × hidden = 1.3M` 量级（视实现）。
- 评测：HL/LL soft；无 oracle 概念。
- 预期：与 NoAdapt 在同一量级（mem token 的主要作用是格式 / routing scaffold，prefix 注入 KV 也能给 backbone 类似的 conditioning 通路）；如果显著优于 NoAdapt 则说明 mem token 受 lm_head 端口约束限制了表达力。

## Open questions

1. **LL Traj-SR Adapt 比 LoRA-only 高 +4.04（38.81 vs 34.77）来源未知**：step SR LL 仅 +1.79（79.98 vs 78.19），而 trajectory SR 差距明显放大；但 step 指标已经包含同样的样本。可能是误差在 episode 级别非线性放大（一个 episode 5+ steps，所有都正确才算 success），需要按 episode 长度分层看 mem token 对哪个长度段贡献最大。
2. **Prefix Tuning 是否打平 NoAdapt 未验证**：若打平，则 mem token 的 lm_head coupling 在 AC 上无价值；若不及 NoAdapt，说明 LM head 端口（emit 时的 routing 学习）确实在传梯度。
3. **Full SFT < LoRA-only 未解释**：Full SFT (4.44B params, lr=2e-5, 2 epoch) HL 52.10 / LL 77.11；LoRA-only (2.9M params, lr=1e-4, 1 epoch) HL 54.85 / LL 78.19。可能假设：(a) Full SFT 训练数据规模 / 学习率 / epoch 不匹配（OS-Genesis 论文用 lr=1e-5, 3 epoch）；(b) Full SFT 破坏了 vision tower 的 pretrained 表征（LoRA 默认不动 ViT）；(c) Full SFT 在 OOD AC test 上 catastrophic forgetting。当前数据无法分辨。
