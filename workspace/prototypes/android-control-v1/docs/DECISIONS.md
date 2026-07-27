# DECISIONS

每条：决策 / 原因 / 否决的替代方案。

## 1. 训练样本采用 v1 layout（mem token 在 assistant 起始位置）
- **决策**：`<MEM_X>` 插在 `<|im_start|>assistant\n` 之后的第 0 个 token，先于 `Low-level thought:`，与 OS-Genesis 原始 chat template 衔接。
- **原因**：v2 layout（把 mem token 移到 thought 与 `action: ` 之间）在 Qwen3-VL-4B 上全面劣于 v1。
  - v1 NoAdapt HL-SR 43.77 / Adapt HL-SR 52.82；v2 NoAdapt 39.65 / Adapt 51.82（−4.13 / −1.00）。
  - v1 NoAdapt HL routing accuracy 68.41%；v2 暴跌到 46.51%（−21.90 pp）。
  - 机制：v1 的 mem token 在 thought 之前，thought tokens 的预测 hidden state 流经 mem embedding，mem_bank 通过 thought loss 获额外梯度；v2 切断了这条通道，mem token 只承接 action JSON 的 5–10 token loss，训练信号严重稀薄。
  - 全部数据见 `outputs/eval/v1_v2_comparison.md` 与 `outputs/eval/v2_layout_final_summary.md`。v2 ckpts 与 eval 目录（`*_qwen3vl_v2/`）保留作为否决证据，不再使用。
- **否决的替代方案**：v2 layout（mem-before-action / mem-after-thought）。原本期望"先生成 thought 再 emit mem"能避免错的 mem 污染 thought 的 cascading failure，但实验证伪。

## 2. Adapt phase 不适用于 atomic action task
- **决策**：在 AC 这类 atomic action task（每 step 输出单个独立 JSON action，无 procedural skill 抽象）上，**不再把 Adapt phase 当成首选**；LoRA-only 与 Adapt 平级看待。
- **原因**：mem token 相对 LoRA-only 的净贡献在 atomic step 指标上接近 0：
  - HL-SR：Adapt 52.82 vs LoRA-only 54.85，**Δ = −2.03**（mem 反而拖累 HL）。
  - LL-SR：Adapt 79.98 vs LoRA-only 78.19，Δ = +1.79（mem 仅在 prompt 已含 thought 的 LL 上小幅获益）。
  - HL-Type：Adapt 71.26 vs LoRA-only 71.81，Δ = −0.55。
  - 失败模式分析（`failure_mode_analysis.py` 输出）显示，NoAdapt → LoRA 的提升 ≈45% 来自 coord 桶修复，而 mem token 是 additive 干预，无法重写 attention 投影矩阵 → 不能修 coord readout。AC 上 click 占比最高（HL 中 click 失败 ≈68%），mem token 贡献被 coord-bound 任务结构压平。
  - TokMem 原论文设定是有重复 procedural skill 的纯文本任务；AC 单 step 任务里 7 个 action_type 不构成可复用 skill 抽象，mem token 退化成"格式 prefix + 弱 routing prior"。
- **否决的替代方案**：把 Adapt 作为新 backbone 必跑配置。改为：先跑 LoRA-only / Full SFT 拿基线，仅在出现可复用 procedural pattern 的 benchmark 上再做 Adapt。

## 3. 术语修正：spatial readout，不是 visual grounding
- **决策**：描述 LoRA 修复 click coord 错误的能力时，使用 **spatial readout**（LLM 端把视觉特征解码为 (x, y) 数字的通路），不再使用 visual grounding。
- **原因**：`src/train_lora_only.py:58-65` 的 LoRA config `target_modules=["q_proj","v_proj"], task_type="CAUSAL_LM"` 只命中 LLM 的 self-attn q_proj / v_proj（Qwen3-VL-4B 36 层）。**vision tower（ViT）/ patch merger / lm_head / MLP 一律冻结，参数 0 改动**。
  - 视觉编码完全不变，coord 错误率却从 NoAdapt 16.55%（HL）降到 LoRA 12.17%，从 NoAdapt 9.87%（LL）降到 LoRA 7.89%（`failure_mode_analysis.py`）。
  - 含义：被修复的不是图像识别 / 像素到语义的对齐（visual grounding 通常指这个），而是 LLM 在已有视觉特征条件下决定输出哪个数字 token 的内部投影。
  - 命名上也避免与 Kosmos-2 / GroundingDINO 等真正改视觉编码的工作概念冲突。
- **否决的替代方案**：沿用"LoRA 改善 visual grounding"的早期叙事。已确认错误，所有后续报告 / 论文必须用 spatial readout（或 spatial decoding / coordinate readout）。
