# TokMem GUI Agent

`gui-agent` 是一个面向移动端 GUI Agent 的研究代码库，主要围绕 Android
Control 风格的动作预测、Token Memory 路由、离线多步评测，以及从 TokMem
Teacher 到无 mem token Student 的 Online Policy Distillation（OPD）展开。

本仓库用于保存实验脚本、benchmark adapter、轻量报告和结果摘要。大规模数据、
模型权重、checkpoint 和预测输出不会进入 Git 历史。

## 当前支持内容

本代码库当前支持：

- Android Control / OS-Genesis AC 训练、推理和评测。
- 7-token、flat-12、bank-12 三类 TokMem 训练。
- Qwen3-VL LoRA 微调。
- 从 TokMem Teacher 蒸馏到无 mem token Student 的 OPD 训练。
- AC SOP 评测，即把模型上一轮预测作为后续 step 的 action history。
- GUI-Odyssey 固定 200 episode 离线评测。
- MobiBench 离线 agent adapter 和评测工具。
- bad case 分析和 token ablation 分析脚本。

## 仓库结构

```text
.
|-- scripts/
|   |-- data_utils.py                 # AC 数据解析和路径工具
|   |-- model_utils.py                # Qwen3-VL 加载、LoRA、token 工具
|   |-- train.py                      # LoRA / TokMem / flat12 / bank12 训练
|   |-- inference.py                  # Android Control 单步推理
|   |-- eval.py                       # Android Control 指标和诊断
|   |-- sop_eval.py                   # AC 和 GUI-Odyssey SOP 评测
|   |-- odyssey_inference.py          # GUI-Odyssey adapter 和评测
|   |-- mobibench_agent.py            # MobiBench Qwen3-VL agent adapter
|   |-- auto_label.py                 # flat-12 / bank-12 自动打标
|   |-- distill.py                    # OPD 蒸馏训练
|   |-- run_all.sh                    # AC base / LoRA / TokMem 流水线
|   `-- run_distill_eval_suite.sh     # OPD 评测辅助脚本
|-- experiments/
|   |-- analysis/                     # bad case 报告和诊断
|   |-- distill/                      # OPD 摘要和轻量报告
|   |-- labeling/                     # token 打标报告
|   |-- mobibench/                    # MobiBench 结果摘要
|   |-- odyssey/                      # GUI-Odyssey 结果摘要
|   `-- sop/                          # SOP 结果摘要
|-- OS-Genesis/                       # OS-Genesis 上游代码快照
|-- OS-Genesis-mobile-data/           # 本地 AC 训练数据（Git 忽略）
|-- GUI-Odyssey/                      # GUI-Odyssey 上游代码快照
|-- MobiBench/                        # MobiBench 上游代码快照
|-- MobileBench-v2/                   # Mobile-Bench-v2 数据探查工作区
|-- CoAT/                             # 相关 baseline / 参考代码
|-- android_world/                    # Android World 代码快照
|-- WORKSPACE_LAYOUT.md               # 本地研究资产迁移与清理说明
`-- workspace/                        # 模型、旧原型和参考实现
```

## 数据和模型资产

完整复现实验需要以下资产，但它们不随仓库提交：

| 资产 | 用途 |
|---|---|
| `workspace/models/Qwen3-VL-4B-Instruct` | AC、Odyssey、MobiBench 和 OPD 的基础模型 |
| `workspace/models/Qwen2-VL-7B-Instruct` | 早期 Android Control 实验 |
| `workspace/models/qwen2.5-vl-7b` | TokMem、CoMEM 和 recoverability 原型 |
| OS-Genesis AC 训练 JSONL | AC 监督训练和 OPD 训练 |
| OS-Genesis mobile screenshots | AC 训练图片输入 |
| Android Control 评测 JSONL | `ac_high` 和 `ac_low` 评测 prompt |
| Android Control screenshots | AC 评测图片输入 |
| GUI-Odyssey screenshots 和 annotations | GUI-Odyssey 离线评测 |
| MobiBench rawdata | MobiBench FSM 风格离线评测 |

核心脚本会从自身位置推导仓库根目录。默认 backbone 为
`workspace/models/Qwen3-VL-4B-Instruct`，也可以通过环境变量覆盖：

```bash
export TOKMEM_BACKBONE=/path/to/Qwen3-VL-4B-Instruct
```

其中源码和文档可进入 Git，模型、数据、checkpoint、完整输出与本地参考论文仍被
忽略。历史研究原型、参考实现和本地模型的详细位置见
[`WORKSPACE_LAYOUT.md`](WORKSPACE_LAYOUT.md)。

`.gitignore` 默认排除以下大文件或本地产物：

- `*.safetensors`、`*.bin`、`*.pt`、`*.pth`
- checkpoint 目录
- prediction 目录
- JSONL 数据集
- 本地 Python 虚拟环境
- benchmark 数据目录
- 压缩包
- 本地 token 和环境变量文件

## 环境配置

原始实验使用名为 `gui_env` 的本地 Python 虚拟环境。该环境不包含在仓库中。

推荐创建方式：

```bash
python -m venv gui_env
source gui_env/bin/activate
pip install -U pip
```

不同 benchmark 依赖不同，可参考以下文件安装：

```text
GUI-Odyssey/src/requirements.txt
MobiBench/requirements.txt
android_world/requirements.txt
android_world/pyproject.toml
```

核心脚本依赖 PyTorch、Transformers、Pillow、tqdm 和常见科学计算包。Qwen3-VL
需要能够加载 `Qwen3VLForConditionalGeneration` 或
`AutoModelForImageTextToText` 的 Transformers 版本。

## Android Control 实验

### 训练

训练主要 AC 变体：

```bash
python scripts/train.py --mode lora
python scripts/train.py --mode tokmem
python scripts/train.py --mode flat12
python scripts/train.py --mode bank12
```

模式说明：

| 模式 | 说明 |
|---|---|
| `lora` | 标准 AC LoRA 微调 |
| `tokmem` | 7 个 memory special token，仅训练新增 token embedding |
| `flat12` | 扁平化 role-specific memory token 设计 |
| `bank12` | ACT + ROLE bank token 设计 |

### 推理和评测

执行 AC 推理：

```bash
python scripts/inference.py --mode base --eval_split ac_high
python scripts/inference.py --mode lora --eval_split ac_high
python scripts/inference.py --mode tokmem --eval_split ac_high
python scripts/inference.py --mode bank12 --eval_split ac_high
```

执行评测：

```bash
python scripts/eval.py --mode base --eval_split ac_high
python scripts/eval.py --mode lora --eval_split ac_high
```

如果只需要轻量 extra metrics，不调用官方 Excel 写入逻辑：

```bash
python scripts/eval.py --mode lora --eval_split ac_high --skip_official
```

### 端到端流水线

```bash
bash scripts/run_all.sh
```

该脚本会依次执行 sanity check、base 推理、LoRA 训练/评测和 TokMem 训练/评测。

## OPD 蒸馏

OPD 用 TokMem Teacher 蒸馏出一个推理时不需要 mem token 的 Student。

Teacher 输入：

- 与 Student 相同的 user prompt 和 screenshot。
- 在 assistant turn 开头插入 gold mem token prefix。

Student 输入：

- 与 Teacher 相同的 user prompt 和 screenshot。
- 不插入任何 mem token。

训练目标：

```text
loss = alpha * KL(student_logits, teacher_logits) + (1 - alpha) * CE(student_logits, labels)
```

当前默认配置：

| 配置 | 值 |
|---|---:|
| KL temperature | 2.0 |
| alpha | 0.5 |
| KL / CE mask | 仅 assistant response token |
| distill-lora lr | 2e-4 |
| distill-full lr | 2e-5 |
| distill-lora epochs | 3 |
| distill-full epochs | 2 |
| batch size | 2 |
| grad accumulation | 4 |
| precision | bf16 |

运行 OPD 训练：

```bash
python scripts/distill.py --teacher 7token --student lora
python scripts/distill.py --teacher bank12 --student lora
python scripts/distill.py --teacher 7token --student full
python scripts/distill.py --teacher bank12 --student full
```

运行 OPD 评测辅助脚本：

```bash
bash scripts/run_distill_eval_suite.sh lora
bash scripts/run_distill_eval_suite.sh full
```

详细 OPD 汇报：

```text
experiments/distill/opd_experiment_report.md
```

## 离线多步评测

### AC SOP

AC SOP 在同一批 AC episode 上做顺序评测。每一步使用 gold screenshot，但 action
history 来自模型此前 step 的预测。

```bash
python scripts/sop_eval.py --benchmark ac --mode base --gpu 0
python scripts/sop_eval.py --benchmark ac --mode lora --gpu 1
python scripts/sop_eval.py --benchmark ac --mode bank12 --gpu 2
```

### GUI-Odyssey

当前 GUI-Odyssey 实验使用固定 200 episode task split sample。

```bash
python scripts/odyssey_inference.py \
  --mode base \
  --episode_list experiments/distill/odyssey_task_200_episodes.txt \
  --coord_mode fixed
```

TokMem 风格模型可通过以下参数控制 routing：

```bash
--routing oracle
--routing logit
```

### MobiBench

MobiBench adapter 实现在：

```text
scripts/mobibench_agent.py
```

当前结果摘要：

```text
experiments/mobibench/comparison.md
```

## 当前结果

### AC Token 设计 ablation

| 模式 | AC-HL Step-SR | AC-HL Type-SR | AC-LL Step-SR | AC-LL Type-SR | Odyssey AMS | 参数量 |
|---|---:|---:|---:|---:|---:|---:|
| base | 12.60 | 27.27 | 32.85 | 64.17 | 39.94 | 0 |
| 7-token | 43.98 | 69.62 | 71.43 | 84.16 | 39.94 | 17.9K |
| flat-12 | 40.31 | 71.24 | 72.79 | 86.69 | 36.81 | 30.7K |
| bank-12 | 48.08 | 70.64 | 74.03 | 87.55 | 35.76 | 33.3K |
| lora | 56.97 | 75.23 | 78.20 | 89.52 | 11.20 | 2.9M |

### OPD 蒸馏

| 模式 | 参数量 | AC-HL SR | AC-LL SR | SOP-Prog | Odyssey AMS | 是否需要 mem token |
|---|---:|---:|---:|---:|---:|---|
| base | 0 | 12.60 | 32.85 | 0.00 | 39.94 | 否 |
| 7-token | 17.9K | 43.98 | 71.43 | 14.91 | 39.94 | 是 |
| bank-12 | 33.3K | 48.08 | 74.03 | 18.59 | 35.76 | 是 |
| lora | 2.9M | 56.97 | 78.20 | 25.02 | 11.20 | 否 |
| distill-lora(7tok) | 2.9M | 12.47 | 33.03 | 0.00 | 17.14 | 否 |
| distill-lora(bank) | 2.9M | 12.79 | 32.99 | 0.00 | 17.17 | 否 |
| distill-full(7tok) | 4.4B | 51.04 | 77.15 | 20.73 | 14.91 | 否 |
| distill-full(bank) | 4.4B | 51.58 | 76.73 | 14.11 | 15.38 | 否 |

### MobiBench Base Split

| 模型 | 任务数 | 成功数 | Success Rate | Average Steps | State Matching Rate |
|---|---:|---:|---:|---:|---:|
| base | 156 | 0 | 0.00% | 4.80 | 0.90% |
| lora | 156 | 3 | 1.92% | 6.00 | 3.67% |
| tokmem | 156 | 0 | 0.00% | 5.05 | 0.65% |

## 报告文件

仓库中包含以下轻量报告：

```text
experiments/token_ablation_summary.md
experiments/distill/summary.md
experiments/distill/opd_experiment_report.md
experiments/sop/sop_summary.md
experiments/mobibench/comparison.md
experiments/odyssey/token_ablation_odyssey_summary.md
experiments/analysis/bad_case_report.md
```

## 复现说明

- 本仓库是实验工作区，不是封装好的 Python package。
- 多个脚本当前使用实验室目录结构中的路径常量。换环境运行前，请先修改
  `scripts/data_utils.py`。
- checkpoint 和 prediction 默认不进入 Git。需要重新训练，或单独下载对应产物。
- README 中的结果表来自本地实验输出和 `experiments/` 下的轻量摘要文件。

## License

当前仓库尚未声明项目级 license。各上游 benchmark 目录可能有自己的 license，
重新分发前请分别检查对应项目的授权要求。
