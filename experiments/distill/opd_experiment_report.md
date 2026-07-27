# OPD（Online Policy Distillation）实验汇报

## 1. 实验目标

本实验实现并评测 OPD（Online Policy Distillation）训练方案：使用已经训练好的 TokMem 模型作为 teacher，将其行为蒸馏到不依赖 mem token 的 student 模型中。

实验目标如下：

- Teacher 使用已训练的 TokMem checkpoint。
- Student 使用同一个 Qwen3-VL-4B-Instruct backbone。
- Teacher 推理时插入 gold mem token。
- Student 输入不包含 mem token。
- 训练目标是在 assistant response 的 thought + action token 位置上对齐 teacher/student logits。
- Student 推理阶段不需要 mem token，直接输出 action。


## 3. 实验模型设置

本次共训练 4 组 OPD student：

| 实验名 | Teacher | Student 训练方式 | 输出目录 |
|---|---|---|---|
| `distill-lora(7tok)` | 7-token TokMem | LoRA | `experiments/distill/lora_7token/` |
| `distill-lora(bank)` | bank-12 TokMem | LoRA | `experiments/distill/lora_bank12/` |
| `distill-full(7tok)` | 7-token TokMem | full fine-tuning | `experiments/distill/full_7token/` |
| `distill-full(bank)` | bank-12 TokMem | full fine-tuning | `experiments/distill/full_bank12/` |

## 4. 数据处理细节

训练数据使用原始 AC training data：

```text
OS-Genesis-mobile-data/os_genesis_ac_training_data.jsonl
```

该数据是不包含 mem token 的原始版本。训练时对同一条样本构造两份输入：

### Teacher 输入

Teacher 输入在 assistant turn 开头插入 gold mem token。

7-token teacher 使用单 token 前缀：

```text
<MEM_click>
<MEM_type>
<MEM_scroll>
<MEM_open_app>
<MEM_navigate_back>
<MEM_long_press>
<MEM_wait>
```

bank-12 teacher 使用 ACT + ROLE 两级 token：

```text
<ACT_click><ROLE_select>
<ACT_click><ROLE_confirm>
<ACT_click><ROLE_navigate>
<ACT_click><ROLE_enter>
<ACT_type><ROLE_search>
<ACT_type><ROLE_enter>
<ACT_scroll><ROLE_explore>
<ACT_scroll><ROLE_navigate>
...
```

非 click/type/scroll 动作仅使用 ACT token。

### Student 输入

Student 输入保持原始格式，不插入任何 mem token。Student 直接从 user prompt + screenshot 生成 thought + action。

### Loss mask

KL 和 CE 都只在 response token 位置计算：

- 不计算 user prompt loss。
- 不计算 teacher mem token prefix loss。
- 计算范围为原始 assistant response，即 thought + action。

## 5. 蒸馏训练目标

训练 loss 由 KL loss 和 CE loss 组成：

```text
loss = alpha * KL(student_logits, teacher_logits) + (1 - alpha) * CE(student_logits, gold_labels)
```

本次设置：

| 参数 | 值 |
|---|---:|
| KL temperature | 2.0 |
| alpha | 0.5 |
| KL 位置 | response token |
| CE 位置 | response token |
| Teacher | frozen / no_grad |
| Student | LoRA 或 full fine-tuning |

## 6. 训练配置

### distill-lora

| 配置项 | 值 |
|---|---:|
| LoRA rank | 8 |
| LoRA alpha | 16 |
| target modules | `q_proj`, `v_proj` |
| trainable params | 2,949,120 |
| epochs | 3 |
| lr | 2e-4 |
| precision | bf16 |
| gradient checkpointing | enabled |
| batch size | 2 |
| grad accumulation | 4 |

### distill-full

| 配置项 | 值 |
|---|---:|
| trainable params | 4,437,815,808 |
| epochs | 2 |
| lr | 2e-5 |
| precision | bf16 |
| gradient checkpointing | enabled |
| batch size | 2 |
| grad accumulation | 4 |

## 7. 训练完成情况

| 模型 | epoch | global step | train loss | train KL | train CE | dev loss | dev KL | dev CE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| distill-lora(7tok) | 3 | 8715 | 0.1153 | 0.1017 | 0.1289 | 0.1221 | 0.1054 | 0.1388 |
| distill-lora(bank) | 3 | 8715 | 0.1424 | 0.1578 | 0.1269 | 0.1464 | 0.1576 | 0.1351 |
| distill-full(7tok) | 2 | 5810 | 0.1052 | 0.0936 | 0.1168 | 0.1122 | 0.0941 | 0.1304 |
| distill-full(bank) | 2 | 5810 | 0.1284 | 0.1407 | 0.1162 | 0.1339 | 0.1372 | 0.1307 |

## 8. 评测设置

本次评测包含三部分：

1. AC 标准单步评测
2. AC SOP 评测
3. GUI-Odyssey 200 episode 离线评测

### AC 标准单步评测

评测 split：

```text
ac_high
ac_low
```


评分使用 `scripts/eval.py --skip_official` 生成 extra metrics：

- Step-SR
- Type-SR
- parse_valid_rate
- trajectory success rate
- per-action metrics

### AC SOP 评测


评测指标：

- SOP-Progress
- SOP-SR
- sequential step SR
- parse valid rate

### GUI-Odyssey 评测


使用固定 200 episodes：

```text
experiments/distill/odyssey_task_200_episodes.txt
```

评测指标：

- AMS
- episode SR
- action type accuracy
- parse valid rate
- text accuracy

## 9. 总结果表

| 模式 | 参数量 | AC-HL SR | AC-LL SR | SOP-Prog | Odyssey AMS | 需要 mem token |
|---|---:|---:|---:|---:|---:|---|
| base | 0 | 12.60 | 32.85 | 0.00 | 39.94 | 否 |
| 7-token | 17.9K | 43.98 | 71.43 | 14.91 | 39.94 | 是 |
| bank-12 | 33.3K | 48.08 | 74.03 | 18.59 | 35.76 | 是 |
| lora | 2.9M | 56.97 | 78.20 | 25.02 | 11.20 | 否 |
| distill-lora(7tok) | 2.9M | 12.47 | 33.03 | 0.00 | 17.14 | 否 |
| distill-lora(bank) | 2.9M | 12.79 | 32.99 | 0.00 | 17.17 | 否 |
| distill-full(7tok) | 4.4B | 51.04 | 77.15 | 20.73 | 14.91 | 否 |
| distill-full(bank) | 4.4B | 51.58 | 76.73 | 14.11 | 15.38 | 否 |

## 10. AC 标准评测详细结果

| 模型 | AC-HL Step-SR | AC-HL Type-SR | AC-HL Parse | AC-HL Traj-SR | AC-LL Step-SR | AC-LL Type-SR | AC-LL Parse | AC-LL Traj-SR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| distill-lora(7tok) | 12.47 | 26.83 | 32.97 | 0.00 | 33.03 | 64.21 | 75.23 | 0.00 |
| distill-lora(bank) | 12.79 | 27.39 | 33.38 | 0.00 | 32.99 | 64.21 | 75.21 | 0.00 |
| distill-full(7tok) | 51.04 | 73.56 | 99.91 | 9.77 | 77.15 | 88.97 | 100.00 | 33.99 |
| distill-full(bank) | 51.58 | 70.80 | 99.97 | 5.24 | 76.73 | 88.70 | 100.00 | 33.36 |

## 11. AC SOP 详细结果

| 模型 | SOP-Progress | SOP-SR | Sequential Step-SR | Parse Valid Rate |
|---|---:|---:|---:|---:|
| distill-lora(7tok) | 0.00 | 0.00 | 0.00 | 0.00 |
| distill-lora(bank) | 0.00 | 0.00 | 0.00 | 0.00 |
| distill-full(7tok) | 20.73 | 9.99 | 45.29 | 99.65 |
| distill-full(bank) | 14.11 | 5.88 | 44.41 | 100.00 |

## 12. GUI-Odyssey 详细结果

| 模型 | AMS | Episode SR | Action Type Acc | Parse Valid Rate | Text Acc | Steps |
|---|---:|---:|---:|---:|---:|---:|
| distill-lora(7tok) | 17.14 | 0.00 | 69.93 | 99.86 | 60.19 | 3635 |
| distill-lora(bank) | 17.17 | 0.00 | 69.90 | 99.86 | 60.19 | 3635 |
| distill-full(7tok) | 14.91 | 0.00 | 60.88 | 100.00 | 58.80 | 3635 |
| distill-full(bank) | 15.38 | 0.00 | 60.11 | 100.00 | 57.64 | 3635 |


