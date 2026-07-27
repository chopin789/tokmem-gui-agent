# REPORT_TABLES

Backbone：Qwen3-VL-4B-Instruct｜评测：AndroidControl 7,708 steps / 1,412 episodes｜数字单位：百分比 (%)，参数量为可训参数。

## Table 1. 完整结果表

来源：`outputs/eval/<run>/<level>_<mode>/summary.json` + `trajectory_sr.json`。

| Method | Trainable Params | HL-SR | HL-Type | LL-SR | LL-Type | Traj-HL | Traj-LL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base (zero-shot) | 0 | 12.22 | 20.98 | 32.32 | 48.33 | 0.00 | 0.00 |
| TokMem-NoAdapt (soft) | 17,920 | 43.77 | 63.96 | 70.51 | 82.11 | 5.10 | 20.82 |
| TokMem-NoAdapt (oracle) | 17,920 | 48.94 | 71.20 | 72.82 | 85.22 | 8.07 | 23.80 |
| TokMem-Adapt (soft) | 17,920 + 2.9 M | 52.82 | 71.26 | 79.98 | 91.04 | 10.20 | 38.81 |
| LoRA-only | 2.9 M | 54.85 | 71.81 | 78.19 | 89.06 | 10.13 | 34.77 |
| Full SFT | 4.44 B | 52.10 | 70.01 | 77.11 | 88.47 | 10.48 | 34.07 |

参数量备注：
- mem token：coupled mode，`7 × 2560 = 17,920`。
- LoRA：`r=8, alpha=16, target=q_proj+v_proj, all 36 layers`。

## Table 2. 失败模式分桶 + 转移解决率

来源：`src/eval/failure_mode_analysis.py` 输出，soft mode；coord 容差 = 14% × √(1080²+2400²) ≈ 368.45 px。`stay` 为留在同桶的样本数；`→correct` 为该桶在下阶段变正确的样本数；`resolved` 为离开本桶（任意去向）的样本数。

### 2a. 桶分布（每桶 / 7708 step）

| Bucket | Base HL | NoAdapt HL | LoRA HL | Base LL | NoAdapt LL | LoRA LL |
|---|---:|---:|---:|---:|---:|---:|
| correct | 980 (12.71%) | 3372 (43.75%) | 4227 (54.84%) | 2491 (32.32%) | 5435 (70.51%) | 6027 (78.19%) |
| parse_fail | 5650 (73.30%) | 1290 (16.74%) | 106 (1.38%) | 3237 (42.00%) | 338 (4.39%) | 49 (0.64%) |
| action_type_wrong | 404 (5.24%) | 1592 (20.65%) | 2120 (27.50%) | 746 (9.68%) | 1041 (13.51%) | 794 (10.30%) |
| coord_imprecise | 232 (3.01%) | 521 (6.76%) | 407 (5.28%) | 411 (5.33%) | 354 (4.59%) | 304 (3.94%) |
| coord_far | 409 (5.31%) | 755 (9.80%) | 531 (6.89%) | 788 (10.22%) | 407 (5.28%) | 304 (3.94%) |
| arg_wrong | 33 (0.43%) | 178 (2.31%) | 317 (4.11%) | 35 (0.45%) | 133 (1.73%) | 230 (2.98%) |

### 2b. Base → NoAdapt 各桶解决率（HL）

| 起始 bucket (Base) | 总数 | →correct | →correct % | resolved | resolved % |
|---|---:|---:|---:|---:|---:|
| parse_fail | 5650 | 2193 | 38.81 | 4448 | 78.73 |
| action_type_wrong | 404 | 71 | 17.57 | 124 | 30.69 |
| coord_imprecise | 232 | 86 | 37.07 | 116 | 50.00 |
| coord_far | 409 | 195 | 47.68 | 250 | 61.12 |
| arg_wrong | 33 | 5 | 15.15 | 7 | 21.21 |

### 2c. NoAdapt → LoRA 各桶解决率（HL）

| 起始 bucket (NoAdapt) | 总数 | →correct | →correct % | resolved | resolved % |
|---|---:|---:|---:|---:|---:|
| parse_fail | 1290 | 583 | 45.19 | 1279 | 99.15 |
| action_type_wrong | 1592 | 461 | 28.96 | 603 | 37.88 |
| coord_imprecise | 521 | 166 | 31.86 | 316 | 60.65 |
| coord_far | 755 | 245 | 32.45 | 460 | 60.93 |
| arg_wrong | 178 | 38 | 21.35 | 49 | 27.53 |

### 2d. Base → NoAdapt 各桶解决率（LL）

| 起始 bucket (Base) | 总数 | →correct | →correct % | resolved | resolved % |
|---|---:|---:|---:|---:|---:|
| parse_fail | 3237 | 2036 | 62.90 | 2923 | 90.30 |
| action_type_wrong | 746 | 220 | 29.49 | 240 | 32.17 |
| coord_imprecise | 411 | 235 | 57.18 | 269 | 65.45 |
| coord_far | 788 | 616 | 78.17 | 659 | 83.63 |
| arg_wrong | 35 | 2 | 5.71 | 4 | 11.43 |

### 2e. NoAdapt → LoRA 各桶解决率（LL）

| 起始 bucket (NoAdapt) | 总数 | →correct | →correct % | resolved | resolved % |
|---|---:|---:|---:|---:|---:|
| parse_fail | 338 | 215 | 63.61 | 334 | 98.82 |
| action_type_wrong | 1041 | 274 | 26.32 | 354 | 34.01 |
| coord_imprecise | 354 | 127 | 35.88 | 164 | 46.33 |
| coord_far | 407 | 148 | 36.36 | 200 | 49.14 |
| arg_wrong | 133 | 43 | 32.33 | 44 | 33.08 |

### 2f. 关键比例汇总

| 指标 | HL | LL |
|---|---:|---:|
| Base→NoAdapt: rescue-to-correct 中来自 parse_fail 的份额 | 86.0% (2193/2550) | 65.5% (2036/3109) |
| NoAdapt→LoRA: parseable-but-wrong → correct 中来自 coord_* 的份额 | 45.2% (411/910) | 46.5% (275/592) |
| coord_* error rate (NoAdapt → LoRA) | 16.55% → 12.17% | 9.87% → 7.89% |

## Table 3. NoAdapt soft vs oracle 对比

来源：`outputs/eval/noadapt_qwen3vl/<level>_<mode>/summary.json` 与 `outputs/eval/noadapt_qwen3vl/<level>_soft/conditional.json`。oracle 模式强制注入 GT action_type 对应的 mem token，等同 routing accuracy = 100%。

| Level | Mode | HL/LL-SR | HL/LL-Type | Traj-SR | Routing Acc | Δ vs soft (SR) |
|---|---|---:|---:|---:|---:|---:|
| HL | soft | 43.77 | 63.96 | 5.10 | 68.41 | — |
| HL | oracle | 48.94 | 71.20 | 8.07 | 100.00 | +5.17 |
| LL | soft | 70.51 | 82.11 | 20.82 | 87.90 | — |
| LL | oracle | 72.82 | 85.22 | 23.80 | 100.00 | +2.31 |

读图要点：HL soft → oracle SR gap = 5.17 pp（routing gap = 31.59 pp）；LL soft → oracle SR gap = 2.31 pp（routing gap = 12.10 pp）。LL routing 已接近天花板，soft 距 oracle 的剩余空间小；HL routing 是主要瓶颈。
