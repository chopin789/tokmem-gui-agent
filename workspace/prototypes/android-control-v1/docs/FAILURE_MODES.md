# FAILURE_MODES — 失败模式分桶完整数字

数据源：`outputs/eval/failure_mode_analysis.txt`（由 `src/eval/failure_mode_analysis.py` 生成）。
- soft mode；7,708 step；coord 容差 = 14% × √(1080² + 2400²) ≈ 368.45 px。
- 桶定义：`correct` / `parse_fail`（无法解出 dict 或缺必需字段）/ `action_type_wrong`（type 不匹配）/ `coord_imprecise`（TOL < d ≤ 2·TOL）/ `coord_far`（d > 2·TOL）/ `arg_wrong`（type 对但 arg 错）。
- 转移矩阵的 (i, j) 元素 = "阶段 A 处于桶 i 且阶段 B 处于桶 j 的样本数"，源自 `failure_mode_analysis.txt:23-29` (HL Base→NoAdapt)、`33-40` (HL NoAdapt→LoRA)、`60-66` (LL Base→NoAdapt)、`71-77` (LL NoAdapt→LoRA)。

## 1. HL 桶分布（共 7,708 step）

| Bucket | Base 数 | Base % | NoAdapt 数 | NoAdapt % | LoRA-only 数 | LoRA-only % |
|---|---:|---:|---:|---:|---:|---:|
| correct | 980 | 12.71 | 3,372 | 43.75 | 4,227 | 54.84 |
| parse_fail | 5,650 | 73.30 | 1,290 | 16.74 | 106 | 1.38 |
| action_type_wrong | 404 | 5.24 | 1,592 | 20.65 | 2,120 | 27.50 |
| coord_imprecise | 232 | 3.01 | 521 | 6.76 | 407 | 5.28 |
| coord_far | 409 | 5.31 | 755 | 9.80 | 531 | 6.89 |
| coord_wrong (= imprecise + far) | 641 | 8.32 | 1,276 | 16.55 | 938 | 12.17 |
| arg_wrong | 33 | 0.43 | 178 | 2.31 | 317 | 4.11 |
| other | 0 | 0.00 | 0 | 0.00 | 0 | 0.00 |

## 2. LL 桶分布（共 7,708 step）

| Bucket | Base 数 | Base % | NoAdapt 数 | NoAdapt % | LoRA-only 数 | LoRA-only % |
|---|---:|---:|---:|---:|---:|---:|
| correct | 2,491 | 32.32 | 5,435 | 70.51 | 6,027 | 78.19 |
| parse_fail | 3,237 | 42.00 | 338 | 4.39 | 49 | 0.64 |
| action_type_wrong | 746 | 9.68 | 1,041 | 13.51 | 794 | 10.30 |
| coord_imprecise | 411 | 5.33 | 354 | 4.59 | 304 | 3.94 |
| coord_far | 788 | 10.22 | 407 | 5.28 | 304 | 3.94 |
| coord_wrong (= imprecise + far) | 1,199 | 15.55 | 761 | 9.87 | 608 | 7.89 |
| arg_wrong | 35 | 0.45 | 133 | 1.73 | 230 | 2.98 |
| other | 0 | 0.00 | 0 | 0.00 | 0 | 0.00 |

## 3. 净解决比例（cohort-level，公式 (X−Y)/X）

公式：阶段 A 该桶有 X 个，阶段 B 还剩 Y 个 → **净解决比例 = (X − Y) / X**。
正值 = 桶净缩，负值 = 桶净增（被其它桶样本流入污染）。

### 3a. HL — Base → NoAdapt

| Bucket | X (Base) | Y (NoAdapt) | X − Y | (X−Y)/X |
|---|---:|---:|---:|---:|
| parse_fail | 5,650 | 1,290 | +4,360 | **+77.17%** |
| action_type_wrong | 404 | 1,592 | −1,188 | **−294.06%** |
| coord_imprecise | 232 | 521 | −289 | **−124.57%** |
| coord_far | 409 | 755 | −346 | **−84.60%** |
| coord_wrong (合并) | 641 | 1,276 | −635 | **−99.06%** |
| arg_wrong | 33 | 178 | −145 | **−439.39%** |

### 3b. HL — NoAdapt → LoRA

| Bucket | X (NoAdapt) | Y (LoRA) | X − Y | (X−Y)/X |
|---|---:|---:|---:|---:|
| parse_fail | 1,290 | 106 | +1,184 | **+91.78%** |
| action_type_wrong | 1,592 | 2,120 | −528 | **−33.17%** |
| coord_imprecise | 521 | 407 | +114 | **+21.88%** |
| coord_far | 755 | 531 | +224 | **+29.67%** |
| coord_wrong (合并) | 1,276 | 938 | +338 | **+26.49%** |
| arg_wrong | 178 | 317 | −139 | **−78.09%** |

### 3c. LL — Base → NoAdapt

| Bucket | X (Base) | Y (NoAdapt) | X − Y | (X−Y)/X |
|---|---:|---:|---:|---:|
| parse_fail | 3,237 | 338 | +2,899 | **+89.56%** |
| action_type_wrong | 746 | 1,041 | −295 | **−39.54%** |
| coord_imprecise | 411 | 354 | +57 | **+13.87%** |
| coord_far | 788 | 407 | +381 | **+48.35%** |
| coord_wrong (合并) | 1,199 | 761 | +438 | **+36.53%** |
| arg_wrong | 35 | 133 | −98 | **−280.00%** |

### 3d. LL — NoAdapt → LoRA

| Bucket | X (NoAdapt) | Y (LoRA) | X − Y | (X−Y)/X |
|---|---:|---:|---:|---:|
| parse_fail | 338 | 49 | +289 | **+85.50%** |
| action_type_wrong | 1,041 | 794 | +247 | **+23.73%** |
| coord_imprecise | 354 | 304 | +50 | **+14.12%** |
| coord_far | 407 | 304 | +103 | **+25.31%** |
| coord_wrong (合并) | 761 | 608 | +153 | **+20.10%** |
| arg_wrong | 133 | 230 | −97 | **−72.93%** |

## 4. 净公式负值的解读（流入污染）

(X−Y)/X 在 `action_type_wrong` 上给出大负值（HL Base→NoAdapt = −294.06%），但**不代表该方法新增 1,188 个 action_type 错误**。机制：parse_fail 桶被 NoAdapt 解决的样本不全部进 correct，会按转移矩阵分流到其他桶。

HL Base→NoAdapt — Base 的 5,650 个 parse_fail 样本去向：

| Base parse_fail → NoAdapt 桶 | 数 | 占 5,650 |
|---|---:|---:|
| → correct | 2,193 | 38.81% |
| → parse_fail (留存) | 1,202 | 21.27% |
| → action_type_wrong | 1,227 | 21.72% |
| → coord_imprecise | 350 | 6.19% |
| → coord_far | 540 | 9.56% |
| → arg_wrong | 138 | 2.44% |
| 离开 parse_fail 合计 | 4,448 | **78.73%** |

NoAdapt 把 78.73% 的 parse_fail 样本变 parseable，其中 38.81% 直达 correct，39.92% 漂到其它失败桶 → 这是其它桶 cohort 数变大的根源。

## 5. Per-sample 解决比例（不受流入污染）

定义：阶段 A 处于桶 X 的 N 个样本中，阶段 B 仍在桶 X 的算 stay，离开的算 resolved；其中变 correct 的单独统计。

### 5a. HL — Base → NoAdapt

| 起始桶 (Base) | 总数 N | →correct | →correct % | resolved (离开) | resolved % |
|---|---:|---:|---:|---:|---:|
| parse_fail | 5,650 | 2,193 | 38.81 | 4,448 | 78.73 |
| action_type_wrong | 404 | 71 | 17.57 | 124 | 30.69 |
| coord_imprecise | 232 | 86 | 37.07 | 116 | 50.00 |
| coord_far | 409 | 195 | 47.68 | 250 | 61.12 |
| arg_wrong | 33 | 5 | 15.15 | 7 | 21.21 |

### 5b. HL — NoAdapt → LoRA

| 起始桶 (NoAdapt) | 总数 N | →correct | →correct % | resolved | resolved % |
|---|---:|---:|---:|---:|---:|
| parse_fail | 1,290 | 583 | 45.19 | 1,279 | 99.15 |
| action_type_wrong | 1,592 | 461 | 28.96 | 603 | 37.88 |
| coord_imprecise | 521 | 166 | 31.86 | 316 | 60.65 |
| coord_far | 755 | 245 | 32.45 | 460 | 60.93 |
| arg_wrong | 178 | 38 | 21.35 | 49 | 27.53 |

### 5c. LL — Base → NoAdapt

| 起始桶 (Base) | 总数 N | →correct | →correct % | resolved | resolved % |
|---|---:|---:|---:|---:|---:|
| parse_fail | 3,237 | 2,036 | 62.90 | 2,923 | 90.30 |
| action_type_wrong | 746 | 220 | 29.49 | 240 | 32.17 |
| coord_imprecise | 411 | 235 | 57.18 | 269 | 65.45 |
| coord_far | 788 | 616 | 78.17 | 659 | 83.63 |
| arg_wrong | 35 | 2 | 5.71 | 4 | 11.43 |

### 5d. LL — NoAdapt → LoRA

| 起始桶 (NoAdapt) | 总数 N | →correct | →correct % | resolved | resolved % |
|---|---:|---:|---:|---:|---:|
| parse_fail | 338 | 215 | 63.61 | 334 | 98.82 |
| action_type_wrong | 1,041 | 274 | 26.32 | 354 | 34.01 |
| coord_imprecise | 354 | 127 | 35.88 | 164 | 46.33 |
| coord_far | 407 | 148 | 36.36 | 200 | 49.14 |
| arg_wrong | 133 | 43 | 32.33 | 44 | 33.08 |
