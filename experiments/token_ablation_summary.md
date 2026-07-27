# AC token design ablation summary

## Main comparison

| 模式 | AC-HL Step-SR | AC-HL Type-SR | AC-LL Step-SR | AC-LL Type-SR | Odyssey AMS | 参数量 |
|---|---:|---:|---:|---:|---:|---:|
| base | 12.60 | 27.27 | 32.85 | 64.17 | 39.94 | 0 |
| 7-token | 43.98 | 69.62 | 71.43 | 84.16 | 39.94 | 17.9K |
| flat-12 | 40.31 | 71.24 | 72.79 | 86.69 | 36.81 | 30.7K |
| bank-12* | 48.08 | 70.64 | 74.03 | 87.55 | 35.76 | 33.3K |
| lora | 56.97 | 75.23 | 78.20 | 89.52 | 11.20 | 2.9M |

*bank-12 follows the requested role taxonomy; the rules contain 6 distinct ROLE tokens, so the implementation is 7 ACT + 6 ROLE = 13 token rows (33.3K effective embedding parameters).

## Odyssey routing comparison

| 模式 | Routing | AMS | Action Type Acc | Parse Valid | Text Acc |
|---|---|---:|---:|---:|---:|
| flat12 | oracle | 36.81 | 77.77 | 99.92 | 63.19 |
| flat12 | logit | 29.30 | 59.12 | 100.00 | 60.65 |
| bank12 | oracle | 35.76 | 78.68 | 99.89 | 67.59 |
| bank12 | logit | 23.66 | 52.63 | 100.00 | 64.58 |

## AC routing accuracy

| 模式 | Split | Family route | Role route | Pair route | Parse Valid |
|---|---|---:|---:|---:|---:|
| tokmem | HL | 71.12 | NA | NA | 96.77 |
| tokmem | LL | 88.25 | NA | NA | 96.43 |
| flat12 | HL | 71.74 | 47.98 | 47.70 | 95.72 |
| flat12 | LL | 87.87 | 65.74 | 65.59 | 99.46 |
| bank12 | HL | 71.24 | 53.96 | 53.68 | 97.89 |
| bank12 | LL | 88.45 | 71.74 | 71.57 | 99.12 |

## Loss curves

| 模式 | epoch1 train/dev | epoch2 train/dev | epoch3 train/dev |
|---|---:|---:|---:|
| tokmem | 0.2759/0.1967 | 0.1870/0.1845 | 0.1764/0.1749 |
| flat12 | 0.3283/0.2230 | 0.2100/0.1911 | 0.1938/0.1857 |
| bank12 | 0.2814/0.2036 | 0.1914/0.1853 | 0.1786/0.1722 |

## Label distribution

| token | count |
|---|---:|
| `<MEM_click_select>` | 8038 |
| `<MEM_click_navigate>` | 7328 |
| `<MEM_open_app>` | 2060 |
| `<MEM_click_focus_input>` | 1465 |
| `<MEM_scroll_explore>` | 1228 |
| `<MEM_click_confirm>` | 1115 |
| `<MEM_type_form>` | 1008 |
| `<MEM_navigate_back>` | 686 |
| `<MEM_type_search>` | 502 |
| `<MEM_long_press>` | 212 |
| `<MEM_wait>` | 72 |
