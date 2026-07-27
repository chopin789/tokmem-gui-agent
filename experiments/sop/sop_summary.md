# SOP Evaluation Summary

### AC SOP
| 模式 | 标准 Step-SR | SOP-Progress | SOP-SR | SR->SOP 衰减 |
|---|---:|---:|---:|---:|
| base | 12.60 | 0.00 | 0.00 | 12.60 |
| 7-token | 43.98 | 14.91 | 8.36 | 29.07 |
| bank-12 | 48.08 | 18.59 | 9.99 | 29.49 |
| lora | 56.97 | 25.02 | 13.39 | 31.95 |

### ODYSSEY SOP
| 模式 | 标准 Step-SR | SOP-Progress | SOP-SR | SR->SOP 衰减 |
|---|---:|---:|---:|---:|
| base | 42.20 | 7.50 | 0.00 | 34.70 |
| 7-token | 42.23 | 5.09 | 0.00 | 37.14 |
| bank-12 | 23.66 | 4.97 | 0.00 | 18.69 |
| lora | 19.42 | 1.68 | 0.00 | 17.74 |

SR->SOP 衰减 = 标准 Step-SR - SOP-Progress.
