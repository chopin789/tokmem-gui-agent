# GUI-Odyssey token ablation routing results

| mode | routing | episodes | steps | AMS | Episode SR | Action Type Acc | Parse Valid | Text Acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| flat12 | oracle | 200 | 3635 | 36.81 | 0.00 | 77.77 | 99.92 | 63.19 |
| flat12 | logit | 200 | 3635 | 29.30 | 0.00 | 59.12 | 100.00 | 60.65 |
| bank12 | oracle | 200 | 3635 | 35.76 | 0.00 | 78.68 | 99.89 | 67.59 |
| bank12 | logit | 200 | 3635 | 23.66 | 0.00 | 52.63 | 100.00 | 64.58 |

## Per-action exact accuracy

| action | flat12 oracle | flat12 logit | bank12 oracle | bank12 logit |
|---|---:|---:|---:|---:|
| CLICK | 36.09 | 34.31 | 33.67 | 23.54 |
| COMPLETE | 6.12 | 4.59 | 8.16 | 7.65 |
| IMPOSSIBLE | 0.00 | 0.00 | 0.00 | 0.00 |
| LONG_PRESS | 3.12 | 0.00 | 0.00 | 0.00 |
| PRESS_BACK | 100.00 | 0.00 | 0.00 | 0.00 |
| PRESS_HOME | 0.00 | 0.00 | 0.00 | 0.00 |
| SCROLL | 61.74 | 0.29 | 62.03 | 6.38 |
| TYPE | 63.19 | 60.65 | 67.59 | 64.58 |
