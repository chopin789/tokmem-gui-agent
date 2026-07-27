# GUI-Odyssey task_split sample200 fixed results

| model | episodes | steps | AMS | Episode SR | Action Type Acc | Parse Valid | Text Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 200 | 3635 | 39.94 | 0.00 | 70.04 | 99.86 | 60.19 |
| lora | 200 | 3635 | 11.20 | 0.00 | 59.81 | 100.00 | 23.61 |
| tokmem | 200 | 3635 | 39.94 | 0.00 | 69.99 | 99.86 | 60.19 |

## Per-action exact accuracy

| action | count | base | lora | tokmem |
|---|---:|---:|---:|---:|
| CLICK | 2311 | 50.84 | 10.39 | 50.89 |
| COMPLETE | 196 | 5.61 | 29.08 | 5.10 |
| IMPOSSIBLE | 4 | 0.00 | 0.00 | 0.00 |
| LONG_PRESS | 32 | 18.75 | 0.00 | 18.75 |
| PRESS_BACK | 5 | 0.00 | 0.00 | 0.00 |
| PRESS_HOME | 310 | 0.00 | 0.00 | 0.00 |
| SCROLL | 345 | 0.00 | 2.32 | 0.00 |
| TYPE | 432 | 60.19 | 23.61 | 60.19 |

## Per-action type accuracy

| action | count | base | lora | tokmem |
|---|---:|---:|---:|---:|
| CLICK | 2311 | 92.82 | 78.62 | 92.82 |
| COMPLETE | 196 | 5.61 | 29.08 | 5.10 |
| IMPOSSIBLE | 4 | 0.00 | 0.00 | 0.00 |
| LONG_PRESS | 32 | 56.25 | 9.38 | 56.25 |
| PRESS_BACK | 5 | 0.00 | 0.00 | 0.00 |
| PRESS_HOME | 310 | 0.00 | 0.00 | 0.00 |
| SCROLL | 345 | 0.00 | 2.90 | 0.00 |
| TYPE | 432 | 86.11 | 66.44 | 85.88 |
