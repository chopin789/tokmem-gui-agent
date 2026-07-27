# GUI-Odyssey task_split sample200 results

Eval set: 200 complete task_split test episodes, 3635 steps, screenshots in GUI-Odyssey/data/screenshots/.

| model | episodes | steps | AMS | Episode SR | Action Type Acc | Parse Valid | Text Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 200 | 3635 | 42.20 | 0.00 | 68.72 | 99.86 | 86.57 |
| lora | 200 | 3635 | 19.42 | 0.00 | 62.45 | 100.00 | 84.49 |
| tokmem | 200 | 3635 | 42.23 | 0.00 | 68.80 | 99.86 | 85.88 |

## Per-action exact accuracy

| action | count | base | lora | tokmem |
|---|---:|---:|---:|---:|
| CLICK | 2311 | 49.33 | 13.98 | 49.46 |
| COMPLETE | 196 | 6.63 | 8.16 | 6.63 |
| IMPOSSIBLE | 4 | 0.00 | 0.00 | 0.00 |
| LONG_PRESS | 32 | 21.88 | 3.12 | 25.00 |
| PRESS_BACK | 5 | 0.00 | 20.00 | 0.00 |
| PRESS_HOME | 310 | 0.00 | 0.00 | 0.00 |
| SCROLL | 345 | 0.00 | 0.00 | 0.00 |
| TYPE | 432 | 86.57 | 84.49 | 85.88 |

## Per-action type accuracy

| action | count | base | lora | tokmem |
|---|---:|---:|---:|---:|
| CLICK | 2311 | 90.44 | 78.88 | 90.52 |
| COMPLETE | 196 | 6.63 | 8.16 | 6.63 |
| IMPOSSIBLE | 4 | 0.00 | 0.00 | 0.00 |
| LONG_PRESS | 32 | 25.00 | 56.25 | 28.12 |
| PRESS_BACK | 5 | 0.00 | 20.00 | 0.00 |
| PRESS_HOME | 310 | 0.00 | 0.00 | 0.00 |
| SCROLL | 345 | 3.77 | 10.43 | 3.77 |
| TYPE | 432 | 86.57 | 87.04 | 86.57 |
