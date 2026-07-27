# v1 vs v2 Layout: Full Comparison (Qwen3-VL-4B)

## 1. Step-level SR / Type SR / Trajectory SR

`HL-SR` = Full-LL step SR; `HL-Type` = Type-LL; `Traj-X` = episode-level trajectory SR.

| Method | HL-SR | HL-Type | HL-SR(oracle) | LL-SR | LL-Type | LL-SR(oracle) | Traj-HL | Traj-LL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v1 NoAdapt | 43.77 | 63.96 | 48.94 | 70.51 | 82.11 | 72.82 | 5.10% | 20.82% |
| v1 Adapt | 52.82 | 71.26 | 60.00 | 79.98 | 91.04 | 80.12 | 10.20% | 38.81% |
| v1 Full SFT | 52.10 | 70.01 | — | 77.11 | 88.47 | — | 10.48% | 34.07% |
| v1 Base | 12.22 | 20.98 | — | 32.32 | 48.33 | — | 0.00% | 0.00% |
| v1 LoRA-only | 54.85 | 71.81 | — | 78.19 | 89.06 | — | 10.13% | 34.77% |
| v2 NoAdapt | 39.65 | 58.33 | 49.22 | 69.03 | 80.53 | 71.32 | 5.10% | 19.69% |
| v2 Adapt | 51.82 | 69.21 | 55.84 | 78.45 | 91.00 | 79.24 | 8.43% | 35.69% |

## 2. Routing accuracy (soft-mode, TokMem runs only)

| Run | Mode | emit_rate | routing_acc | cond_delta | ground|route✓ | ground|route✗ |
|---|---|---:|---:|---:|---:|---:|
| v1 NoAdapt | HL | 100.00% | 68.41% | +42.34pp | 57.12% | 14.78% |
| v1 NoAdapt | LL | 100.00% | 87.90% | +66.69pp | 78.58% | 11.90% |
| v1 Adapt | HL | 100.00% | 72.69% | +59.06pp | 68.89% | 9.83% |
| v1 Adapt | LL | 100.00% | 91.70% | +87.05pp | 87.21% | 0.16% |
| v2 NoAdapt | HL | 97.47% | 46.51% | +35.32pp | 59.05% | 23.73% |
| v2 NoAdapt | LL | 100.00% | 89.08% | +73.50pp | 77.06% | 3.56% |
| v2 Adapt | HL | 99.96% | 69.55% | +69.17pp | 72.88% | 3.71% |
| v2 Adapt | LL | 99.97% | 91.48% | +85.25pp | 85.70% | 0.46% |

## 3. v1 → v2 deltas (Adapt and NoAdapt only)

| Method | Level | v1 SR | v2 SR | Δ SR | v1 routing_acc | v2 routing_acc | Δ routing |
|---|---|---:|---:|---:|---:|---:|---:|
| NoAdapt | HL | 43.77 | 39.65 | -4.13 | 68.41% | 46.51% | -21.90pp |
| NoAdapt | LL | 70.51 | 69.03 | -1.48 | 87.90% | 89.08% | +1.18pp |
| Adapt | HL | 52.82 | 51.82 | -1.00 | 72.69% | 69.55% | -3.14pp |
| Adapt | LL | 79.98 | 78.45 | -1.53 | 91.70% | 91.48% | -0.22pp |

## 4. Subsplit breakdown (Full-LL step SR)

| Method | Level | Mode | Full-LL | IDD-LL | app_unseen-LL | task_unseen-LL | category_unseen-LL |
|---|---|---|---:|---:|---:|---:|---:|
| v1 NoAdapt | HL | soft | 43.77 | 44.48 | 38.38 | 48.05 | 42.58 |
| v1 NoAdapt | HL | oracle | 48.94 | 49.79 | 39.39 | 55.25 | 47.42 |
| v1 NoAdapt | LL | soft | 70.51 | 70.56 | 62.63 | 70.43 | 70.70 |
| v1 NoAdapt | LL | oracle | 72.82 | 72.86 | 64.65 | 73.54 | 72.90 |
| v1 Adapt | HL | soft | 52.82 | 54.45 | 50.51 | 54.09 | 51.05 |
| v1 Adapt | HL | oracle | 60.00 | 60.06 | 56.57 | 62.65 | 59.65 |
| v1 Adapt | LL | soft | 79.98 | 80.38 | 76.77 | 79.96 | 79.67 |
| v1 Adapt | LL | oracle | 80.12 | 80.44 | 76.77 | 79.96 | 79.93 |
| v2 NoAdapt | HL | soft | 39.65 | 38.68 | 37.37 | 42.80 | 40.23 |
| v2 NoAdapt | HL | oracle | 49.22 | 48.67 | 49.49 | 53.11 | 49.21 |
| v2 NoAdapt | LL | soft | 69.03 | 69.16 | 64.65 | 67.12 | 69.31 |
| v2 NoAdapt | LL | oracle | 71.32 | 71.29 | 66.67 | 69.46 | 71.74 |
| v2 Adapt | HL | soft | 51.82 | 53.24 | 52.53 | 56.42 | 49.69 |
| v2 Adapt | HL | oracle | 55.84 | 56.83 | 52.53 | 61.67 | 54.08 |
| v2 Adapt | LL | soft | 78.45 | 79.23 | 76.77 | 78.02 | 77.77 |
| v2 Adapt | LL | oracle | 79.24 | 79.76 | 76.77 | 78.21 | 78.94 |
| v1 LoRA-only | HL | soft | 54.85 | 55.40 | 49.49 | 62.26 | 53.37 |
| v1 LoRA-only | LL | soft | 78.19 | 78.64 | 73.74 | 78.79 | 77.77 |
