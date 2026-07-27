# OPD Distillation Summary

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

## Distilled Model Details

| 模型 | AC-HL Step | AC-HL Type | AC-HL Parse | AC-LL Step | AC-LL Type | AC-LL Parse | AC SOP-Prog | AC SOP-SR | Odyssey AMS | Odyssey Type |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| distill-lora(7tok) | 12.47 | 26.83 | 32.97 | 33.03 | 64.21 | 75.23 | 0.00 | 0.00 | 17.14 | 69.93 |
| distill-lora(bank) | 12.79 | 27.39 | 33.38 | 32.99 | 64.21 | 75.21 | 0.00 | 0.00 | 17.17 | 69.90 |
| distill-full(7tok) | 51.04 | 73.56 | 99.91 | 77.15 | 88.97 | 100.00 | 20.73 | 9.99 | 14.91 | 60.88 |
| distill-full(bank) | 51.58 | 70.80 | 99.97 | 76.73 | 88.70 | 100.00 | 14.11 | 5.88 | 15.38 | 60.11 |

## Notes

- Full-parameter OPD works on AC: both full distilled students beat their TokMem teachers on AC-HL/AC-LL while requiring no mem token at inference.
- Distill-LoRA failed on AC output validity: parse rate is about 33% on AC-HL and 75% on AC-LL, which collapses SOP to zero.
- Odyssey remains poor for all distilled students. Removing mem tokens did not fix OOD generalization; the full distilled students are close to the original LoRA OOD failure mode.
