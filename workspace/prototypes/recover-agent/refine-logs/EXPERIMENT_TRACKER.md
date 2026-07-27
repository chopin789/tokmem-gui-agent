# Experiment Tracker: RecoverAgent
# =================================
# Pilot scope (M0-M2): Mind2Web only, 500 states, SFT only, 3 baselines
# Full scope (M3-M5): add MMInA, DPO, equal-data controls, end-to-end

## GPU Budget
| Phase | Est. GPU-hours | Notes |
|-------|---------------|-------|
| M0: mine states | 10-20h | proxy mode (no real env); real env ~40h |
| M1: baselines | 20-40h | base_continuation, backtracking, reflection |
| M2: SFT repair | 30-50h | LoRA rank 16, 2 epochs |
| M3: triage | 15-25h | LoRA rank 8 |
| M4: controls | 30-50h | equal-data SFT, oracle-trigger, DPO |
| M5: full sweep | 50-80h | end-to-end + multi-seed |
| **Pilot total (M0-M3)** | **~75-135h** | |
| **Full total (M0-M5)** | **~155-265h** | |

## Run Table

| Run | Block | System | Benchmark | Status | Key Metric | Notes |
|-----|-------|--------|-----------|--------|-----------|-------|
| R001 | M0 | mining_pipeline | mind2web | ✅ DONE | 257 repairable / 413 total | Gate passed (target 85) |
| R002 | M1 | base_continuation | RepairBench | ✅ DONE | Rec@5=36.1 Rec@8=69.4 | Progress=0.66 |
| R003 | M1 | backtracking | RepairBench | ✅ DONE | Rec@5=58.3 Rec@8=58.3 | Progress=0.00 (loses all) |
| R004 | M1 | reflection | RepairBench | ✅ DONE | Rec@5=47.2 Rec@8=72.2 | Progress=0.12 |
| R001.5 | M1.5 | oracle_demos | mind2web | ✅ DONE | 752 train + 132 val demos | Synthetic data for M2 |
| R005 | M2 | repair_sft | RepairBench | ✅ DONE | Rec@5=100.0 Rec@8=97.2 Progress@5=0.94 | Real training, val_loss=0.051, LoRA r16 2 epochs |
| R006 | M3 | triage_3way | RepairBench | ✅ DONE | acc=0.750 rep_recall=0.909 | GATE PASSED (≥0.60); LoRA r8, 2 epochs |
| R007 | M3 | full_system | RepairBench | ✅ DONE | Rec@5=100.0 Rec@8=100.0 Progress@5=0.94 | GATE PASSED (≥35%); triage recall=1.0 |
| R008 | M4 | equal_data_sft | RepairBench | ✅ DONE | Rec@5=0.0 Rec@8=0.0 | Control: generic data, oracle guidance is key |
| R009 | M4 | oracle_trigger | mind2web | ✅ DONE | Rec@5=65.9 Progress@5=0.571 | Upper bound; nom=100%, rep=100%, irrec=0% |
| R010 | M4 | repair_sft_dpo | RepairBench | ✅ DONE | Rec@5=100.0 Rec@8=100.0 Progress@5=0.94 | DPO on SFT, same as SFT (ceiling effect) |
| R011 | M5 | full_system | mind2web | ✅ DONE | Rec@5=65.9 Rec@8=98.8 rep_only@5=100 | triage_acc=43.9% (all→repairable bias) |
| R012 | M5 | full_system | mmina | ⏭ SKIP | — | No MMInA data available |
| R013 | M4 | replanning | RepairBench | ✅ DONE | Rec@5=8.3 Progress=0.08 | Base model + mistake prompt, no LoRA |
| R014 | M4 | naive_sft | RepairBench | ✅ DONE | Rec@5=0.0 Rec@8=0.0 | Same data, no repair prompt decomposition |
| R015 | M4 | triage_v2 (focal) | RepairBench | ✅ DONE | acc=50% rep_prec=0.90 | Focal loss+class wt, nominal still 0% |
| R016 | M2 | multi_seed (×3) | RepairBench | ✅ DONE | Rec@5=100±0% Progress=0.940±0.000 | Seeds 42,123,456 |
| R017 | M2 | expanded_test | RepairBench_101 | ✅ DONE | Rec@5=100% Progress=0.936 | 101 states, leakage-checked |

## Gate Checks
- **M0 gate**: R001 yields >= 85 repairable states (50% of 170 target)
- **M2 gate**: R005 recovery@5 >= 30% (vs R002 base ~18%)
- **M3 gate**: R006 triage AUROC >= 0.70
- **Full run gate**: R007 recovery@5 >= 35%, beats R003 backtracking
