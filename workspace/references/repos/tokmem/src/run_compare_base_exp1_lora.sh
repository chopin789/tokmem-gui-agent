#!/bin/bash
# Fair comparison runner: Base vs Exp1 TokMem vs LoRA.

set -euo pipefail

PYTHON=/gfs/space/private/xb/miniconda3/envs/tokmem_env/bin/python
SRC=/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/src
LOG=/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/run_compare_base_exp1_lora.log

cd "$SRC"

echo "============================================================" | tee -a "$LOG"
echo "[$(date)] Starting fair comparison: base vs exp1 vs lora" | tee -a "$LOG"
echo "============================================================" | tee -a "$LOG"

echo "" | tee -a "$LOG"
echo "[$(date)] === Step 1: Base zero-shot eval ===" | tee -a "$LOG"
"$PYTHON" run_baseline_base.py 2>&1 | tee -a "$LOG"

echo "" | tee -a "$LOG"
echo "[$(date)] === Step 2: Exp1 TokMem train + eval ===" | tee -a "$LOG"
"$PYTHON" run_exp1.py 2>&1 | tee -a "$LOG"

echo "" | tee -a "$LOG"
echo "[$(date)] === Step 3: LoRA train ===" | tee -a "$LOG"
"$PYTHON" run_baseline_lora.py 2>&1 | tee -a "$LOG"

echo "" | tee -a "$LOG"
echo "[$(date)] === Step 4: LoRA eval ===" | tee -a "$LOG"
"$PYTHON" run_eval_lora.py 2>&1 | tee -a "$LOG"

echo "" | tee -a "$LOG"
echo "============================================================" | tee -a "$LOG"
echo "[$(date)] Fair comparison complete." | tee -a "$LOG"
echo "============================================================" | tee -a "$LOG"
