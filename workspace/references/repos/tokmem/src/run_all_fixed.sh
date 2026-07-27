#!/bin/bash
# Run all experiments sequentially with fixed data (shuffled candidates).
# Each step depends on the previous, so we run in order.

set -e
PYTHON=/gfs/space/private/xb/miniconda3/envs/tokmem_env/bin/python
SRC=/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/src
LOG=/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/run_all_fixed.log

cd $SRC

echo "============================================================" | tee -a $LOG
echo "[$(date)] Starting full experiment rerun with fixed data" | tee -a $LOG
echo "============================================================" | tee -a $LOG

# Step 1: Exp1 (TokMem atomic train + eval) — foundation for Exp2/Exp3
echo "" | tee -a $LOG
echo "[$(date)] === Step 1: Exp1 TokMem Atomic ===" | tee -a $LOG
$PYTHON run_exp1.py 2>&1 | tee -a $LOG
echo "[$(date)] Exp1 done." | tee -a $LOG

# Step 2: Baseline Base (zero-shot eval)
echo "" | tee -a $LOG
echo "[$(date)] === Step 2: Baseline Base (zero-shot) ===" | tee -a $LOG
$PYTHON run_baseline_base.py 2>&1 | tee -a $LOG
echo "[$(date)] Baseline Base done." | tee -a $LOG

# Step 3: Exp2 multistep train + single-step eval
echo "" | tee -a $LOG
echo "[$(date)] === Step 3: Exp2 Multi-step Train ===" | tee -a $LOG
$PYTHON run_exp2.py 2>&1 | tee -a $LOG
echo "[$(date)] Exp2 done." | tee -a $LOG

# Step 4: Exp2 compositional eval (teacher-forced)
echo "" | tee -a $LOG
echo "[$(date)] === Step 4: Exp2 Compositional Eval (Teacher-Forced) ===" | tee -a $LOG
$PYTHON run_exp2_compositional_eval.py 2>&1 | tee -a $LOG
echo "[$(date)] Exp2 compositional done." | tee -a $LOG

# Step 5: Exp2 autoregressive eval
echo "" | tee -a $LOG
echo "[$(date)] === Step 5: Exp2 Compositional Eval (Autoregressive) ===" | tee -a $LOG
$PYTHON run_exp2_compositional_eval_autoregressive.py 2>&1 | tee -a $LOG
echo "[$(date)] Exp2 autoregressive done." | tee -a $LOG

# Step 6: Exp3 generalization (test_task / test_website / test_domain)
echo "" | tee -a $LOG
echo "[$(date)] === Step 6: Exp3 Generalization ===" | tee -a $LOG
$PYTHON run_exp3.py 2>&1 | tee -a $LOG
echo "[$(date)] Exp3 done." | tee -a $LOG

echo "" | tee -a $LOG
echo "============================================================" | tee -a $LOG
echo "[$(date)] ALL EXPERIMENTS COMPLETE." | tee -a $LOG
echo "============================================================" | tee -a $LOG
