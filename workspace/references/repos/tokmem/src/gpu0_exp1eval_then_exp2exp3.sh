#!/bin/bash
# GPU0: Exp1 eval → Exp2 full → Exp3
PYTHON=/gfs/space/private/xb/miniconda3/envs/tokmem_env/bin/python
SRC=/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/src
LOG=/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/gpu0_rerun.log

cd $SRC
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "[$(date)] === Exp1 Eval (fixed ckpt) ===" | tee -a $LOG
$PYTHON eval_exp1_fixed.py 2>&1 | tee -a $LOG

echo "[$(date)] === Exp2 Train + Eval ===" | tee -a $LOG
$PYTHON run_exp2.py 2>&1 | tee -a $LOG

echo "[$(date)] === Exp2 Compositional (Teacher-Forced) ===" | tee -a $LOG
$PYTHON run_exp2_compositional_eval.py 2>&1 | tee -a $LOG

echo "[$(date)] === Exp2 Compositional (Autoregressive) ===" | tee -a $LOG
$PYTHON run_exp2_compositional_eval_autoregressive.py 2>&1 | tee -a $LOG

echo "[$(date)] === Exp3 Generalization ===" | tee -a $LOG
$PYTHON run_exp3.py 2>&1 | tee -a $LOG

echo "[$(date)] ALL DONE on GPU0." | tee -a $LOG
