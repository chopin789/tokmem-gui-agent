#!/bin/bash
# GPU1: Exp2 train + all compositional evals
PYTHON=/gfs/space/private/xb/miniconda3/envs/tokmem_env/bin/python
SRC=/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/src
LOG=/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/gpu1_exp2.log

cd $SRC
export CUDA_VISIBLE_DEVICES=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_COMPILE_DISABLE=1

echo "[$(date)] === Exp2 Train + Eval ===" | tee -a $LOG
$PYTHON -u run_exp2.py 2>&1 | tee -a $LOG

echo "[$(date)] === Exp2 Compositional (Teacher-Forced) ===" | tee -a $LOG
$PYTHON -u run_exp2_compositional_eval.py 2>&1 | tee -a $LOG

echo "[$(date)] === Exp2 Compositional (Autoregressive) ===" | tee -a $LOG
$PYTHON -u run_exp2_compositional_eval_autoregressive.py 2>&1 | tee -a $LOG

echo "[$(date)] GPU1 DONE." | tee -a $LOG
