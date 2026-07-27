#!/bin/bash
# GPU2: Wait for Exp1 to finish, then run Exp2 full pipeline
PYTHON=/gfs/space/private/xb/miniconda3/envs/tokmem_env/bin/python
SRC=/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/src
LOG=/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/gpu2_exp2.log
EXP1_PID=2821463

cd $SRC
export CUDA_VISIBLE_DEVICES=2

echo "[$(date)] GPU2: Waiting for Exp1 (PID $EXP1_PID) to finish..." | tee -a $LOG
while kill -0 $EXP1_PID 2>/dev/null; do
    sleep 30
done
echo "[$(date)] GPU2: Exp1 done. Starting Exp2 pipeline." | tee -a $LOG

echo "[$(date)] === Exp2: Multi-step Train + Eval ===" | tee -a $LOG
$PYTHON run_exp2.py 2>&1 | tee -a $LOG

echo "[$(date)] === Exp2: Compositional Eval (Teacher-Forced) ===" | tee -a $LOG
$PYTHON run_exp2_compositional_eval.py 2>&1 | tee -a $LOG

echo "[$(date)] === Exp2: Compositional Eval (Autoregressive) ===" | tee -a $LOG
$PYTHON run_exp2_compositional_eval_autoregressive.py 2>&1 | tee -a $LOG

echo "[$(date)] GPU2: All Exp2 done." | tee -a $LOG
