#!/bin/bash
# GPU3: Wait for Exp1 to finish, then run Exp3 generalization
PYTHON=/gfs/space/private/xb/miniconda3/envs/tokmem_env/bin/python
SRC=/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/src
LOG=/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/gpu3_exp3.log
EXP1_PID=2821463

cd $SRC
export CUDA_VISIBLE_DEVICES=3

echo "[$(date)] GPU3: Waiting for Exp1 (PID $EXP1_PID) to finish..." | tee -a $LOG
while kill -0 $EXP1_PID 2>/dev/null; do
    sleep 30
done
echo "[$(date)] GPU3: Exp1 done. Starting Exp3." | tee -a $LOG

echo "[$(date)] === Exp3: Generalization Eval ===" | tee -a $LOG
$PYTHON run_exp3.py 2>&1 | tee -a $LOG

echo "[$(date)] GPU3: Exp3 done." | tee -a $LOG
