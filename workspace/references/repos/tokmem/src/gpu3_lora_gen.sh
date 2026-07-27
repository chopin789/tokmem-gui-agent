#!/bin/bash
# GPU3: LoRA generalization eval (test_task + test_website + test_domain)
PYTHON=/gfs/space/private/xb/miniconda3/envs/tokmem_env/bin/python
SRC=/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/src
LOG=/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/gpu3_lora_gen.log

cd $SRC
export CUDA_VISIBLE_DEVICES=3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_COMPILE_DISABLE=1

echo "[$(date)] === LoRA Generalization Eval ===" | tee -a $LOG
$PYTHON -u eval_lora_generalization.py 2>&1 | tee -a $LOG

echo "[$(date)] GPU3 DONE." | tee -a $LOG
