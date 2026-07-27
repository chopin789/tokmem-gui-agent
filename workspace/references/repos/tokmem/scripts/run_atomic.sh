#!/bin/bash
# TokMem-GUI: Atomic Memory Recall Experiment
# Uses Qwen2.5-VL-7B backbone with frozen parameters

export PYTHONPATH=/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/src:$PYTHONPATH
PYTHON=/gfs/space/private/xb/miniconda3/envs/tokmem_env/bin/python

MODEL=/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b
DATA_DIR=/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/data/multimodal_mind2web
TEST_DIR=/gfs/space/private/xb/gui-agent/workspace/references/repos/comem-agent/CoMEM-Agent-Inference/Multimodal-Mind2Web/data

# Experiment 1: Standard training (all websites at once)
$PYTHON /gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/src/run_atomic.py \
    --data_dir $DATA_DIR \
    --test_data_dir $TEST_DIR \
    --model_name $MODEL \
    --lr 5e-3 \
    --batch_size 4 \
    --max_length 2048 \
    --num_epochs 1 \
    --min_count 5 \
    --k_candidates 20 \
    --output_dir /gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/atomic_standard \
    --seed 42

# Experiment 1b: Continual learning (introduce websites in 5 batches)
# $PYTHON /gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/src/run_atomic.py \
#     --data_dir $DATA_DIR \
#     --test_data_dir $TEST_DIR \
#     --model_name $MODEL \
#     --lr 5e-3 \
#     --batch_size 4 \
#     --max_length 2048 \
#     --num_epochs 1 \
#     --continual \
#     --num_batches 5 \
#     --output_dir /gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/atomic_continual \
#     --seed 42
