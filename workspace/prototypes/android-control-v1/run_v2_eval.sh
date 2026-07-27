#!/bin/bash
# Orchestrates v2 evaluation: convert ckpts, 8 inference runs (NoAdapt + Adapt
# × HL/LL × soft/oracle), post-process, ac_eval, trajectory_sr, conditional.
#
# Usage:
#   bash run_v2_eval.sh [--skip-convert]
#
# Assumes:
#   outputs/ckpts/noadapt_qwen3vl_v2/mem_bank_final.pt   (exists after training)
#   outputs/ckpts/adapt_phase1_qwen3vl_v2/               (Phase 1 artifacts)
#   outputs/ckpts/adapt_phase2_qwen3vl_v2/mem_bank_final.pt   (exists after training)

set -e
cd /gfs/space/private/xb/gui-agent/workspace/prototypes/android-control-v1
PY=/gfs/space/private/xb/miniconda3/envs/tokmem_env/bin/python
BB=/gfs/space/private/xb/gui-agent/workspace/models/Qwen3-VL-4B-Instruct

NOADAPT_HF=outputs/ckpts/noadapt_qwen3vl_v2_hf
ADAPT_HF=outputs/ckpts/adapt_phase2_qwen3vl_v2_hf
EVAL_NA=outputs/eval/noadapt_qwen3vl_v2
EVAL_AD=outputs/eval/adapt_phase2_qwen3vl_v2
LOGDIR=outputs/logs/inference
mkdir -p $EVAL_NA $EVAL_AD $LOGDIR

if [ "$1" != "--skip-convert" ]; then
    echo "=== Converting NoAdapt mem_bank → HF ckpt ==="
    $PY src/save_checkpoint.py \
        --backbone $BB \
        --mem-bank outputs/ckpts/noadapt_qwen3vl_v2/mem_bank_final.pt \
        --output $NOADAPT_HF 2>&1 | tail -5

    echo "=== Converting Adapt Phase 2 mem_bank → HF ckpt ==="
    $PY src/save_checkpoint.py \
        --backbone $BB \
        --phase1-lora-dir outputs/ckpts/adapt_phase1_qwen3vl_v2 \
        --mem-bank outputs/ckpts/adapt_phase2_qwen3vl_v2/mem_bank_final.pt \
        --output $ADAPT_HF 2>&1 | tail -5
fi

# ── Inference: 8 runs (NoAdapt × 4) then (Adapt × 4) ──
# Each run: 4 shards across 4 GPUs.
run_inference() {
    local CKPT=$1 TAG=$2 DATASET=$3 MODE=$4 OUTDIR=$5
    echo "=== Inference: $TAG / $DATASET / $MODE ==="
    for i in 0 1 2 3; do
        $PY src/eval/inference.py --checkpoint $CKPT \
            --dataset $DATASET --mode $MODE \
            --out-dir $OUTDIR --device cuda:$i --shard $i/4 \
            > $LOGDIR/${TAG}_${DATASET}_${MODE}_shard$i.log 2>&1 &
    done
    wait
}

# NoAdapt inference × 4
run_inference $NOADAPT_HF noadapt_qwen3vl_v2 ac_high soft   $EVAL_NA
run_inference $NOADAPT_HF noadapt_qwen3vl_v2 ac_high oracle $EVAL_NA
run_inference $NOADAPT_HF noadapt_qwen3vl_v2 ac_low  soft   $EVAL_NA
run_inference $NOADAPT_HF noadapt_qwen3vl_v2 ac_low  oracle $EVAL_NA

# Adapt inference × 4
run_inference $ADAPT_HF   adapt_qwen3vl_v2  ac_high soft   $EVAL_AD
run_inference $ADAPT_HF   adapt_qwen3vl_v2  ac_high oracle $EVAL_AD
run_inference $ADAPT_HF   adapt_qwen3vl_v2  ac_low  soft   $EVAL_AD
run_inference $ADAPT_HF   adapt_qwen3vl_v2  ac_low  oracle $EVAL_AD

# ── Post-processing: strip + ac_eval + trajectory_sr + conditional ──
post_process() {
    local TAG=$1 DATASET=$2 MODE=$3 OUTDIR=$4
    local SUBDIR
    case "$DATASET $MODE" in
      "ac_high soft")   SUBDIR=hl_soft;;
      "ac_high oracle") SUBDIR=hl_oracle;;
      "ac_low soft")    SUBDIR=ll_soft;;
      "ac_low oracle")  SUBDIR=ll_oracle;;
    esac
    mkdir -p $OUTDIR/$SUBDIR
    echo "=== Post-process: $TAG / $SUBDIR ==="
    $PY src/eval/strip_mem_token.py \
        --in-glob "$OUTDIR/*_${DATASET}_${MODE}_shard*.jsonl" \
        --out-file $OUTDIR/$SUBDIR/predictions.jsonl 2>&1 | tail -3
    $PY src/eval/run_eval.py \
        --pred $OUTDIR/$SUBDIR/predictions.jsonl \
        --tag ${TAG}_${SUBDIR} --out-dir $OUTDIR 2>&1 | tail -10
    $PY src/eval/trajectory_sr.py \
        --pred $OUTDIR/$SUBDIR/predictions.jsonl \
        --out $OUTDIR/$SUBDIR/trajectory_sr.json 2>&1 | tail -3
    $PY src/eval/conditional_analysis.py \
        --pred $OUTDIR/$SUBDIR/predictions.jsonl \
        --out $OUTDIR/$SUBDIR/conditional.json 2>&1 | tail -5
}

for DS in ac_high ac_low; do
    for MD in soft oracle; do
        post_process noadapt_qwen3vl_v2 $DS $MD $EVAL_NA
        post_process adapt_qwen3vl_v2  $DS $MD $EVAL_AD
    done
done

echo "=== ALL v2 EVAL COMPLETE ==="
