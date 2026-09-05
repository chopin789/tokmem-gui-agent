#!/usr/bin/env bash
set -euo pipefail

project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"

python_bin="$project_root/.venv/bin/python"
run_root=artifacts/vera/r088/official_task
block="$run_root/block"
episodic="$run_root/episodic/E.jsonl"
joint="$run_root/joint"
environment=artifacts/manifests/frozen_environment_vera_r088_odyssey_task19103.json
model=/gemini/space/private/xb/model/Qwen3-VL-4B-Instruct
image_dir=artifacts/datasets/gui_odyssey_latest/official_root/data/screenshots
trajectory_prefix=artifacts/indices/odyssey_task_train_clip_v1

if [[ ! -s "$episodic.manifest.json" ]]; then
  echo "merged E manifest is missing" >&2
  exit 1
fi

PYTHONPATH=.:src "$python_bin" scripts/build_frozen_environment_manifest.py \
  --artifact composition_impl=src/cuma/composition.py \
  --artifact environment_requirements=requirements-episodic.txt \
  --artifact episodic_checkpoint=artifacts/pilot/episodic_train_256_v2/qformer.pt \
  --artifact episodic_encoder=src/cuma/episodic/encoder.py \
  --artifact episodic_predictions="$episodic" \
  --artifact episodic_qformer=src/cuma/episodic/qformer.py \
  --artifact eval_dataset="$block/odyssey_eval.jsonl" \
  --artifact eval_retrieval_manifest="$block/retrieval.jsonl" \
  --artifact injection_impl=src/cuma/episodic/injection.py \
  --artifact joint_inference_impl=scripts/infer_joint_lattice.py \
  --artifact joint_types=artifacts/pilot/joint_type_embeddings_v2.pt \
  --artifact policy_chat_template="$model/chat_template.json" \
  --artifact policy_config="$model/config.json" \
  --artifact policy_index="$model/model.safetensors.index.json" \
  --artifact policy_preprocessor="$model/preprocessor_config.json" \
  --artifact policy_tokenizer="$model/tokenizer.json" \
  --artifact policy_tokenizer_config="$model/tokenizer_config.json" \
  --artifact policy_weights_1="$model/model-00001-of-00002.safetensors" \
  --artifact policy_weights_2="$model/model-00002-of-00002.safetensors" \
  --artifact procedural_checkpoint=legacy/procedural/experiments/bank12/checkpoint/tokmem_embeddings.pt \
  --artifact procedural_predictions="$block/odyssey_P.jsonl" \
  --artifact prospective_selection="$block/block_manifest.json" \
  --artifact retrieval_embeddings="$trajectory_prefix.embeddings.npy" \
  --artifact retrieval_metadata="$trajectory_prefix.metas.json" \
  --artifact retrieval_trajectories="$trajectory_prefix.trajectories.json" \
  --output "$environment" > "$run_root/environment.log" 2>&1

mkdir -p "$joint"
pids=()
for shard in 0 1 2 3 4 5 6 7; do
  manifest="$joint/J_shard${shard}.manifest.json"
  if [[ -s "$manifest" ]]; then
    echo "skip completed J shard $shard"
    continue
  fi
  PYTHONPATH=.:src "$python_bin" scripts/infer_joint_lattice.py \
    --eval-jsonl "$block/odyssey_eval.jsonl" \
    --eval-image-dir "$image_dir" \
    --retrieval-manifest "$block/retrieval.jsonl" \
    --conflict-manifest "$block/block_manifest.json" \
    --procedural-predictions "$block/odyssey_P.jsonl" \
    --procedural-checkpoint legacy/procedural/experiments/bank12/checkpoint \
    --qformer-checkpoint artifacts/pilot/episodic_train_256_v2/qformer.pt \
    --type-embeddings artifacts/pilot/joint_type_embeddings_v2.pt \
    --environment-manifest "$environment" \
    --trajectory-prefix "$trajectory_prefix" \
    --num-shards 8 --shard-id "$shard" --shard-by-retrieval \
    --top-k 3 --max-trajectory-steps 8 --max-new-tokens 96 \
    --max-pixels 200704 --device "cuda:$shard" \
    --output-dir "$joint" --output-prefix J \
    --batch-gain-lattice --use-kv-cache \
    > "$joint/J_shard${shard}.log" 2>&1 &
  pids+=("$!")
done

for pid in "${pids[@]}"; do
  wait "$pid"
done

gains=(
  0.25_0.25 0.25_0.5 0.25_1
  0.5_0.25 0.5_0.5 0.5_1
  1_0.25 1_0.5 1_1
)
for gain in "${gains[@]}"; do
  merge_args=()
  for shard in 0 1 2 3 4 5 6 7; do
    merge_args+=(--input "$joint/J_g${gain}_shard${shard}.jsonl")
  done
  PYTHONPATH=.:src "$python_bin" scripts/merge_prediction_shards.py \
    "${merge_args[@]}" --expected 19103 \
    --output "$joint/J_g${gain}.jsonl" \
    > "$joint/J_g${gain}_merge.log" 2>&1
done

echo "R088 joint lattice generation complete"
