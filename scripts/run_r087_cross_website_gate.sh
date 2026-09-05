#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"

r087_root="artifacts/vera/r087"
atomic_root="$r087_root/cross_website_atomic"
episodic_root="$r087_root/cross_website_episodic"
joint_root="$r087_root/cross_website_joint"
bank_root="$r087_root/cross_website_full_bank"
eval_root="$r087_root/factorized_frozen"
dataset="artifacts/vera/r083/offline/test_website.jsonl"
image_dir="artifacts/vera/r083/offline/screenshots/test_website"
selection="$r087_root/cross_website_full_block.json"
retrieval="$r087_root/cross_website_retrieval.jsonl"
trajectory_prefix="artifacts/indices/mind2web_train_clip_v1"
model="/gemini/space/private/xb/model/Qwen3-VL-4B-Instruct"
procedural_checkpoint="legacy/procedural/experiments/bank12/checkpoint"
qformer_checkpoint="artifacts/pilot/episodic_train_256_v2/qformer.pt"
type_embeddings="artifacts/pilot/joint_type_embeddings_v2.pt"
source_descriptors="artifacts/vera/r083/test_task_full_bank/descriptors.pt"
source_bank="artifacts/vera/r083/test_task_full_bank/candidate_bank.pt"
source_closed_bank="artifacts/vera/r086/mind2web_factor_closure_bank.pt"
environment="$r087_root/frozen_environment.json"

mkdir -p "$episodic_root" "$joint_root" "$bank_root" "$eval_root"

atomic_ready=0
while [[ "$atomic_ready" -eq 0 ]]; do
  atomic_ready=1
  for source in 0 P; do
    for shard in 0 1 2 3; do
      manifest="$atomic_root/$source/shard${shard}.jsonl.manifest.json"
      if [[ ! -s "$manifest" ]]; then
        atomic_ready=0
      fi
    done
  done
  if [[ "$atomic_ready" -eq 0 ]]; then
    sleep 30
  fi
done

merge_four_atomic() {
  local source="$1"
  local output="$atomic_root/$source.jsonl"
  if [[ -s "$output.manifest.json" ]]; then
    return
  fi
  python scripts/merge_prediction_shards.py \
    --input "$atomic_root/$source/shard0.jsonl" \
    --input "$atomic_root/$source/shard1.jsonl" \
    --input "$atomic_root/$source/shard2.jsonl" \
    --input "$atomic_root/$source/shard3.jsonl" \
    --output "$output" --expected 1019 --indices-manifest "$selection" \
    > "$atomic_root/${source}_merge.log" 2>&1
}

merge_four_atomic 0
merge_four_atomic P

if [[ ! -s "$environment" ]]; then
  python scripts/build_frozen_environment_manifest.py \
    --artifact composition_impl=src/cuma/composition.py \
    --artifact episodic_checkpoint="$qformer_checkpoint" \
    --artifact episodic_encoder=src/cuma/episodic/encoder.py \
    --artifact episodic_qformer=src/cuma/episodic/qformer.py \
    --artifact eval_dataset="$dataset" \
    --artifact eval_retrieval_manifest="$retrieval" \
    --artifact injection_impl=src/cuma/episodic/injection.py \
    --artifact joint_inference_impl=scripts/infer_joint_lattice.py \
    --artifact joint_types="$type_embeddings" \
    --artifact policy_config="$model/config.json" \
    --artifact policy_index="$model/model.safetensors.index.json" \
    --artifact policy_tokenizer="$model/tokenizer.json" \
    --artifact policy_weights_1="$model/model-00001-of-00002.safetensors" \
    --artifact policy_weights_2="$model/model-00002-of-00002.safetensors" \
    --artifact procedural_checkpoint="$procedural_checkpoint/tokmem_embeddings.pt" \
    --artifact procedural_predictions="$atomic_root/P.jsonl" \
    --artifact retrieval_embeddings="$trajectory_prefix.embeddings.npy" \
    --artifact retrieval_metadata="$trajectory_prefix.metas.json" \
    --artifact retrieval_trajectories="$trajectory_prefix.trajectories.json" \
    --artifact target_selection="$selection" \
    --output "$environment" > "$r087_root/frozen_environment.log" 2>&1
fi

if [[ ! -s "$episodic_root/E.jsonl.manifest.json" ]]; then
  episodic_shards_ready=1
  for shard in 0 1 2 3 4 5 6 7; do
    if [[ ! -s "$episodic_root/E_shard${shard}.jsonl.manifest.json" ]]; then
      episodic_shards_ready=0
    fi
  done
  if [[ "$episodic_shards_ready" -eq 0 ]]; then
    episodic_pids=()
    for shard in 0 1 2 3 4 5 6 7; do
      python scripts/infer_episodic_pilot.py \
        --model-path "$model" --eval-jsonl "$dataset" \
        --eval-image-dir "$image_dir" --retrieval-manifest "$retrieval" \
        --qformer-checkpoint "$qformer_checkpoint" \
        --trajectory-prefix "$trajectory_prefix" --indices-manifest "$selection" \
        --num-shards 8 --shard-id "$shard" --shard-by-retrieval \
        --top-k 3 --max-trajectory-steps 8 --max-new-tokens 96 \
        --max-pixels 200704 --device "cuda:$shard" --use-kv-cache \
        --output "$episodic_root/E_shard${shard}.jsonl" \
        > "$episodic_root/E_shard${shard}.log" 2>&1 &
      episodic_pids+=("$!")
    done
    for pid in "${episodic_pids[@]}"; do
      wait "$pid"
    done
  fi
  episodic_inputs=()
  for shard in 0 1 2 3 4 5 6 7; do
    episodic_inputs+=(--input "$episodic_root/E_shard${shard}.jsonl")
  done
  python scripts/merge_prediction_shards.py "${episodic_inputs[@]}" \
    --output "$episodic_root/E.jsonl" --expected 1019 \
    --indices-manifest "$selection" > "$episodic_root/E_merge.log" 2>&1
fi

if [[ ! -s "$joint_root/J_g1_1.jsonl.manifest.json" ]]; then
  joint_shards_ready=1
  for shard in 0 1 2 3 4 5 6 7; do
    if [[ ! -s "$joint_root/J_shard${shard}.manifest.json" ]]; then
      joint_shards_ready=0
    fi
  done
  if [[ "$joint_shards_ready" -eq 0 ]]; then
    joint_pids=()
    for shard in 0 1 2 3 4 5 6 7; do
      python scripts/infer_joint_lattice.py \
        --model-path "$model" --eval-jsonl "$dataset" \
        --eval-image-dir "$image_dir" --retrieval-manifest "$retrieval" \
        --conflict-manifest "$selection" \
        --procedural-predictions "$atomic_root/P.jsonl" \
        --procedural-checkpoint "$procedural_checkpoint" \
        --qformer-checkpoint "$qformer_checkpoint" \
        --type-embeddings "$type_embeddings" \
        --environment-manifest "$environment" \
        --trajectory-prefix "$trajectory_prefix" --num-shards 8 \
        --shard-id "$shard" --shard-by-retrieval --top-k 3 \
        --max-trajectory-steps 8 --max-new-tokens 96 --max-pixels 200704 \
        --device "cuda:$shard" --output-dir "$joint_root" --output-prefix J \
        --batch-gain-lattice --use-kv-cache \
        > "$joint_root/J_shard${shard}.log" 2>&1 &
      joint_pids+=("$!")
    done
    for pid in "${joint_pids[@]}"; do
      wait "$pid"
    done
  fi
  joint_inputs=()
  for shard in 0 1 2 3 4 5 6 7; do
    joint_inputs+=(--input "$joint_root/J_g1_1_shard${shard}.jsonl")
  done
  python scripts/merge_prediction_shards.py "${joint_inputs[@]}" \
    --output "$joint_root/J_g1_1.jsonl" --expected 1019 \
    --indices-manifest "$selection" > "$joint_root/J_g1_1_merge.log" 2>&1
fi

for gains in 0.25_0.25 0.25_0.5 0.25_1 0.5_0.25 0.5_0.5 0.5_1 1_0.25 1_0.5; do
  output="$joint_root/J_g${gains}.jsonl"
  if [[ -s "$output.manifest.json" ]]; then
    continue
  fi
  joint_inputs=()
  for shard in 0 1 2 3 4 5 6 7; do
    joint_inputs+=(--input "$joint_root/J_g${gains}_shard${shard}.jsonl")
  done
  python scripts/merge_prediction_shards.py "${joint_inputs[@]}" \
    --output "$output" --expected 1019 --indices-manifest "$selection" \
    > "$joint_root/J_g${gains}_merge.log" 2>&1
done

cache="$bank_root/candidate_cache.jsonl"
if [[ ! -s "$cache.manifest.json" ]]; then
  python scripts/build_mind2web_vera_cache.py \
    --dataset "$dataset" \
    --source "0=$atomic_root/0.jsonl" \
    --source "P=$atomic_root/P.jsonl" \
    --source "E=$episodic_root/E.jsonl" \
    --joint "0.25,0.25=$joint_root/J_g0.25_0.25.jsonl" \
    --joint "0.25,0.5=$joint_root/J_g0.25_0.5.jsonl" \
    --joint "0.25,1=$joint_root/J_g0.25_1.jsonl" \
    --joint "0.5,0.25=$joint_root/J_g0.5_0.25.jsonl" \
    --joint "0.5,0.5=$joint_root/J_g0.5_0.5.jsonl" \
    --joint "0.5,1=$joint_root/J_g0.5_1.jsonl" \
    --joint "1,0.25=$joint_root/J_g1_0.25.jsonl" \
    --joint "1,0.5=$joint_root/J_g1_0.5.jsonl" \
    --joint "1,1=$joint_root/J_g1_1.jsonl" \
    --indices-manifest "$selection" --environment-manifest "$environment" \
    --output "$cache" > "$bank_root/candidate_cache.log" 2>&1
fi

descriptors="$bank_root/descriptors.pt"
if [[ ! -s "$descriptors.manifest.json" ]]; then
  python scripts/build_controller_descriptors.py \
    --cache "$cache" --dataset "$dataset" --image-dir "$image_dir" \
    --retrieval-manifest "$retrieval" --trajectory-prefix "$trajectory_prefix" \
    --reference-descriptors "$source_descriptors" --coordinate-width 1000 \
    --coordinate-height 1000 --device cuda:0 --output "$descriptors" \
    > "$bank_root/descriptors.log" 2>&1
fi

base_bank="$bank_root/candidate_bank.pt"
if [[ ! -s "$base_bank.manifest.json" ]]; then
  python scripts/build_vera_candidate_bank.py \
    --descriptors "$descriptors" --reference-bank "$source_bank" \
    --coordinate-width 1000 --coordinate-height 1000 --device cuda:0 \
    --output "$base_bank" > "$bank_root/candidate_bank.log" 2>&1
fi

closed_bank="$bank_root/factor_closure_bank.pt"
if [[ ! -s "$closed_bank.manifest.json" ]]; then
  python scripts/build_vera_factor_closure_bank.py \
    --bank "$base_bank" --cache "$cache" --device cuda:0 \
    --output "$closed_bank" > "$bank_root/factor_closure_bank.log" 2>&1
fi

inference_bank="$bank_root/fav_inference_view.pt"
if [[ ! -s "$inference_bank.manifest.json" ]]; then
  python scripts/build_vera_inference_view.py \
    --closed-bank "$closed_bank" --output "$inference_bank" \
    > "$bank_root/fav_inference_view.log" 2>&1
fi

eval_pids=()
for seed in 17 29 43; do
  if [[ -s "$eval_root/seed${seed}.json" ]]; then
    continue
  fi
  python scripts/eval_vera_factorized_frozen.py \
    --source-bank "$source_closed_bank" \
    --target-inference-bank "$inference_bank" \
    --target-evaluation-bank "$closed_bank" \
    --seed "$seed" --n-jobs 16 --output "$eval_root/seed${seed}.json" \
    > "$eval_root/seed${seed}.log" 2>&1 &
  eval_pids+=("$!")
done
for pid in "${eval_pids[@]}"; do
  wait "$pid"
done

python scripts/summarize_vera_frozen_multiseed.py \
  --bank "$closed_bank" \
  --result "$eval_root/seed17.json" \
  --result "$eval_root/seed29.json" \
  --result "$eval_root/seed43.json" \
  --output "$eval_root/pooled_gate.json" \
  > "$eval_root/pooled_gate.log" 2>&1

echo "R087 frozen Cross-Website gate complete"
