#!/usr/bin/env bash
set -euo pipefail

project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"

python_bin="$project_root/.venv/bin/python"
run_root=artifacts/vera/r088/official_task
block="$run_root/block"
joint="$run_root/joint"
cache="$run_root/candidate_cache.jsonl"
descriptors="$run_root/descriptors.pt"
generated_bank="$run_root/generated_bank.pt"
closed_bank="$run_root/grammar_closed_bank.pt"
environment=artifacts/manifests/frozen_environment_vera_r088_odyssey_task19103.json
image_dir=artifacts/datasets/gui_odyssey_latest/official_root/data/screenshots
odyssey_root=external/GUI-Odyssey
trajectory_prefix=artifacts/indices/odyssey_task_train_clip_v1
clip_model=artifacts/models/modelscope/openai-mirror/clip-vit-base-patch32

for gain in 0.25_0.25 0.25_0.5 0.25_1 0.5_0.25 0.5_0.5 0.5_1 1_0.25 1_0.5 1_1; do
  if [[ ! -s "$joint/J_g${gain}.jsonl.manifest.json" ]]; then
    echo "merged J manifest is missing for $gain" >&2
    exit 1
  fi
done

PYTHONPATH=.:src "$python_bin" scripts/build_odyssey_vera_cache.py \
  --dataset "$block/odyssey_eval.jsonl" --odyssey-root "$odyssey_root" \
  --source "0=$block/odyssey_0.jsonl" \
  --source "P=$block/odyssey_P.jsonl" \
  --source "E=$run_root/episodic/E.jsonl" \
  --joint "0.25,0.25=$joint/J_g0.25_0.25.jsonl" \
  --joint "0.25,0.5=$joint/J_g0.25_0.5.jsonl" \
  --joint "0.25,1=$joint/J_g0.25_1.jsonl" \
  --joint "0.5,0.25=$joint/J_g0.5_0.25.jsonl" \
  --joint "0.5,0.5=$joint/J_g0.5_0.5.jsonl" \
  --joint "0.5,1=$joint/J_g0.5_1.jsonl" \
  --joint "1,0.25=$joint/J_g1_0.25.jsonl" \
  --joint "1,0.5=$joint/J_g1_0.5.jsonl" \
  --joint "1,1=$joint/J_g1_1.jsonl" \
  --environment-manifest "$environment" --output "$cache" \
  > "$run_root/candidate_cache.log" 2>&1

PYTHONPATH=.:src "$python_bin" scripts/build_controller_descriptors.py \
  --cache "$cache" --dataset "$block/odyssey_eval.jsonl" \
  --image-dir "$image_dir" --retrieval-manifest "$block/retrieval.jsonl" \
  --trajectory-prefix "$trajectory_prefix" \
  --reference-descriptors artifacts/r020/ac_high_controller_descriptors_proposal_2000.pt \
  --clip-model "$clip_model" --device cuda:0 --batch-size 64 --num-folds 5 \
  --coordinate-width 1000 --coordinate-height 1000 --output "$descriptors" \
  > "$run_root/descriptors.log" 2>&1

PYTHONPATH=.:src "$python_bin" scripts/build_vera_candidate_bank.py \
  --descriptors "$descriptors" \
  --reference-bank artifacts/vera/ac_high_candidate_bank_2000.pt \
  --device cuda:0 --batch-size 384 \
  --coordinate-width 1000 --coordinate-height 1000 \
  --output "$generated_bank" > "$run_root/generated_bank.log" 2>&1

PYTHONPATH=.:src "$python_bin" scripts/build_vera_grammar_closure_bank.py \
  --bank "$generated_bank" --benchmark odyssey \
  --label-source "$block/odyssey_eval.jsonl" --clip-model "$clip_model" \
  --device cuda:0 --output "$closed_bank" \
  > "$run_root/grammar_closed_bank.log" 2>&1

# The old 200-episode development bank freezes episode identities before R088.
# Train only on those identities, then evaluate the other 935 official Task
# episodes without target calibration.
mkdir -p "$run_root/prospective"
for family in generated closed; do
  if [[ "$family" == generated ]]; then source_bank="$generated_bank"; else source_bank="$closed_bank"; fi
  PYTHONPATH=.:src "$python_bin" scripts/subset_vera_bank_by_episode.py \
    --bank "$source_bank" \
    --episode-bank artifacts/vera/r067/odyssey_full3635.pt \
    --mode include --output "$run_root/prospective/${family}_dev200.pt" \
    > "$run_root/prospective/${family}_dev200.log" 2>&1
  PYTHONPATH=.:src "$python_bin" scripts/subset_vera_bank_by_episode.py \
    --bank "$source_bank" \
    --episode-bank artifacts/vera/r067/odyssey_full3635.pt \
    --mode exclude --output "$run_root/prospective/${family}_fresh935.pt" \
    > "$run_root/prospective/${family}_fresh935.log" 2>&1
done

pids=()
for family in generated closed; do
  PYTHONPATH=.:src "$python_bin" scripts/train_vera_frozen.py \
    --bank "$run_root/prospective/${family}_dev200.pt" \
    --candidate-ablation no-disagreement --seeds 17 29 43 \
    --output "$run_root/prospective/${family}_dev200.joblib" \
    > "$run_root/prospective/${family}_train.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done

pids=()
for family in generated closed; do
  PYTHONPATH=.:src "$python_bin" scripts/eval_vera_frozen.py \
    --verifier "$run_root/prospective/${family}_dev200.joblib" \
    --bank "$run_root/prospective/${family}_fresh935.pt" \
    --output "$run_root/prospective/${family}_fresh935.json" \
    > "$run_root/prospective/${family}_fresh935_eval.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done

PYTHONPATH=.:src "$python_bin" scripts/analyze_vera_frozen_grammar_closure.py \
  --bank "$run_root/prospective/closed_fresh935.pt" \
  --closed-result "$run_root/prospective/closed_fresh935.json" \
  --generated-result "$run_root/prospective/generated_fresh935.json" \
  --output "$run_root/prospective/closure_vs_generated_fresh935.json" \
  > "$run_root/prospective/closure_vs_generated_fresh935.log" 2>&1

mkdir -p "$run_root/generated_oof" "$run_root/closed_oof" "$run_root/staged_oof"
seeds=(17 29 43)
pids=()
for seed in "${seeds[@]}"; do
  PYTHONPATH=.:src "$python_bin" scripts/pilot_vera_success_oof.py \
    --bank "$generated_bank" --seed "$seed" --candidate-ablation no-disagreement \
    --n-jobs 32 --output "$run_root/generated_oof/seed${seed}.json" \
    > "$run_root/generated_oof/seed${seed}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done

pids=()
for seed in "${seeds[@]}"; do
  PYTHONPATH=.:src "$python_bin" scripts/pilot_vera_success_oof.py \
    --bank "$closed_bank" --seed "$seed" --candidate-ablation no-disagreement \
    --n-jobs 32 --output "$run_root/closed_oof/seed${seed}.json" \
    > "$run_root/closed_oof/seed${seed}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done

analysis_args=()
summary_args=()
for seed in "${seeds[@]}"; do
  analysis_args+=(--result "$run_root/closed_oof/seed${seed}.json")
  analysis_args+=(--baseline-result "$run_root/generated_oof/seed${seed}.json")
  summary_args+=(--result "$run_root/closed_oof/seed${seed}.json")
done
PYTHONPATH=.:src "$python_bin" scripts/analyze_vera_grammar_closure.py \
  --bank "$closed_bank" "${analysis_args[@]}" \
  --output "$run_root/closure_vs_generated.json" \
  > "$run_root/closure_vs_generated.log" 2>&1
PYTHONPATH=.:src "$python_bin" scripts/summarize_vera_multiseed.py \
  --bank "$closed_bank" "${summary_args[@]}" --variant argmax \
  --baseline best-fixed --bootstrap-samples 20000 \
  --output "$run_root/closure_vs_best_fixed.json" \
  > "$run_root/closure_vs_best_fixed.log" 2>&1

pids=()
for seed in "${seeds[@]}"; do
  if [[ -s "$run_root/staged_oof/seed${seed}.json" ]]; then
    echo "skip completed staged OOF seed $seed"
    continue
  fi
  PYTHONPATH=.:src "$python_bin" scripts/eval_vera_staged_bank_oof.py \
    --bank "$closed_bank" --seed "$seed" --n-jobs 32 \
    --output "$run_root/staged_oof/seed${seed}.json" \
    > "$run_root/staged_oof/seed${seed}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done

PYTHONPATH=.:src "$python_bin" scripts/summarize_r088_core.py \
  --run-root "$run_root" \
  --output-json "$run_root/core_summary.json" \
  --output-md "$run_root/core_summary.md" \
  > "$run_root/core_summary.log" 2>&1

"$python_bin" scripts/build_main_table.py \
  > "$run_root/main_table_refresh.log" 2>&1
"$python_bin" scripts/plot_main_story.py \
  > "$run_root/main_figure_refresh.log" 2>&1

echo "R088 official Task postprocessing and OOF complete"
