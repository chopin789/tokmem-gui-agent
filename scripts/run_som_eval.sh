#!/bin/bash
# Step 4: evaluate SoM configs A/B/C/D on ac_low + ac_high (4-GPU sharded), then merge + summary.
#   A base        : no checkpoint
#   B bank12      : experiments/som/bank12/checkpoint
#   C lora        : experiments/som/lora/checkpoint
#   D bank12_lora : experiments/som/bank12_lora/checkpoint
# Each (config, split) is sharded across GPU 0-3. Configs run sequentially to share the 4 GPUs.
set -u
ROOT=/gfs/space/private/xb/gui/gui-agent
PY=/gfs/space/private/xb/miniconda3/envs/tokmem_env/bin/python
SOM=$ROOT/experiments/som
cd "$ROOT/scripts"

run_cfg() {   # $1=mode  $2=out_tag  $3=ckpt(optional)
  local mode="$1" tag="$2" ckpt="${3:-}"
  for SP in ac_low ac_high; do
    echo "=== eval [$tag] $SP 4-shard ($(date)) ==="
    for i in 0 1 2 3; do
      CUDA_VISIBLE_DEVICES=$i $PY som_eval.py --mode "$mode" ${ckpt:+--checkpoint "$ckpt"} \
        --split "$SP" --out-tag "$tag" --shard $i --num-shards 4 --max-new-tokens 64 \
        > "$SOM/eval_${tag}_${SP}_sh$i.log" 2>&1 &
    done
    wait
    $PY som_eval.py --merge --split "$SP" --num-shards 4 --out-tag "$tag"
  done
}

run_cfg base        som_A_base
run_cfg bank12      som_B_bank12      "$SOM/bank12/checkpoint"
run_cfg lora        som_C_lora        "$SOM/lora/checkpoint"
run_cfg bank12_lora som_D_bank12_lora "$SOM/bank12_lora/checkpoint"

echo "=== [SOM EVAL DONE] 2x2 main table ($(date)) ==="
$PY - <<'PY'
import json, pathlib
base=pathlib.Path("/gfs/space/private/xb/gui/gui-agent/experiments")
rows=[("A base","som_A_base"),("B bank-12","som_B_bank12"),
      ("C LoRA","som_C_lora"),("D bank-12+LoRA","som_D_bank12_lora")]
print(f"{'config':16s} {'LL Step-SR':>11s} {'LL clean':>9s} {'HL Step-SR':>11s} {'HL clean':>9s} {'LL sel|type':>11s}")
for name,tag in rows:
    def g(sp):
        p=base/tag/"eval"/f"{sp}_metrics.json"
        return json.load(open(p)) if p.exists() else {}
    lo,hi=g("ac_low"),g("ac_high")
    print(f"{name:16s} {lo.get('Step_SR','-'):>11} {lo.get('clean_Step_SR','-'):>9} "
          f"{hi.get('Step_SR','-'):>11} {hi.get('clean_Step_SR','-'):>9} {lo.get('sel_acc_given_type','-'):>11}")
print("\n参考 coord baseline: bank-12 LL 74.03 / HL 48.08 ; LoRA LL 78.20 / HL 56.97")
PY
