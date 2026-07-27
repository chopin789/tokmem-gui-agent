#!/bin/bash
# Wait for LoRA-coord retrain to finish (loss_curve has 3 epochs), then eval on the clean subset
# (3-shard GPU 0,1,2) and print the FULL coord-vs-SoM clean-subset table.
set -u
ROOT=/gfs/space/private/xb/gui/gui-agent
PY=/gfs/space/private/xb/miniconda3/envs/tokmem_env/bin/python
SOM=$ROOT/experiments/som
LC=$ROOT/experiments/lora_coord/checkpoint
cd "$ROOT/scripts"

echo "=== waiting for LoRA-coord training (3 epochs) ==="
while true; do
  ep=$($PY -c "import json;print(max((p.get('epoch',0) for p in json.load(open('$LC/loss_curve.json'))),default=0))" 2>/dev/null || echo 0)
  [ "$ep" = "3" ] && [ -f "$LC/lora_adapter.pt" ] && break
  sleep 120
done
echo "=== LoRA-coord trained (epoch 3). Eval on clean subset ($(date)) ==="
for SP in ac_low ac_high; do
  for s in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$s $PY coord_eval_clean.py --mode lora --checkpoint "$LC" \
      --split "$SP" --out-tag coord_lora --shard $s --num-shards 3 --max-new-tokens 64 \
      > "$SOM/eval_coord_lora_${SP}_sh$s.log" 2>&1 &
  done
  wait
  $PY coord_eval_clean.py --merge --split "$SP" --num-shards 3 --out-tag coord_lora
done

echo "=== [FULL CLEAN-SUBSET TABLE] ($(date)) ==="
$PY - <<'PY'
import json,pathlib,sys
sys.path.insert(0,"/gfs/space/private/xb/gui/gui-agent/scripts"); import clean_subset as cs
E=pathlib.Path("/gfs/space/private/xb/gui/gui-agent/experiments")
def cd(tag,sp):
    p=E/tag/"eval"/f"{sp}_metrics.json"; return json.load(open(p)) if p.exists() else {}
rows=[("base","coord_base","som_A_base"),("bank-12","coord_bank12","som_B_bank12"),
      ("LoRA","coord_lora","som_C_lora"),("bank-12+LoRA","-","som_D_bank12_lora")]
print(f"{'方法':14s}{'coordLL':>9}{'SoM LL':>8}{'coordHL':>9}{'SoM HL':>8}")
for name,ct,st in rows:
    cl=cd(ct,"ac_low") if ct!="-" else {}; ch=cd(ct,"ac_high") if ct!="-" else {}
    sl=cs.score_som(st,"ac_low"); sh=cs.score_som(st,"ac_high")
    print(f"{name:14s}{cl.get('Step_SR','—'):>9}{sl['Step_SR']:>8}{ch.get('Step_SR','—'):>9}{sh['Step_SR']:>8}")
PY
