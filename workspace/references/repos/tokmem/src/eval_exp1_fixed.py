"""
Re-evaluate Exp1 using the new checkpoint trained on fixed (shuffled) data.
"""
import os, json, torch
from data_preprocessing import load_multimodal_mind2web, build_procedure_map, prepare_single_step_samples
from model import TokMemGUIModel
from dataset import create_dataloaders
from evaluation import evaluate_generation

output_dir = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/exp1_atomic"
data_dir   = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/data/multimodal_mind2web"
model_name = "/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b"

# Find newest best checkpoint (fixed-data one)
import glob
ckpt_files = sorted(glob.glob(os.path.join(output_dir, "checkpoints", "memory_bank_best_*.pt")))
best_ckpt = ckpt_files[-1]
print(f"Using checkpoint: {best_ckpt}")

with open(os.path.join(output_dir, "procedure_map.json")) as f:
    procedure_map = json.load(f)
procedure_tokens = sorted(procedure_map.keys())

model = TokMemGUIModel(model_name=model_name, procedure_tokens=procedure_tokens,
                       device="cuda", dtype=torch.bfloat16)
model.load_memory_bank(best_ckpt)
model.eval()

print("Loading test_task...")
test_data = load_multimodal_mind2web(data_dir, split="test_task")
test_samples = prepare_single_step_samples(
    test_data, procedure_map, k_candidates=20, validate_screenshots=True)
print(f"test_task samples: {len(test_samples)}")

_, _, test_loader = create_dataloaders(
    model, model.processor, test_samples=test_samples, eval_batch_size=8, max_length=2048)

results = evaluate_generation(model, test_loader, max_new_tokens=128)
results["checkpoint"] = best_ckpt

with open(os.path.join(output_dir, "eval_test_task.json"), "w") as f:
    json.dump(results, f, indent=2)
print("Done. Results saved.")
