"""
Dump one full training sample's layout: raw JSONL → chat template → tokens,
with mem_token position highlighted.
"""
import json
import sys
from pathlib import Path
from transformers import AutoProcessor

ROOT = Path("/gfs/space/private/xb/gui-agent/workspace/prototypes/android-control-v1")
DEFAULT_JSONL = ROOT / "outputs/preprocessed/train_ac_tokmem.jsonl"
MODEL = "/gfs/space/private/xb/gui-agent/workspace/models/Qwen3-VL-4B-Instruct"

PICK_IDX = 0
JSONL = DEFAULT_JSONL
for i, arg in enumerate(sys.argv):
    if arg == "--idx":
        PICK_IDX = int(sys.argv[i + 1])
    elif arg == "--jsonl":
        JSONL = Path(sys.argv[i + 1])

samples = [json.loads(l) for l in open(JSONL)]
s = samples[PICK_IDX]
print(f"Picked sample idx={PICK_IDX}, id={s['id']}, image={s['image']}")
print(f"raw_uid={s.get('raw_uid')}, conversations[0].from={s['conversations'][0]['from']}")

processor = AutoProcessor.from_pretrained(MODEL)
tokenizer = processor.tokenizer

# Add the 7 mem tokens so we can resolve their IDs for highlighting.
MEM_TOKENS = [
    "<MEM_click>", "<MEM_type>", "<MEM_scroll>", "<MEM_open_app>",
    "<MEM_navigate_back>", "<MEM_long_press>", "<MEM_wait>",
]
_existing = getattr(tokenizer, "additional_special_tokens", None) or []
tokenizer.add_special_tokens(
    {"additional_special_tokens": list(_existing) + MEM_TOKENS}
)
MEM_IDS = {tokenizer.convert_tokens_to_ids(t): t for t in MEM_TOKENS}

human_value = s["conversations"][0]["value"]
gpt_value   = s["conversations"][1]["value"]

# Strip leading <image>\n so we can build a chat-template user turn with
# the image content block separately (matches training-time handling).
if human_value.startswith("<image>\n"):
    user_text = human_value[len("<image>\n"):]
elif human_value.startswith("<image>"):
    user_text = human_value[len("<image>"):].lstrip()
else:
    user_text = human_value

# Build messages WITHOUT the real image bytes — just a placeholder path so
# the chat template works. We only care about the text layout.
user_messages = [
    {"role": "user", "content": [
        {"type": "image", "image": "<IMG_PLACEHOLDER>"},
        {"type": "text",  "text": user_text},
    ]},
]
full_messages = user_messages + [{"role": "assistant", "content": gpt_value}]

prefix_text = processor.apply_chat_template(
    user_messages, tokenize=False, add_generation_prompt=True,
)
full_text = processor.apply_chat_template(
    full_messages, tokenize=False, add_generation_prompt=False,
)

print("\n" + "=" * 76)
print("=== RAW gpt value (what preprocess_tokmem.py writes into JSONL) ===")
print("=" * 76)
print(gpt_value[:400] + ("..." if len(gpt_value) > 400 else ""))

print("\n" + "=" * 76)
print("=== CHAT TEMPLATE (user + assistant turn, no tokenize) ===")
print("=" * 76)
print(full_text)

print("\n" + "=" * 76)
print("=== TOKENIZED layout (prefix = user, masked with -100; rest = assistant)===")
print("=" * 76)
# Tokenize text-only (no image expansion) so the output is readable. For the
# actual training, the processor expands <|image_pad|> into many vision tokens.
prefix_ids = tokenizer(prefix_text, add_special_tokens=False).input_ids
full_ids   = tokenizer(full_text,   add_special_tokens=False).input_ids
assert full_ids[:len(prefix_ids)] == prefix_ids, "prefix mismatch"

print(f"  len(prefix_ids) = {len(prefix_ids)}  ← label=-100 for these")
print(f"  len(full_ids)   = {len(full_ids)}")
print(f"  assistant tokens (trained): {len(full_ids) - len(prefix_ids)}")

# Find mem_token positions in full_ids.
mem_positions = [(i, tid) for i, tid in enumerate(full_ids) if tid in MEM_IDS]
print(f"\n  mem_token positions in full_ids:")
for pos, tid in mem_positions:
    rel = pos - len(prefix_ids)
    print(f"    pos={pos}  token_id={tid}  token={MEM_IDS[tid]!r}"
          f"  (offset from assistant start = {rel})")

# Assistant slice display.
assist_ids = full_ids[len(prefix_ids):]
print(f"\n  First 40 assistant tokens (id — decoded):")
for i, tid in enumerate(assist_ids[:40]):
    marker = "  ← MEM TOKEN" if tid in MEM_IDS else ""
    print(f"    [{i:3d}] {tid:>7}  {tokenizer.decode([tid])!r}{marker}")

# Assistant header decomposition (what surrounds the mem token).
print(f"\n  Assistant header neighborhood (±5 tokens around first mem token):")
if mem_positions:
    p = mem_positions[0][0]
    lo = max(0, p - 5)
    hi = min(len(full_ids), p + 6)
    for i in range(lo, hi):
        tid = full_ids[i]
        marker = "  ← MEM TOKEN" if tid in MEM_IDS else ""
        phase = "user" if i < len(prefix_ids) else "assistant"
        print(f"    [{i:4d}] ({phase})  {tid:>7}  {tokenizer.decode([tid])!r}{marker}")
