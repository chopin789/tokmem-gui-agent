"""
OpenAI-compatible FastAPI inference server for Android World evaluation.

Exposes POST /v1/chat/completions matching OS-Genesis Gpt4Wrapper schema:
  - messages[0].content is a list of {"type": "text", "text": ...}
    and {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}.
  - Returns {"choices": [{"message": {"role": "assistant", "content": str}, ...}], ...}.

Single-process, single-GPU, request-serial. Mem tokens are emitted naturally
(no stripping). Qwen3-VL-4B class is hard-coded since all our checkpoints are
Qwen3-VL-4B variants.
"""

import argparse
import base64
import io
import logging
import re
import time
import uuid
from typing import Any, Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("aw_server")


DATA_URI_RE = re.compile(r"^data:image/[a-zA-Z]+;base64,(.+)$", re.DOTALL)


# ── Request / response schemas (loose; only fields we need) ──────────
class ChatCompletionRequest(BaseModel):
    model: Optional[str] = None
    messages: list[dict]
    temperature: Optional[float] = 0.0
    max_tokens: Optional[int] = None
    stop: Optional[list[str]] = None


class _State:
    model = None
    processor = None
    device = "cuda:0"
    max_new_tokens = 512
    served_model_name = ""


# ── Helpers ───────────────────────────────────────────────────────────
def _decode_data_uri_to_pil(data_uri: str) -> Image.Image:
    m = DATA_URI_RE.match(data_uri)
    if not m:
        raise HTTPException(status_code=400,
                            detail="image_url.url must be a data:image/...;base64,... URI")
    raw = base64.b64decode(m.group(1))
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _flatten_messages(messages: list[dict]) -> tuple[str, list[Image.Image]]:
    """Concatenate all text parts and collect all base64 images, in order."""
    text_parts: list[str] = []
    images: list[Image.Image] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            text_parts.append(content)
            continue
        if not isinstance(content, list):
            continue
        for part in content:
            ptype = part.get("type")
            if ptype == "text":
                text_parts.append(part.get("text", ""))
            elif ptype == "image_url":
                url = part.get("image_url", {}).get("url", "")
                images.append(_decode_data_uri_to_pil(url))
    return "\n".join(t for t in text_parts if t), images


def _truncate_at_stops(text: str, stops: Optional[list[str]]) -> str:
    if not stops:
        return text
    cut = len(text)
    for s in stops:
        if not s:
            continue
        i = text.find(s)
        if i != -1 and i < cut:
            cut = i
    return text[:cut]


# ── Inference pipeline (mirrors src/eval/inference.py:255-308) ────────
@torch.inference_mode()
def _run_generation(prompt: str, images: list[Image.Image],
                    max_new_tokens: int, stops: Optional[list[str]]) -> str:
    proc = _State.processor
    model = _State.model
    device = _State.device

    image_content: list[dict] = [{"type": "image", "image": img} for img in images]
    qwen_messages = [{
        "role": "user",
        "content": image_content + [{"type": "text", "text": prompt}],
    }]

    text = proc.apply_chat_template(
        qwen_messages, tokenize=False, add_generation_prompt=True,
    )
    image_inputs, video_inputs = process_vision_info(qwen_messages)
    inputs = proc(
        text=[text], images=image_inputs, videos=video_inputs,
        padding=True, return_tensors="pt",
    )
    inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype=torch.bfloat16)

    prompt_len = inputs["input_ids"].shape[1]
    pad_id = proc.tokenizer.pad_token_id or 151643

    gen = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        num_beams=1,
        pad_token_id=pad_id,
    )
    trimmed = gen[0, prompt_len:]
    text_out = proc.tokenizer.decode(
        trimmed, skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    text_out = text_out.replace("<|im_end|>", "").rstrip()
    text_out = _truncate_at_stops(text_out, stops)
    return text_out


# ── FastAPI app ───────────────────────────────────────────────────────
app = FastAPI()


@app.get("/health")
def health():
    return {"status": "ok", "model": _State.served_model_name,
            "device": _State.device}


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [{
            "id": _State.served_model_name,
            "object": "model",
            "owned_by": "local",
        }],
    }


@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionRequest):
    t0 = time.time()
    prompt, images = _flatten_messages(req.messages)
    max_new = req.max_tokens if req.max_tokens is not None else _State.max_new_tokens

    log.info(f"REQ prompt_len={len(prompt)} chars, images={len(images)}, "
             f"max_tokens={max_new}, stop={req.stop!r}")

    try:
        out_text = _run_generation(prompt, images, max_new_tokens=max_new,
                                   stops=req.stop)
    except torch.cuda.OutOfMemoryError as e:
        torch.cuda.empty_cache()
        raise HTTPException(status_code=500, detail=f"CUDA OOM: {e}")
    except Exception as e:
        log.exception("generation failed")
        raise HTTPException(status_code=500, detail=str(e))

    dt = time.time() - t0
    preview = out_text[:100].replace("\n", "\\n")
    log.info(f"RES dt={dt:.2f}s, out_len={len(out_text)} chars, "
             f"preview={preview!r}")

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(t0),
        "model": _State.served_model_name,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": out_text},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": -1,
            "completion_tokens": -1,
            "total_tokens": -1,
        },
    }


# ── Entrypoint ────────────────────────────────────────────────────────
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True,
                   help="HF checkpoint dir (Qwen3-VL-4B family)")
    p.add_argument("--port", type=int, default=8008)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--max-pixels", type=int, default=1024 * 1024)
    p.add_argument("--served-model-name", default=None,
                   help="value reported in /v1/models; defaults to checkpoint basename")
    args = p.parse_args()

    dev_idx = torch.device(args.device).index or 0
    torch.cuda.set_device(dev_idx)

    log.info(f"Loading processor: {args.checkpoint} (max_pixels={args.max_pixels})")
    _State.processor = AutoProcessor.from_pretrained(
        args.checkpoint, max_pixels=args.max_pixels,
    )

    log.info(f"Loading model: {args.checkpoint} → {args.device} (bf16)")
    t0 = time.time()
    _State.model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.checkpoint, torch_dtype=torch.bfloat16,
    ).to(args.device).eval()
    log.info(f"Model loaded in {time.time() - t0:.1f}s "
             f"(class={type(_State.model).__name__}, "
             f"family={_State.model.config.model_type})")

    _State.device = args.device
    _State.max_new_tokens = args.max_new_tokens
    _State.served_model_name = (
        args.served_model_name or args.checkpoint.rstrip("/").split("/")[-1]
    )

    log.info(f"Listening on 0.0.0.0:{args.port}, "
             f"served_model_name={_State.served_model_name!r}")
    uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
