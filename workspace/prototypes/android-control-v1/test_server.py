"""
Smoke test for aw_server.py.

Sends an OpenAI-style /v1/chat/completions request with one randomly-generated
1080x2400 RGB image (matching AC screenshot resolution) and a short text prompt.

Usage:
    python test_server.py --port 8008
    python test_server.py --port 8008 --no-image       # text-only
    python test_server.py --port 8008 --image some.png # use a real screenshot
"""

import argparse
import base64
import io
import json
import time

import numpy as np
import requests
from PIL import Image


def make_random_image(w: int = 1080, h: int = 2400) -> Image.Image:
    arr = np.random.randint(0, 255, size=(h, w, 3), dtype=np.uint8)
    return Image.fromarray(arr)


def pil_to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8008)
    p.add_argument("--image", default=None,
                   help="path to a real PNG/JPEG; otherwise random 1080x2400")
    p.add_argument("--no-image", action="store_true")
    p.add_argument("--prompt",
                   default="Describe the screen in one sentence. "
                           "Then output JSON: {\"action_type\": \"wait\"}")
    p.add_argument("--max-tokens", type=int, default=128)
    args = p.parse_args()

    base_url = f"http://{args.host}:{args.port}"

    print(f"GET  {base_url}/health")
    try:
        h = requests.get(f"{base_url}/health", timeout=10).json()
        print(f"     {h}")
    except Exception as e:
        print(f"     health check failed: {e}")
        return

    print(f"GET  {base_url}/v1/models")
    try:
        m = requests.get(f"{base_url}/v1/models", timeout=10).json()
        print(f"     {m}")
    except Exception as e:
        print(f"     /v1/models failed: {e}")

    content: list[dict] = [{"type": "text", "text": args.prompt}]
    if not args.no_image:
        if args.image:
            img = Image.open(args.image).convert("RGB")
            print(f"image: loaded {args.image}, size={img.size}")
        else:
            img = make_random_image()
            print(f"image: random {img.size}")
        content.append({
            "type": "image_url",
            "image_url": {"url": pil_to_data_uri(img)},
        })

    payload = {
        "model": "test",
        "temperature": 0.0,
        "max_tokens": args.max_tokens,
        "messages": [{"role": "user", "content": content}],
        "stop": ["<|im_end|>", "<|endoftext|>"],
    }

    print(f"POST {base_url}/v1/chat/completions  "
          f"(prompt_chars={len(args.prompt)}, images={1 - int(args.no_image)})")
    t0 = time.time()
    r = requests.post(f"{base_url}/v1/chat/completions", json=payload, timeout=600)
    dt = time.time() - t0
    print(f"     status={r.status_code}, dt={dt:.2f}s")

    try:
        body = r.json()
    except Exception:
        print("     body (non-JSON):"); print(r.text); return

    if r.status_code != 200:
        print("     error body:"); print(json.dumps(body, indent=2, ensure_ascii=False))
        return

    out = body["choices"][0]["message"]["content"]
    print(f"     content (len={len(out)}):")
    print("---")
    print(out)
    print("---")


if __name__ == "__main__":
    main()
