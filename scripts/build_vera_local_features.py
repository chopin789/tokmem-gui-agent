#!/usr/bin/env python3
"""Encode candidate-centred, multi-scale screenshot crops for VERA.

The resulting artifact contains inference-time features only.  Candidate
coordinates come from policy drafts, while screenshots and instructions come
from the benchmark inputs.  Gold actions and evaluation outcomes are never
read by this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw


SOURCE_NAMES = ("0", "P", "E")


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def candidate_coordinate(candidate: dict) -> tuple[float, float] | None:
    action = candidate.get("details", {}).get("predicted_action")
    if not isinstance(action, dict):
        return None
    x, y = action.get("x"), action.get("y")
    if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
        return None
    return float(x), float(y)


def centred_crop(
    image: Image.Image,
    coordinate: tuple[float, float],
    scale: float,
    *,
    coordinate_width: float,
    coordinate_height: float,
) -> Image.Image:
    """Crop around an action coordinate and mark the exact proposed point."""

    x = coordinate[0] * image.width / coordinate_width
    y = coordinate[1] * image.height / coordinate_height
    side = max(32.0, image.width * scale)
    crop = image.crop((x - side / 2, y - side / 2, x + side / 2, y + side / 2)).convert("RGB")
    draw = ImageDraw.Draw(crop)
    centre = crop.width / 2
    radius = max(4, round(crop.width * 0.035))
    width = max(2, round(crop.width * 0.006))
    colour = (255, 40, 40)
    draw.ellipse(
        (centre - radius, centre - radius, centre + radius, centre + radius),
        outline=colour,
        width=width,
    )
    draw.line((centre - radius, centre, centre + radius, centre), fill=colour, width=width)
    draw.line((centre, centre - radius, centre, centre + radius), fill=colour, width=width)
    return crop


def encode_batch(model, processor, images: list[Image.Image], device: str) -> torch.Tensor:
    inputs = processor(images=images, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device)
    with torch.no_grad():
        features = model.get_image_features(pixel_values=pixel_values)
    if not isinstance(features, torch.Tensor):
        features = features.pooler_output
    return F.normalize(features.float(), dim=-1).cpu()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--descriptors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--scales", type=float, nargs="+", default=(0.22, 0.60))
    parser.add_argument("--coordinate-width", type=float, default=1080.0)
    parser.add_argument("--coordinate-height", type=float, default=2400.0)
    args = parser.parse_args()

    from transformers import AutoProcessor, CLIPModel

    descriptor_artifact = torch.load(args.descriptors, map_location="cpu", weights_only=False)
    provenance = descriptor_artifact["provenance"]
    cache_path = Path(provenance["cache"])
    dataset_path = Path(provenance["dataset"])
    cache = read_jsonl(cache_path)
    dataset = read_jsonl(dataset_path)
    cache_by_id = {str(row["state_id"]): row for row in cache}
    dataset_by_id = {str(row["id"]): row for row in dataset}
    state_ids = [str(item) for item in descriptor_artifact["state_ids"]]
    if any(state_id not in cache_by_id or state_id not in dataset_by_id for state_id in state_ids):
        raise ValueError("descriptor states are not covered by cache and dataset")

    image_root = args.image_root or dataset_path.parent.parent
    image_paths = [image_root / dataset_by_id[state_id]["image"] for state_id in state_ids]
    missing = [str(path) for path in image_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing[:5])

    model_name = provenance["clip_model"]
    processor = AutoProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name, use_safetensors=True).to(args.device)
    model.eval().requires_grad_(False)
    embedding_dimension = int(model.config.projection_dim)
    embeddings = torch.zeros(
        len(state_ids), len(SOURCE_NAMES), len(args.scales), embedding_dimension,
        dtype=torch.float32,
    )
    coordinate_valid = torch.zeros(len(state_ids), len(SOURCE_NAMES), dtype=torch.bool)

    pending_images: list[Image.Image] = []
    pending_indices: list[tuple[int, int, int]] = []

    def flush() -> None:
        if not pending_images:
            return
        encoded = encode_batch(model, processor, pending_images, args.device)
        for row, (state_index, source_index, scale_index) in zip(encoded, pending_indices):
            embeddings[state_index, source_index, scale_index] = row
        pending_images.clear()
        pending_indices.clear()

    for state_index, (state_id, image_path) in enumerate(zip(state_ids, image_paths)):
        with Image.open(image_path) as loaded:
            screenshot = loaded.convert("RGB")
        row = cache_by_id[state_id]
        for source_index, source in enumerate(SOURCE_NAMES):
            coordinate = candidate_coordinate(row["atomic"][source])
            if coordinate is None:
                continue
            coordinate_valid[state_index, source_index] = True
            for scale_index, scale in enumerate(args.scales):
                pending_images.append(
                    centred_crop(
                        screenshot,
                        coordinate,
                        scale,
                        coordinate_width=args.coordinate_width,
                        coordinate_height=args.coordinate_height,
                    )
                )
                pending_indices.append((state_index, source_index, scale_index))
                if len(pending_images) >= args.batch_size:
                    flush()
        if (state_index + 1) % 200 == 0:
            print(json.dumps({"states": state_index + 1, "total": len(state_ids)}), flush=True)
    flush()

    artifact = {
        "schema_version": "vera-local-features-v1",
        "state_ids": state_ids,
        "source_names": SOURCE_NAMES,
        "scales": list(args.scales),
        "crop_embeddings": embeddings.half(),
        "coordinate_valid": coordinate_valid,
        "provenance": {
            "descriptors": str(args.descriptors.resolve()),
            "descriptors_sha256": sha256(args.descriptors),
            "cache": str(cache_path.resolve()),
            "cache_sha256": sha256(cache_path),
            "dataset": str(dataset_path.resolve()),
            "dataset_sha256": sha256(dataset_path),
            "image_root": str(image_root.resolve()),
            "clip_model": model_name,
            "coordinate_frame": [args.coordinate_width, args.coordinate_height],
            "marker": "red ring and cross at proposed coordinate",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, args.output)
    report = {
        "schema_version": artifact["schema_version"],
        "states": len(state_ids),
        "shape": list(embeddings.shape),
        "valid_coordinates": {
            source: int(coordinate_valid[:, index].sum())
            for index, source in enumerate(SOURCE_NAMES)
        },
        "scales": list(args.scales),
        "output": str(args.output.resolve()),
        "output_sha256": sha256(args.output),
    }
    args.output.with_suffix(args.output.suffix + ".manifest.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
