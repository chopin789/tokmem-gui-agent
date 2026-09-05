#!/usr/bin/env python3
"""Append legal zero-parameter GUI primitives to a generated VERA bank.

The candidates are fixed from the action grammar, not selected from labels.
Labels are used only to build training/evaluation outcomes in the same way as
the generated candidate cache.  A shared ten-candidate mobile grammar is used
for AndroidControl and GUI-Odyssey so a frozen verifier can transfer between
them without changing its candidate schema.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

try:
    from build_controller_descriptors import scalar_action_features
except ModuleNotFoundError:  # Supports import as scripts.build_vera_grammar_closure_bank.
    from scripts.build_controller_descriptors import scalar_action_features


@dataclass(frozen=True)
class GrammarCandidate:
    name: str
    action: dict[str, Any]

    @property
    def proposal(self) -> str:
        return "action: " + json.dumps(self.action, ensure_ascii=False, sort_keys=True)


GRAMMAR_CANDIDATES = (
    GrammarCandidate("G_HOME", {"action_type": "press_home"}),
    GrammarCandidate("G_RECENT", {"action_type": "press_recent"}),
    GrammarCandidate("G_BACK", {"action_type": "navigate_back"}),
    GrammarCandidate("G_COMPLETE", {"action_type": "complete"}),
    GrammarCandidate("G_INCOMPLETE", {"action_type": "incomplete"}),
    GrammarCandidate("G_WAIT", {"action_type": "wait"}),
    GrammarCandidate("G_SCROLL_UP", {"action_type": "scroll", "direction": "up"}),
    GrammarCandidate("G_SCROLL_DOWN", {"action_type": "scroll", "direction": "down"}),
    GrammarCandidate("G_SCROLL_LEFT", {"action_type": "scroll", "direction": "left"}),
    GrammarCandidate("G_SCROLL_RIGHT", {"action_type": "scroll", "direction": "right"}),
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open() if line.strip()]


def normalized_layout(layout: dict[str, list[int]], width: int) -> dict[str, list[int]]:
    output = {key: list(map(int, value)) for key, value in layout.items()}
    ui_stop = output["ui_geometry"][1]
    output.setdefault("disagreement", [ui_stop, ui_stop + 8])
    output.setdefault("source_identity", [ui_stop + 8, width])
    if output["source_identity"][1] != width:
        raise ValueError("source identity does not terminate at candidate width")
    return output


def odyssey_candidate_success(candidate: GrammarCandidate, gold: str) -> bool:
    action_type = str(candidate.action["action_type"])
    if action_type == "press_home":
        expected = "PRESS_HOME"
    elif action_type == "press_recent":
        expected = "PRESS_RECENT"
    elif action_type == "navigate_back":
        expected = "PRESS_BACK"
    elif action_type == "complete":
        expected = "COMPLETE"
    elif action_type == "incomplete":
        expected = "IMPOSSIBLE"
    elif action_type == "wait":
        expected = "WAIT"
    elif action_type == "scroll":
        # Android-Control directions describe content movement; Odyssey labels
        # encode the opposite finger gesture.
        gesture = {
            "down": "UP",
            "up": "DOWN",
            "left": "RIGHT",
            "right": "LEFT",
        }[str(candidate.action["direction"])]
        expected = f"SCROLL: {gesture}"
    else:  # pragma: no cover - frozen grammar is exhaustive.
        raise ValueError(action_type)
    return str(gold).strip() == expected


def ac_candidate_success(candidate: GrammarCandidate, gold: dict[str, Any]) -> bool:
    action_type = str(candidate.action["action_type"])
    gold_type = str(gold.get("action_type", ""))
    if action_type == "press_home":
        return gold_type in {"home", "press_home", "system"}
    if action_type == "press_recent":
        return gold_type in {"recent", "press_recent", "appselect"}
    if action_type == "incomplete":
        return gold_type in {"incomplete", "stop"}
    if action_type == "scroll":
        return gold_type == "scroll" and str(gold.get("direction", "")) == str(
            candidate.action["direction"]
        )
    return gold_type == action_type


def feature_action(candidate: GrammarCandidate) -> dict[str, Any]:
    action = dict(candidate.action)
    if action["action_type"] in {"press_home", "press_recent"}:
        action["action_type"] = "system"
    elif action["action_type"] == "incomplete":
        action["action_type"] = "stop"
    return action


def encode_grammar(model_name: str, device: str) -> torch.Tensor:
    from transformers import AutoProcessor, CLIPModel

    processor = AutoProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name, use_safetensors=True).to(device)
    model.eval().requires_grad_(False)
    inputs = processor(
        text=[candidate.proposal for candidate in GRAMMAR_CANDIDATES],
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.no_grad():
        text_output = model.text_model(**inputs)
        embeddings = model.text_projection(text_output.pooler_output)
    return F.normalize(embeddings.float(), dim=-1).cpu()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--benchmark", choices=("odyssey", "android-control"), required=True)
    parser.add_argument("--label-source", type=Path, action="append", required=True)
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    bank = torch.load(args.bank, map_location="cpu", weights_only=False)
    state_ids = list(map(str, bank["state_ids"]))
    rows = [row for path in args.label_source for row in read_jsonl(path)]
    if len(rows) != len(state_ids):
        raise ValueError("label sources do not cover the bank")

    if args.benchmark == "odyssey":
        row_ids = [str(row["id"]) for row in rows]
        gold = [str(row["odyssey"]["gold_action"]) for row in rows]
        success = lambda candidate, value: odyssey_candidate_success(candidate, value)
    else:
        row_ids = [str(row["state_id"]) for row in rows]
        gold = [row["atomic"]["0"]["details"]["gold_action"] for row in rows]
        success = lambda candidate, value: ac_candidate_success(candidate, value)
    if row_ids != state_ids:
        raise ValueError("label source IDs do not align exactly with bank state IDs")

    context = bank["state_context"].float()
    existing = bank["candidate_features"].float()
    states = len(context)
    primitives = len(GRAMMAR_CANDIDATES)
    layout = normalized_layout(bank["feature_layout"], existing.shape[-1])
    instruction = context[:, :512]
    image = context[:, 512:1024]
    proposal = encode_grammar(args.clip_model, args.device)
    proposal = proposal.unsqueeze(0).expand(states, -1, -1)

    action_vocabulary = list(bank["action_type_vocabulary"])
    action_features = torch.stack(
        [
            scalar_action_features(feature_action(candidate), action_vocabulary)
            for candidate in GRAMMAR_CANDIDATES
        ]
    ).unsqueeze(0).expand(states, -1, -1)
    ui_width = layout["ui_geometry"][1] - layout["ui_geometry"][0]
    if ui_width != 16:
        raise ValueError("grammar closure expects the registered 16-D UI geometry")
    ui = torch.zeros(states, primitives, ui_width)
    old_ui = existing[:, 0, layout["ui_geometry"][0] : layout["ui_geometry"][1]]
    ui[:, :, 0] = old_ui[:, 0:1]
    ui[:, :, 2] = old_ui[:, 2:3]
    ui[:, :, 3:7] = 2.0**0.5
    disagreement = torch.zeros(states, primitives, 8)
    source_identity = torch.zeros(states, primitives, 8)
    primitive_identity = torch.eye(primitives).unsqueeze(0).expand(states, -1, -1)
    grammar_features = torch.cat(
        [
            proposal,
            proposal * instruction[:, None, :],
            proposal * image[:, None, :],
            action_features,
            ui,
            disagreement,
            source_identity,
            primitive_identity,
        ],
        dim=-1,
    )
    existing_padded = F.pad(existing, (0, primitives))
    candidate_features = torch.cat([existing_padded, grammar_features], dim=1)
    grammar_outcomes = torch.tensor(
        [
            [float(success(candidate, target)) for candidate in GRAMMAR_CANDIDATES]
            for target in gold
        ],
        dtype=torch.float32,
    )
    outcomes = torch.cat([bank["outcomes"].float(), grammar_outcomes], dim=1)

    output_layout = dict(layout)
    output_layout["primitive_identity"] = [existing.shape[-1], candidate_features.shape[-1]]
    artifact = dict(bank)
    artifact.update(
        {
            "schema_version": "vera-grammar-closure-bank-v1",
            "candidate_names": list(bank["candidate_names"])
            + [candidate.name for candidate in GRAMMAR_CANDIDATES],
            "candidate_features": candidate_features.half(),
            "outcomes": outcomes,
            "feature_layout": output_layout,
            "grammar_candidates": [
                {"name": candidate.name, "action": candidate.action}
                for candidate in GRAMMAR_CANDIDATES
            ],
            "provenance": {
                "base_bank": str(args.bank.resolve()),
                "benchmark": args.benchmark,
                "label_sources": [str(path.resolve()) for path in args.label_source],
                "candidate_policy": "fixed legal mobile action grammar; no target-conditioned generation",
                "clip_model": args.clip_model,
            },
        }
    )
    base_oracle = bank["outcomes"].max(dim=1).values
    closure_oracle = outcomes.max(dim=1).values
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, args.output)
    report = {
        "schema_version": artifact["schema_version"],
        "benchmark": args.benchmark,
        "states": states,
        "base_candidates": len(bank["candidate_names"]),
        "grammar_candidates": len(GRAMMAR_CANDIDATES),
        "total_candidates": outcomes.shape[1],
        "grammar_success_counts": grammar_outcomes.sum(dim=0).int().tolist(),
        "base_oracle_success_count": int(base_oracle.sum()),
        "closure_oracle_success_count": int(closure_oracle.sum()),
        "unique_grammar_rescues": int((closure_oracle > base_oracle).sum()),
        "candidate_feature_shape": list(candidate_features.shape),
        "output": str(args.output.resolve()),
    }
    args.output.with_suffix(args.output.suffix + ".manifest.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
