"""Qwen3-VL trajectory encoder for the reused CoMEM episodic source.

The backbone is frozen in the first CUMA gate. A trajectory is rendered as
interleaved screenshots and executed actions, encoded by the policy backbone,
and compressed to eight latent tokens by the Q-Former. Three retrieved
trajectories therefore form the 24-token E source.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import torch
from torch import Tensor, nn

from .qformer import QFormer


def trajectory_messages(
    trajectory: dict[str, Any], image_dir: str | Path | None
) -> list[dict[str, Any]]:
    """Render one preserved trajectory in Qwen3-VL chat-message format."""

    image_dir = Path(image_dir) if image_dir is not None else None
    task = str(trajectory.get("task_description", "")).strip()
    steps = trajectory.get("steps")
    if not task or not isinstance(steps, list) or not steps:
        raise ValueError("trajectory needs a task_description and at least one step")

    content: list[dict[str, Any]] = [
        {"type": "text", "text": f"Task: {task}\nDemonstration trajectory:"}
    ]
    for index, step in enumerate(steps, start=1):
        if (
            not isinstance(step, dict)
            or not step.get("action")
            or (image_dir is not None and not step.get("image"))
        ):
            raise ValueError(f"malformed trajectory step {index}")
        if image_dir is not None:
            image_path = image_dir / Path(str(step["image"])).name
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            content.append({"type": "image", "image": str(image_path)})
        content.append({"type": "text", "text": f"Step {index}: {step['action']}"})
    return [{"role": "user", "content": content}]


def prepare_trajectory_inputs(
    processor: Any, trajectory: dict[str, Any], image_dir: str | Path
) -> dict[str, Tensor]:
    """Build processor-compatible tensors for one interleaved trajectory."""

    from qwen_vl_utils import process_vision_info

    messages = trajectory_messages(trajectory, image_dir)
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    image_inputs, video_inputs = process_vision_info(messages, image_patch_size=16)
    return dict(
        processor(
            text=[text],
            images=image_inputs or None,
            videos=video_inputs or None,
            padding=True,
            return_tensors="pt",
        )
    )


class EpisodicTrajectoryEncoder(nn.Module):
    """Compress Qwen3-VL trajectory states into fixed episodic tokens."""

    def __init__(
        self,
        backbone: nn.Module,
        qformer: QFormer | None = None,
        *,
        freeze_backbone: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.qformer = qformer or QFormer()
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            self.backbone.requires_grad_(False)

    @property
    def device(self) -> torch.device:
        return next(self.backbone.parameters()).device

    def encode_inputs(self, inputs: dict[str, Tensor]) -> Tensor:
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        context = torch.no_grad() if self.freeze_backbone else torch.enable_grad()
        with context:
            outputs = self.backbone.model(**inputs, use_cache=False, return_dict=True)
            hidden_states = outputs.last_hidden_state
        qformer_dtype = next(self.qformer.parameters()).dtype
        qformer_device = next(self.qformer.parameters()).device
        hidden_states = hidden_states.to(device=qformer_device, dtype=qformer_dtype)
        mask = inputs.get("attention_mask")
        if mask is not None:
            mask = mask.to(qformer_device).bool()
        return self.qformer(hidden_states, mask=mask)

    def encode_trajectory(
        self,
        processor: Any,
        trajectory: dict[str, Any],
        image_dir: str | Path,
    ) -> Tensor:
        return self.encode_inputs(prepare_trajectory_inputs(processor, trajectory, image_dir))

    def encode_retrieved(
        self,
        processor: Any,
        trajectories: Iterable[dict[str, Any]],
        image_dir: str | Path,
    ) -> Tensor:
        """Return `[1, K*8, D]` tokens for K retrieved trajectories."""

        encoded = [
            self.encode_trajectory(processor, trajectory, image_dir)
            for trajectory in trajectories
        ]
        if not encoded:
            raise ValueError("at least one trajectory is required")
        return torch.cat(encoded, dim=1)
