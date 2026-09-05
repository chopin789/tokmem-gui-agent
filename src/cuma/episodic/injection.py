"""DeepStack-aware injection of episodic tokens into Qwen3-VL.

This module makes E a single, testable object shared by training and inference:
the memory is prepended before the language model, while visual masks and
DeepStack features remain aligned to the original screenshot positions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class PreparedPolicyInput:
    inputs_embeds: Tensor
    attention_mask: Tensor
    position_ids: Tensor
    visual_pos_masks: Tensor | None
    deepstack_visual_embeds: list[Tensor] | None
    prefix_length: int = 0


def repeat_prepared_policy_input(
    prepared: PreparedPolicyInput, repeats: int
) -> PreparedPolicyInput:
    """Repeat one prepared multimodal state for parallel counterfactual decoding."""

    if repeats < 1 or prepared.inputs_embeds.shape[0] != 1:
        raise ValueError("repeat_prepared_policy_input requires batch 1 and repeats >= 1")
    visual_masks = (
        prepared.visual_pos_masks.repeat(repeats, 1)
        if prepared.visual_pos_masks is not None
        else None
    )
    deepstack = (
        [features.repeat(repeats, 1) for features in prepared.deepstack_visual_embeds]
        if prepared.deepstack_visual_embeds is not None
        else None
    )
    return PreparedPolicyInput(
        inputs_embeds=prepared.inputs_embeds.repeat(repeats, 1, 1),
        attention_mask=prepared.attention_mask.repeat(repeats, 1),
        position_ids=prepared.position_ids.repeat(1, repeats, 1),
        visual_pos_masks=visual_masks,
        deepstack_visual_embeds=deepstack,
        prefix_length=prepared.prefix_length,
    )


def prepend_memory(
    prepared: PreparedPolicyInput,
    memory: Tensor,
    *,
    gain: float | Tensor = 1.0,
) -> PreparedPolicyInput:
    """Prepend memory without disturbing Qwen3-VL visual-token alignment."""

    if memory.ndim != 3 or memory.shape[0] != prepared.inputs_embeds.shape[0]:
        raise ValueError("memory must have shape [batch, memory_tokens, hidden]")
    if memory.shape[-1] != prepared.inputs_embeds.shape[-1]:
        raise ValueError("memory and policy hidden dimensions must match")
    batch, memory_length, _ = memory.shape
    device = prepared.inputs_embeds.device
    dtype = prepared.inputs_embeds.dtype
    scaled = memory.to(device=device, dtype=dtype) * torch.as_tensor(
        gain, device=device, dtype=dtype
    )
    attention_prefix = torch.ones(
        batch,
        memory_length,
        device=prepared.attention_mask.device,
        dtype=prepared.attention_mask.dtype,
    )
    rope_axes = prepared.position_ids.shape[0]
    prefix_positions = torch.arange(memory_length, device=device).view(1, 1, -1)
    prefix_positions = prefix_positions.expand(rope_axes, batch, -1)
    shifted_positions = prepared.position_ids + memory_length

    visual_masks = prepared.visual_pos_masks
    if visual_masks is not None:
        visual_prefix = torch.zeros(
            batch, memory_length, device=visual_masks.device, dtype=torch.bool
        )
        visual_masks = torch.cat([visual_prefix, visual_masks], dim=1)

    return PreparedPolicyInput(
        inputs_embeds=torch.cat([scaled, prepared.inputs_embeds], dim=1),
        attention_mask=torch.cat([attention_prefix, prepared.attention_mask], dim=1),
        position_ids=torch.cat([prefix_positions, shifted_positions], dim=-1),
        visual_pos_masks=visual_masks,
        deepstack_visual_embeds=prepared.deepstack_visual_embeds,
        prefix_length=prepared.prefix_length + memory_length,
    )


def prepare_qwen3vl_policy_input(
    model: nn.Module,
    inputs: dict[str, Tensor],
) -> PreparedPolicyInput:
    """Run Qwen3-VL's official visual preparation, stopping before its LM."""

    core = model.model
    input_ids = inputs["input_ids"]
    attention_mask = inputs.get("attention_mask", torch.ones_like(input_ids))
    embeddings = core.get_input_embeddings()(input_ids)
    image_grid = inputs.get("image_grid_thw")
    video_grid = inputs.get("video_grid_thw")
    image_mask = None
    video_mask = None
    deepstack_images = None
    deepstack_videos = None

    if inputs.get("pixel_values") is not None:
        image_outputs = core.get_image_features(
            inputs["pixel_values"], image_grid, return_dict=True
        )
        image_features = torch.cat(image_outputs.pooler_output, dim=0).to(
            embeddings.device, embeddings.dtype
        )
        image_mask, _ = core.get_placeholder_mask(
            input_ids, inputs_embeds=embeddings, image_features=image_features
        )
        embeddings = embeddings.masked_scatter(image_mask, image_features)
        deepstack_images = image_outputs.deepstack_features

    if inputs.get("pixel_values_videos") is not None:
        video_outputs = core.get_video_features(
            inputs["pixel_values_videos"], video_grid, return_dict=True
        )
        video_features = torch.cat(video_outputs.pooler_output, dim=0).to(
            embeddings.device, embeddings.dtype
        )
        _, video_mask = core.get_placeholder_mask(
            input_ids, inputs_embeds=embeddings, video_features=video_features
        )
        embeddings = embeddings.masked_scatter(video_mask, video_features)
        deepstack_videos = video_outputs.deepstack_features

    visual_masks: Tensor | None = None
    deepstack: list[Tensor] | None = None
    if image_mask is not None and video_mask is not None:
        image_mask = image_mask[..., 0]
        video_mask = video_mask[..., 0]
        visual_masks = image_mask | video_mask
        deepstack = []
        image_joint = image_mask[visual_masks]
        video_joint = video_mask[visual_masks]
        assert deepstack_images is not None and deepstack_videos is not None
        for image_features, video_features in zip(deepstack_images, deepstack_videos):
            joint = image_features.new_zeros(visual_masks.sum(), image_features.shape[-1])
            joint[image_joint] = image_features
            joint[video_joint] = video_features
            deepstack.append(joint)
    elif image_mask is not None:
        visual_masks = image_mask[..., 0]
        deepstack = deepstack_images
    elif video_mask is not None:
        visual_masks = video_mask[..., 0]
        deepstack = deepstack_videos

    position_ids = core.compute_3d_position_ids(
        input_ids=input_ids,
        inputs_embeds=embeddings,
        image_grid_thw=image_grid,
        video_grid_thw=video_grid,
        attention_mask=attention_mask,
        mm_token_type_ids=inputs.get("mm_token_type_ids"),
    )
    if position_ids is None:
        sequence = attention_mask.long().cumsum(-1) - 1
        position_ids = sequence.clamp_min(0).unsqueeze(0).expand(3, -1, -1)

    return PreparedPolicyInput(
        inputs_embeds=embeddings,
        attention_mask=attention_mask,
        position_ids=position_ids,
        visual_pos_masks=visual_masks,
        deepstack_visual_embeds=deepstack,
    )


def forward_with_memory(
    model: nn.Module,
    inputs: dict[str, Tensor],
    memory: Tensor,
    *,
    gain: float | Tensor = 1.0,
) -> Tensor:
    """Return logits for the exact memory-augmented policy object."""

    prepared = prepend_memory(prepare_qwen3vl_policy_input(model, inputs), memory, gain=gain)
    outputs = model.model.language_model(
        input_ids=None,
        inputs_embeds=prepared.inputs_embeds,
        attention_mask=prepared.attention_mask,
        position_ids=prepared.position_ids,
        visual_pos_masks=prepared.visual_pos_masks,
        deepstack_visual_embeds=prepared.deepstack_visual_embeds,
        use_cache=False,
        return_dict=True,
    )
    return model.lm_head(outputs.last_hidden_state)


@torch.no_grad()
def greedy_generate_from_prepared_with_memory(
    model: nn.Module,
    prepared: PreparedPolicyInput,
    memory: Tensor,
    *,
    max_new_tokens: int = 128,
    eos_token_id: int | None = None,
    gain: float | Tensor = 1.0,
) -> Tensor:
    """Cache-free greedy decoding from a reusable prepared policy state.

    Reusing the unmodified prepared state lets an offline joint lattice share one
    visual-encoder pass while each gain point remains a distinct executable
    memory intervention.
    """

    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    prepared = prepend_memory(prepared, memory, gain=gain)
    generated: list[Tensor] = []
    finished = torch.zeros(
        prepared.inputs_embeds.shape[0],
        device=prepared.inputs_embeds.device,
        dtype=torch.bool,
    )
    for _ in range(max_new_tokens):
        outputs = model.model.language_model(
            input_ids=None,
            inputs_embeds=prepared.inputs_embeds,
            attention_mask=prepared.attention_mask,
            position_ids=prepared.position_ids,
            visual_pos_masks=prepared.visual_pos_masks,
            deepstack_visual_embeds=prepared.deepstack_visual_embeds,
            use_cache=False,
            return_dict=True,
        )
        next_token = model.lm_head(outputs.last_hidden_state[:, -1:, :]).argmax(dim=-1)
        if eos_token_id is not None:
            next_token = torch.where(
                finished[:, None], torch.full_like(next_token, eos_token_id), next_token
            )
        generated.append(next_token)
        if eos_token_id is not None:
            finished |= next_token[:, 0].eq(eos_token_id)
            if bool(finished.all().item()):
                break

        next_embed = model.model.get_input_embeddings()(next_token)
        next_attention = torch.ones(
            next_token.shape[0],
            1,
            device=prepared.attention_mask.device,
            dtype=prepared.attention_mask.dtype,
        )
        next_position = prepared.position_ids[:, :, -1:] + 1
        visual_masks = prepared.visual_pos_masks
        if visual_masks is not None:
            visual_masks = torch.cat(
                [
                    visual_masks,
                    torch.zeros(
                        next_token.shape[0],
                        1,
                        device=visual_masks.device,
                        dtype=torch.bool,
                    ),
                ],
                dim=1,
            )
        prepared = PreparedPolicyInput(
            inputs_embeds=torch.cat([prepared.inputs_embeds, next_embed], dim=1),
            attention_mask=torch.cat([prepared.attention_mask, next_attention], dim=1),
            position_ids=torch.cat([prepared.position_ids, next_position], dim=-1),
            visual_pos_masks=visual_masks,
            deepstack_visual_embeds=prepared.deepstack_visual_embeds,
            prefix_length=prepared.prefix_length,
        )
    return torch.cat(generated, dim=1)


@torch.no_grad()
def greedy_generate_from_prepared_with_memory_cached(
    model: nn.Module,
    prepared: PreparedPolicyInput,
    memory: Tensor,
    *,
    max_new_tokens: int = 128,
    eos_token_id: int | None = None,
    gain: float | Tensor = 1.0,
) -> Tensor:
    """KV-cached greedy decoding for the same J/E intervention.

    Cache and cache-free decoding can diverge at near-tied logits because their
    floating-point attention reductions differ.  They must therefore be
    versioned as distinct executors even when a local raw-text audit matches.
    """

    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    prepared = prepend_memory(prepared, memory, gain=gain)
    batch = prepared.inputs_embeds.shape[0]
    full_attention = prepared.attention_mask
    current_embeds = prepared.inputs_embeds
    current_positions = prepared.position_ids
    current_visual_masks = prepared.visual_pos_masks
    current_deepstack = prepared.deepstack_visual_embeds
    past_key_values = None
    generated: list[Tensor] = []
    finished = torch.zeros(batch, device=current_embeds.device, dtype=torch.bool)

    for _ in range(max_new_tokens):
        outputs = model.model.language_model(
            input_ids=None,
            inputs_embeds=current_embeds,
            attention_mask=full_attention,
            position_ids=current_positions,
            visual_pos_masks=current_visual_masks,
            deepstack_visual_embeds=current_deepstack,
            past_key_values=past_key_values,
            use_cache=True,
            return_dict=True,
        )
        past_key_values = outputs.past_key_values
        next_token = model.lm_head(outputs.last_hidden_state[:, -1:, :]).argmax(dim=-1)
        if eos_token_id is not None:
            next_token = torch.where(
                finished[:, None], torch.full_like(next_token, eos_token_id), next_token
            )
        generated.append(next_token)
        if eos_token_id is not None:
            finished |= next_token[:, 0].eq(eos_token_id)
            if bool(finished.all().item()):
                break

        current_embeds = model.model.get_input_embeddings()(next_token)
        full_attention = torch.cat(
            [
                full_attention,
                torch.ones(
                    batch,
                    1,
                    device=full_attention.device,
                    dtype=full_attention.dtype,
                ),
            ],
            dim=1,
        )
        current_positions = current_positions[:, :, -1:] + 1
        current_visual_masks = (
            torch.zeros(batch, 1, device=current_embeds.device, dtype=torch.bool)
            if prepared.visual_pos_masks is not None
            else None
        )
        current_deepstack = None
    return torch.cat(generated, dim=1)


@torch.no_grad()
def greedy_generate_with_memory(
    model: nn.Module,
    inputs: dict[str, Tensor],
    memory: Tensor,
    *,
    max_new_tokens: int = 128,
    eos_token_id: int | None = None,
    gain: float | Tensor = 1.0,
) -> Tensor:
    """Cache-free greedy decoding for the exact E/J prefix object.

    The visual encoder runs once. Generated text embeddings and 3D positions are
    appended while the original DeepStack features stay aligned to their visual
    mask. This intentionally favors correctness over production throughput.
    """

    prepared = prepare_qwen3vl_policy_input(model, inputs)
    return greedy_generate_from_prepared_with_memory(
        model,
        prepared,
        memory,
        max_new_tokens=max_new_tokens,
        eos_token_id=eos_token_id,
        gain=gain,
    )


def prefix_aligned_cross_entropy(logits: Tensor, labels: Tensor, prefix_length: int) -> Tensor:
    """Next-token CE on raw policy tokens after removing the memory prefix."""

    raw_logits = logits[:, prefix_length:, :]
    if raw_logits.shape[:2] != labels.shape:
        raise ValueError("labels must align with the non-prefix policy sequence")
    return torch.nn.functional.cross_entropy(
        raw_logits[:, :-1, :].float().reshape(-1, raw_logits.shape[-1]),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )
