import torch

from cuma.episodic.injection import (
    PreparedPolicyInput,
    prefix_aligned_cross_entropy,
    prepend_memory,
    repeat_prepared_policy_input,
)


def test_prepend_memory_preserves_visual_alignment() -> None:
    prepared = PreparedPolicyInput(
        inputs_embeds=torch.randn(1, 5, 8),
        attention_mask=torch.ones(1, 5, dtype=torch.long),
        position_ids=torch.arange(5).view(1, 1, 5).expand(3, 1, 5),
        visual_pos_masks=torch.tensor([[False, True, True, False, False]]),
        deepstack_visual_embeds=[torch.randn(2, 8) for _ in range(3)],
    )
    result = prepend_memory(prepared, torch.randn(1, 3, 8), gain=0.5)
    assert result.inputs_embeds.shape == (1, 8, 8)
    assert result.attention_mask.tolist() == [[1] * 8]
    assert result.position_ids[:, :, :3].tolist() == [
        [[0, 1, 2]],
        [[0, 1, 2]],
        [[0, 1, 2]],
    ]
    assert result.position_ids[:, :, 3:].tolist() == [
        [[3, 4, 5, 6, 7]],
        [[3, 4, 5, 6, 7]],
        [[3, 4, 5, 6, 7]],
    ]
    assert result.visual_pos_masks.tolist() == [
        [False, False, False, False, True, True, False, False]
    ]
    assert result.deepstack_visual_embeds is prepared.deepstack_visual_embeds
    assert result.prefix_length == 3


def test_prefix_aligned_ce_ignores_memory_positions() -> None:
    logits = torch.randn(2, 7, 11, requires_grad=True)
    labels = torch.randint(0, 11, (2, 4))
    labels[0, 0] = -100
    loss = prefix_aligned_cross_entropy(logits, labels, prefix_length=3)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.count_nonzero(logits.grad[:, :3]) == 0


def test_repeat_prepared_policy_input_preserves_visual_alignment() -> None:
    prepared = PreparedPolicyInput(
        inputs_embeds=torch.randn(1, 5, 8),
        attention_mask=torch.ones(1, 5, dtype=torch.long),
        position_ids=torch.arange(5).view(1, 1, 5).expand(3, 1, 5),
        visual_pos_masks=torch.tensor([[False, True, True, False, False]]),
        deepstack_visual_embeds=[torch.randn(2, 8) for _ in range(3)],
    )
    repeated = repeat_prepared_policy_input(prepared, 3)
    assert repeated.inputs_embeds.shape == (3, 5, 8)
    assert repeated.attention_mask.shape == (3, 5)
    assert repeated.position_ids.shape == (3, 3, 5)
    assert repeated.visual_pos_masks is not None
    assert repeated.visual_pos_masks.shape == (3, 5)
    assert repeated.deepstack_visual_embeds is not None
    assert repeated.deepstack_visual_embeds[0].shape == (6, 8)
