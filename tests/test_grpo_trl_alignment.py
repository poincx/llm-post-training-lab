import torch

from llm_post_training_lab.objectives.grpo import (
    _nanstd,
    compute_clipped_policy_loss,
    compute_group_advantages,
    compute_kl_divergence,
)


def test_group_advantages_matches_trl():
    rewards = torch.tensor(
        [
            [1.0, 2.0, 3.0, 4.0],
            [2.0, 2.5, 3.0, 3.5],
        ]
    )

    actual = compute_group_advantages(rewards)

    mean = torch.nanmean(rewards, dim=1, keepdim=True)
    std = _nanstd(
        rewards,
        dim=1,
        keepdim=True,
        correction=1,
    )
    expected = torch.nan_to_num(
        (rewards - mean) / (std + 1e-4),
        nan=0.0,
    )

    torch.testing.assert_close(actual, expected)


def test_dapo_policy_loss_matches_trl():
    ratios = torch.tensor(
        [
            [0.8, 1.0, 1.3],
            [1.1, 0.9, 1.2],
        ]
    )
    advantages = torch.tensor([[1.0], [-0.5]])
    mask = torch.tensor(
        [
            [1, 1, 0],
            [1, 1, 1],
        ],
        dtype=torch.bool,
    )
    normalizer = torch.tensor(5.0)

    actual = compute_clipped_policy_loss(
        ratios,
        advantages,
        epsilon=0.2,
        mask=mask,
        normalizer=normalizer,
    )

    coef_2 = torch.clamp(ratios, 0.8, 1.2)
    per_token_loss = -torch.minimum(
        ratios * advantages,
        coef_2 * advantages,
    )
    expected = (per_token_loss * mask).sum() / normalizer

    torch.testing.assert_close(actual, expected)


def test_kl_divergence_matches_trl():
    policy_log_probs = torch.tensor([[-0.5, -1.0, -2.0], [-0.8, -1.2, -1.5]])
    ref_log_probs = torch.tensor([[-0.7, -0.8, -1.5], [-1.0, -1.0, -1.8]])

    actual = compute_kl_divergence(
        policy_log_probs,
        ref_log_probs,
    )

    log_ratio = ref_log_probs - policy_log_probs
    expected = torch.exp(log_ratio) - log_ratio - 1.0

    torch.testing.assert_close(actual, expected)
