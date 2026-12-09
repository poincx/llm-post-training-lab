import pytest
import torch

from llm_post_training_lab.objectives.grpo import (
    compute_clipped_policy_loss,
    compute_group_advantages,
    compute_importance_ratio,
    compute_kl_divergence,
    masked_mean,
)


def test_group_advantages_normalization():
    rewards = torch.tensor(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        ]
    )

    advantages = compute_group_advantages(rewards)

    expected = torch.tensor(
        [
            [-0.9999, 0.0, 0.9999],
            [-0.9999, 0.0, 0.9999],
        ]
    )

    torch.testing.assert_close(advantages, expected, atol=1e-4, rtol=1e-4)


def test_groups_are_normalized_independently():
    rewards = torch.tensor(
        [
            [1.0, 2.0, 3.0],
            [100.0, 200.0, 300.0],
        ]
    )

    advantages = compute_group_advantages(rewards)

    torch.testing.assert_close(
        advantages[0],
        advantages[1],
        atol=1e-4,
        rtol=1e-4,
    )


def test_constant_rewards_produce_zero_advantages():
    rewards = torch.tensor(
        [
            [2.0, 2.0, 2.0],
        ]
    )

    advantages = compute_group_advantages(rewards)

    torch.testing.assert_close(
        advantages,
        torch.zeros_like(rewards),
    )


def test_single_response_group():
    rewards = torch.tensor([[5.0]])

    advantages = compute_group_advantages(rewards)

    torch.testing.assert_close(
        advantages,
        torch.zeros_like(rewards),
    )


def test_invalid_dimensions():
    with pytest.raises(ValueError):
        compute_group_advantages(torch.tensor([1.0, 2.0]))


def test_empty_group():
    with pytest.raises(ValueError):
        compute_group_advantages(torch.empty(2, 0))


def test_integer_rewards_rejected():
    with pytest.raises(TypeError):
        compute_group_advantages(torch.tensor([[1, 2, 3]]))


def test_gradient_flow():
    rewards = torch.tensor(
        [[1.0, 2.0, 3.0]],
        requires_grad=True,
    )

    advantages = compute_group_advantages(rewards)
    advantages.sum().backward()

    assert rewards.grad is not None
    assert torch.isfinite(rewards.grad).all()


def test_nan_rewards_are_ignored():
    rewards = torch.tensor([[1.0, 2.0, float("nan"), 3.0]])

    advantages = compute_group_advantages(rewards)

    expected = torch.tensor([[-0.9999, 0.0, 0.0, 0.9999]])

    torch.testing.assert_close(
        advantages,
        expected,
        atol=1e-4,
        rtol=1e-4,
    )


def test_all_nan_rewards_produce_zero_advantages():
    rewards = torch.full((1, 3), float("nan"))

    advantages = compute_group_advantages(rewards)

    torch.testing.assert_close(
        advantages,
        torch.zeros_like(rewards),
    )


def test_importance_ratio_equal_log_probs():
    log_probs = torch.tensor([-1.0, -2.0, -3.0])

    ratios = compute_importance_ratio(log_probs, log_probs)

    torch.testing.assert_close(
        ratios,
        torch.ones_like(log_probs),
    )


def test_importance_ratio_known_values():
    new_log_probs = torch.tensor([-1.0, -2.0])
    old_log_probs = torch.tensor([-2.0, -2.0])

    ratios = compute_importance_ratio(
        new_log_probs,
        old_log_probs,
    )

    expected = torch.tensor([torch.e, 1.0])

    torch.testing.assert_close(ratios, expected)


def test_importance_ratio_preserves_shape():
    new_log_probs = torch.randn(2, 4)
    old_log_probs = torch.randn(2, 4)

    ratios = compute_importance_ratio(
        new_log_probs,
        old_log_probs,
    )

    assert ratios.shape == new_log_probs.shape


def test_importance_ratio_gradient_flow():
    new_log_probs = torch.tensor(
        [-1.0, -2.0],
        requires_grad=True,
    )
    old_log_probs = torch.tensor([-2.0, -2.0])

    ratios = compute_importance_ratio(
        new_log_probs,
        old_log_probs,
    )
    ratios.sum().backward()

    assert new_log_probs.grad is not None
    assert torch.isfinite(new_log_probs.grad).all()


def test_importance_ratio_shape_mismatch():
    with pytest.raises(ValueError):
        compute_importance_ratio(
            torch.randn(2),
            torch.randn(3),
        )


def test_importance_ratio_dtype_mismatch():
    with pytest.raises(ValueError):
        compute_importance_ratio(
            torch.randn(2, dtype=torch.float32),
            torch.randn(2, dtype=torch.float64),
        )


def test_clipped_policy_loss_without_clipping():
    ratios = torch.tensor([1.0, 1.0])
    advantages = torch.tensor([1.0, -1.0])

    loss = compute_clipped_policy_loss(ratios, advantages)

    torch.testing.assert_close(loss, torch.tensor(0.0))


def test_clipped_policy_loss_positive_advantage():
    ratios = torch.tensor([1.5])
    advantages = torch.tensor([1.0])

    loss = compute_clipped_policy_loss(ratios, advantages, epsilon=0.2)

    torch.testing.assert_close(loss, torch.tensor(-1.2))


def test_clipped_policy_loss_negative_advantage():
    ratios = torch.tensor([1.5])
    advantages = torch.tensor([-1.0])

    loss = compute_clipped_policy_loss(ratios, advantages, epsilon=0.2)

    torch.testing.assert_close(loss, torch.tensor(1.5))


def test_clipped_policy_loss_gradient_flow():
    ratios = torch.tensor([1.1, 0.9], requires_grad=True)
    advantages = torch.tensor([1.0, -1.0])

    loss = compute_clipped_policy_loss(ratios, advantages)
    loss.backward()

    assert ratios.grad is not None
    assert torch.isfinite(ratios.grad).all()


def test_clipped_policy_loss_shape_mismatch():
    with pytest.raises(ValueError):
        compute_clipped_policy_loss(
            torch.randn(2, 3),
            torch.randn(2, 2),
        )


def test_clipped_policy_loss_advantage_broadcast():
    ratios = torch.tensor(
        [
            [1.1, 1.2, 1.3],
            [0.9, 1.0, 1.1],
        ]
    )
    advantages = torch.tensor([[1.0], [-1.0]])

    loss = compute_clipped_policy_loss(ratios, advantages)

    expected = torch.tensor(-0.5)
    torch.testing.assert_close(loss, expected)


def test_clipped_policy_loss_mask():
    ratios = torch.tensor([[1.1, 1.2, 1.3]])
    advantages = torch.tensor([[1.0]])
    mask = torch.tensor([[1, 1, 0]])

    loss = compute_clipped_policy_loss(ratios, advantages, mask=mask)

    torch.testing.assert_close(loss, torch.tensor(-2.3))


def test_clipped_policy_loss_dapo_normalizer():
    ratios = torch.tensor([[1.1, 1.2, 1.3]])
    advantages = torch.tensor([[1.0]])
    mask = torch.tensor([[1, 1, 0]])

    loss = compute_clipped_policy_loss(
        ratios,
        advantages,
        mask=mask,
        normalizer=4.0,
    )

    torch.testing.assert_close(loss, torch.tensor(-0.575))


def test_clipped_policy_loss_invalid_normalizer():
    with pytest.raises(ValueError):
        compute_clipped_policy_loss(
            torch.ones(2),
            torch.ones(2),
            normalizer=0.0,
        )


def test_clipped_policy_loss_invalid_epsilon():
    with pytest.raises(ValueError):
        compute_clipped_policy_loss(
            torch.ones(2),
            torch.ones(2),
            epsilon=1.0,
        )


def test_kl_divergence_identical_policies():
    log_probs = torch.tensor([-1.0, -2.0, -3.0])

    kl = compute_kl_divergence(log_probs, log_probs)

    torch.testing.assert_close(kl, torch.zeros_like(log_probs))


def test_kl_divergence_matches_k3_formula():
    policy_log_probs = torch.tensor([-1.0, -2.0])
    ref_log_probs = torch.tensor([-2.0, -2.0])

    kl = compute_kl_divergence(
        policy_log_probs,
        ref_log_probs,
    )

    expected = torch.tensor(
        [
            torch.exp(torch.tensor(-1.0)),
            0.0,
        ]
    )

    expected[0] = expected[0] - 1.0 + 1.0

    torch.testing.assert_close(kl, expected)


def test_kl_divergence_is_non_negative():
    policy_log_probs = torch.linspace(-5.0, 5.0, 100)
    ref_log_probs = torch.zeros(100)

    kl = compute_kl_divergence(
        policy_log_probs,
        ref_log_probs,
    )

    assert torch.all(kl >= 0)


def test_kl_divergence_gradient_flow():
    policy_log_probs = torch.tensor(
        [-1.0, -2.0],
        requires_grad=True,
    )
    ref_log_probs = torch.tensor([-2.0, -2.0])

    kl = compute_kl_divergence(
        policy_log_probs,
        ref_log_probs,
    )
    kl.sum().backward()

    assert policy_log_probs.grad is not None
    assert torch.isfinite(policy_log_probs.grad).all()


def test_kl_divergence_shape_mismatch():
    with pytest.raises(ValueError):
        compute_kl_divergence(
            torch.randn(2),
            torch.randn(3),
        )


def test_kl_divergence_matches_trl_formula():
    policy_log_probs = torch.tensor(
        [-0.5, -1.0, -2.0],
        dtype=torch.float32,
    )
    ref_log_probs = torch.tensor(
        [-0.7, -0.8, -1.5],
        dtype=torch.float32,
    )

    actual = compute_kl_divergence(
        policy_log_probs,
        ref_log_probs,
    )

    log_ratio = ref_log_probs - policy_log_probs
    expected = torch.exp(log_ratio) - log_ratio - 1.0

    torch.testing.assert_close(actual, expected)


def test_masked_mean_basic():
    values = torch.tensor([1.0, 2.0, 3.0, 4.0])
    mask = torch.tensor([1, 1, 0, 0])

    result = masked_mean(values, mask)

    torch.testing.assert_close(result, torch.tensor(1.5))


def test_masked_mean_boolean_mask():
    values = torch.tensor([1.0, 2.0, 3.0])
    mask = torch.tensor([True, False, True])

    result = masked_mean(values, mask)

    torch.testing.assert_close(result, torch.tensor(2.0))


def test_masked_mean_ignores_padding():
    values = torch.tensor(
        [
            [1.0, 2.0, 100.0],
            [3.0, 4.0, 200.0],
        ]
    )
    mask = torch.tensor(
        [
            [1, 1, 0],
            [1, 1, 0],
        ]
    )

    result = masked_mean(values, mask)

    torch.testing.assert_close(result, torch.tensor(2.5))


def test_masked_mean_gradient_flow():
    values = torch.tensor(
        [1.0, 2.0, 3.0],
        requires_grad=True,
    )
    mask = torch.tensor([1, 1, 0])

    result = masked_mean(values, mask)
    result.backward()

    expected_grad = torch.tensor([0.5, 0.5, 0.0])

    torch.testing.assert_close(values.grad, expected_grad)


def test_masked_mean_empty_mask():
    values = torch.tensor([1.0, 2.0])
    mask = torch.tensor([0, 0])

    with pytest.raises(ValueError):
        masked_mean(values, mask)


def test_masked_mean_shape_mismatch():
    with pytest.raises(ValueError):
        masked_mean(
            torch.randn(2),
            torch.ones(3),
        )


def test_masked_mean_invalid_mask():
    values = torch.tensor([1.0, 2.0])
    mask = torch.tensor([1, 2])

    with pytest.raises(ValueError):
        masked_mean(values, mask)
