import torch


def _nanstd(
    tensor: torch.Tensor,
    dim: int,
    correction: int = 1,
    keepdim: bool = False,
) -> torch.Tensor:
    mean = torch.nanmean(tensor, dim=dim, keepdim=True)
    variance = torch.nanmean(
        (tensor - mean) ** 2,
        dim=dim,
        keepdim=True,
    )
    count = (~torch.isnan(tensor)).sum(dim=dim, keepdim=True)

    denominator = count - correction
    factor = count / denominator

    factor = torch.where(
        denominator > 0,
        factor,
        torch.full_like(factor, float("nan")),
    )

    std = torch.sqrt(variance * factor)

    return std if keepdim else std.squeeze(dim)


def compute_group_advantages(
    rewards: torch.Tensor,
    epsilon: float = 1e-4,
) -> torch.Tensor:
    """Compute group-normalized advantages, following TRL GRPO."""
    if rewards.ndim != 2:
        raise ValueError(f"rewards must be 2D, got shape {tuple(rewards.shape)}")

    if rewards.shape[1] == 0:
        raise ValueError("group_size must be greater than zero")

    if not rewards.is_floating_point():
        raise TypeError("rewards must have a floating-point dtype")

    if epsilon <= 0:
        raise ValueError("epsilon must be greater than zero")

    group_mean = torch.nanmean(rewards, dim=1, keepdim=True)
    group_std = _nanstd(
        rewards,
        dim=1,
        keepdim=True,
        correction=1,
    )

    advantages = (rewards - group_mean) / (group_std + epsilon)

    return torch.nan_to_num(advantages, nan=0.0)


def compute_importance_ratio(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
) -> torch.Tensor:
    """Compute importance sampling ratios from log probabilities.

    Args:
        new_log_probs: Log probabilities under the current policy.
        old_log_probs: Log probabilities under the behavior policy.

    Returns:
        Element-wise probability ratios.
    """
    if new_log_probs.shape != old_log_probs.shape:
        raise ValueError("new_log_probs and old_log_probs must have the same shape")

    if not new_log_probs.is_floating_point():
        raise TypeError("new_log_probs must have a floating-point dtype")

    if not old_log_probs.is_floating_point():
        raise TypeError("old_log_probs must have a floating-point dtype")

    if new_log_probs.device != old_log_probs.device:
        raise ValueError("Both tensors must be on the same device")

    if new_log_probs.dtype != old_log_probs.dtype:
        raise ValueError("Both tensors must have the same dtype")

    return torch.exp(new_log_probs - old_log_probs)


def compute_clipped_policy_loss(
    ratios: torch.Tensor,
    advantages: torch.Tensor,
    epsilon: float = 0.2,
    mask: torch.Tensor | None = None,
    normalizer: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Compute the PPO-style clipped policy loss with DAPO reduction."""
    if not ratios.is_floating_point():
        raise TypeError("ratios must have a floating-point dtype")

    if not advantages.is_floating_point():
        raise TypeError("advantages must have a floating-point dtype")

    if ratios.device != advantages.device:
        raise ValueError("Both tensors must be on the same device")

    if ratios.dtype != advantages.dtype:
        raise ValueError("Both tensors must have the same dtype")

    if advantages.shape not in (ratios.shape, (ratios.shape[0], 1)):
        raise ValueError("advantages must match ratios or have shape (B, 1)")

    if not 0.0 < epsilon < 1.0:
        raise ValueError("epsilon must be between 0 and 1")

    clipped_ratios = torch.clamp(
        ratios,
        min=1.0 - epsilon,
        max=1.0 + epsilon,
    )

    loss = -torch.minimum(
        ratios * advantages,
        clipped_ratios * advantages,
    )

    if mask is not None:
        if mask.shape != ratios.shape:
            raise ValueError("mask must have the same shape as ratios")
        if mask.device != ratios.device:
            raise ValueError("mask and ratios must be on the same device")
        loss = loss * mask.to(dtype=loss.dtype)

    if normalizer is None:
        return loss.sum()

    if isinstance(normalizer, torch.Tensor):
        if normalizer.device != ratios.device:
            raise ValueError("normalizer must be on the same device")
        if normalizer.numel() != 1:
            raise ValueError("normalizer must be a scalar")

    if normalizer <= 0:
        raise ValueError("normalizer must be positive")

    return loss.sum() / normalizer


def compute_kl_divergence(
    policy_log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
) -> torch.Tensor:
    """Estimate KL divergence using the k3 estimator.

    Args:
        policy_log_probs: Token log probabilities under current policy.
        ref_log_probs: Token log probabilities under reference policy.

    Returns:
        Element-wise non-negative KL estimates.
    """
    if policy_log_probs.shape != ref_log_probs.shape:
        raise ValueError("policy_log_probs and ref_log_probs must have the same shape")

    if not policy_log_probs.is_floating_point():
        raise TypeError("policy_log_probs must have a floating-point dtype")

    if not ref_log_probs.is_floating_point():
        raise TypeError("ref_log_probs must have a floating-point dtype")

    if policy_log_probs.device != ref_log_probs.device:
        raise ValueError("Both tensors must be on the same device")

    if policy_log_probs.dtype != ref_log_probs.dtype:
        raise ValueError("Both tensors must have the same dtype")

    log_ratio = policy_log_probs - ref_log_probs

    return torch.exp(-log_ratio) - 1.0 + log_ratio


def masked_mean(
    values: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Compute the mean over elements selected by a mask.

    Args:
        values: Tensor containing values to average.
        mask: Boolean or binary tensor with the same shape.

    Returns:
        Scalar masked mean.
    """
    if values.shape != mask.shape:
        raise ValueError("values and mask must have the same shape")

    if not values.is_floating_point():
        raise TypeError("values must have a floating-point dtype")

    if mask.device != values.device:
        raise ValueError("values and mask must be on the same device")

    if mask.dtype != torch.bool:
        if not mask.is_floating_point() and mask.dtype not in (
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        ):
            raise TypeError("mask must be boolean or numeric")

        if not torch.all((mask == 0) | (mask == 1)):
            raise ValueError("mask must contain only 0 and 1")

    mask_bool = mask.bool()
    denominator = mask_bool.sum()

    if denominator.item() == 0:
        raise ValueError("mask must select at least one element")

    masked_values = torch.where(
        mask_bool,
        values,
        torch.zeros_like(values),
    )

    return masked_values.sum() / denominator
