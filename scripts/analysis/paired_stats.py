"""Shared statistics helpers for paired benchmark analyses.

The helper treats each evaluation example as the smallest sampling unit and
groups score differences into clusters. For example-level metrics every cluster
contains one unit; for instruction-level IFEval metrics a cluster is one prompt.
Cluster-robust standard errors and cluster bootstrap resampling preserve the
within-prompt correlation of instruction outcomes.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import binomtest
from scipy.stats import t as t_dist

N_BOOTSTRAP = 10_000
SEED = 42
BOOTSTRAP_CHUNK_SIZE = 1_000


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, preserving input order."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m)
    running_max = 0.0

    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * p_values[idx])
        running_max = max(running_max, value)
        adjusted[idx] = running_max

    return adjusted.tolist()


def exact_mcnemar_p(gained: int, lost: int) -> float:
    """Return the two-sided exact McNemar p-value."""
    discordant = gained + lost
    if discordant == 0:
        return 1.0
    return float(
        binomtest(
            min(gained, lost),
            n=discordant,
            p=0.5,
            alternative="two-sided",
        ).pvalue
    )


def cluster_robust_estimate(
    cluster_diffs: np.ndarray,
    cluster_weights: np.ndarray,
) -> tuple[float, float, int]:
    """Return weighted paired difference, cluster-robust SE, and t df.

    ``cluster_diffs[i]`` is the summed score difference in cluster ``i`` and
    ``cluster_weights[i]`` is the number of paired units in that cluster.
    """
    diffs = np.asarray(cluster_diffs, dtype=float)
    weights = np.asarray(cluster_weights, dtype=float)
    if diffs.ndim != 1 or weights.ndim != 1:
        raise ValueError("cluster arrays must be one-dimensional")
    if len(diffs) != len(weights):
        raise ValueError("cluster arrays must have equal length")
    n_clusters = len(diffs)
    if n_clusters < 2:
        raise ValueError("at least two clusters are required")
    total_weight = float(weights.sum())
    if total_weight <= 0:
        raise ValueError("cluster weights must sum to a positive value")

    estimate = float(diffs.sum() / total_weight)
    residuals = diffs - weights * estimate
    variance = (
        n_clusters
        / (n_clusters - 1)
        * float(np.square(residuals).sum())
        / (total_weight**2)
    )
    return estimate, math.sqrt(max(variance, 0.0)), n_clusters - 1


def cluster_robust_p_value(
    cluster_diffs: np.ndarray,
    cluster_weights: np.ndarray,
) -> tuple[float, float, int, float]:
    """Return p-value, estimate, df, and test statistic for a zero difference."""
    estimate, se, df = cluster_robust_estimate(cluster_diffs, cluster_weights)
    if se == 0.0:
        p_value = 1.0 if estimate == 0.0 else 0.0
        return p_value, estimate, df, 0.0 if estimate == 0.0 else math.inf
    statistic = estimate / se
    p_value = float(2.0 * t_dist.sf(abs(statistic), df))
    return p_value, estimate, df, float(statistic)


def tost_p_values(
    cluster_diffs: np.ndarray,
    cluster_weights: np.ndarray,
    margin: float,
) -> dict[str, float]:
    """Two one-sided t tests for |difference| < margin on clustered pairs."""
    if margin <= 0:
        raise ValueError("equivalence margin must be positive")
    estimate, se, df = cluster_robust_estimate(cluster_diffs, cluster_weights)
    if se == 0.0:
        if abs(estimate) < margin:
            p_lower = 0.0
            p_upper = 0.0
        elif estimate >= margin:
            p_lower = 0.0
            p_upper = 1.0
        else:
            p_lower = 1.0
            p_upper = 0.0
        return {
            "p_lower": p_lower,
            "p_upper": p_upper,
            "tost_p": max(p_lower, p_upper),
        }

    # H0_lower: difference <= -margin vs H1_lower: difference > -margin.
    p_lower = float(1.0 - t_dist.cdf((estimate + margin) / se, df))
    # H0_upper: difference >= margin vs H1_upper: difference < margin.
    p_upper = float(t_dist.cdf((estimate - margin) / se, df))
    return {
        "p_lower": p_lower,
        "p_upper": p_upper,
        "tost_p": max(p_lower, p_upper),
    }


def percentile_ci(
    samples: np.ndarray,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Return a percentile bootstrap confidence interval."""
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be strictly between 0 and 1")
    alpha = (1.0 - confidence) / 2.0 * 100.0
    low, high = np.percentile(samples, [alpha, 100.0 - alpha])
    return float(low), float(high)


def bootstrap_paired_difference(
    cluster_diffs: np.ndarray,
    cluster_weights: np.ndarray,
    *,
    n_replicates: int,
    rng: np.random.Generator,
    chunk_size: int = BOOTSTRAP_CHUNK_SIZE,
) -> np.ndarray:
    """Cluster bootstrap the weighted paired difference."""
    diffs = np.asarray(cluster_diffs, dtype=float)
    weights = np.asarray(cluster_weights, dtype=float)
    n_clusters = len(diffs)
    out = np.empty(n_replicates, dtype=float)

    for start in range(0, n_replicates, chunk_size):
        size = min(chunk_size, n_replicates - start)
        indices = rng.integers(0, n_clusters, size=(size, n_clusters))
        numerator = diffs[indices].sum(axis=1)
        denominator = weights[indices].sum(axis=1)
        out[start : start + size] = numerator / denominator

    return out


def bootstrap_paired_or(
    cluster_gained: np.ndarray,
    cluster_lost: np.ndarray,
    *,
    n_replicates: int,
    rng: np.random.Generator,
    chunk_size: int = BOOTSTRAP_CHUNK_SIZE,
) -> np.ndarray:
    """Cluster bootstrap the matched-pairs odds ratio sum(gained)/sum(lost)."""
    gained = np.asarray(cluster_gained, dtype=float)
    lost = np.asarray(cluster_lost, dtype=float)
    n_clusters = len(gained)
    out = np.full(n_replicates, np.nan, dtype=float)

    for start in range(0, n_replicates, chunk_size):
        size = min(chunk_size, n_replicates - start)
        indices = rng.integers(0, n_clusters, size=(size, n_clusters))
        total_gained = gained[indices].sum(axis=1)
        total_lost = lost[indices].sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = total_gained / total_lost
        ratios = np.where(total_lost > 0, ratios, np.nan)
        out[start : start + size] = ratios

    return out


def analyse_paired_clusters(
    old_by_cluster: list[np.ndarray],
    new_by_cluster: list[np.ndarray],
    *,
    old_name: str,
    new_name: str,
    test_method: str,
    margins: list[float],
    rng: np.random.Generator,
    n_bootstrap: int = N_BOOTSTRAP,
) -> dict[str, Any]:
    """Analyse paired binary outcomes grouped into clusters.

    ``test_method`` is ``"exact_mcnemar"`` for example-level endpoints or
    ``"cluster_robust_t"`` for clustered endpoints such as IFEval instructions.
    """
    if test_method not in {"exact_mcnemar", "cluster_robust_t"}:
        raise ValueError(f"Unsupported test method: {test_method}")
    if len(old_by_cluster) != len(new_by_cluster):
        raise ValueError("cluster lists must have equal length")
    if not old_by_cluster:
        raise ValueError("at least one cluster is required")

    cluster_diffs: list[float] = []
    cluster_weights: list[int] = []
    cluster_gained: list[int] = []
    cluster_lost: list[int] = []
    all_diffs: list[np.ndarray] = []

    for old_values, new_values in zip(old_by_cluster, new_by_cluster):
        old = np.asarray(old_values, dtype=int)
        new = np.asarray(new_values, dtype=int)
        if old.ndim != 1 or new.ndim != 1 or len(old) != len(new):
            raise ValueError("paired cluster arrays must have equal 1-D length")
        if len(old) == 0:
            raise ValueError("clusters must be non-empty")
        if not np.isin(old, [0, 1]).all() or not np.isin(new, [0, 1]).all():
            raise ValueError("binary scores must contain only 0 and 1")

        diff = new - old
        all_diffs.append(diff)
        cluster_diffs.append(float(diff.sum()))
        cluster_weights.append(len(diff))
        cluster_gained.append(int(np.sum((old == 0) & (new == 1))))
        cluster_lost.append(int(np.sum((old == 1) & (new == 0))))

    diffs_array = np.asarray(cluster_diffs, dtype=float)
    weights_array = np.asarray(cluster_weights, dtype=float)
    gained_array = np.asarray(cluster_gained, dtype=float)
    lost_array = np.asarray(cluster_lost, dtype=float)
    flat_diffs = np.concatenate(all_diffs)

    n_units = int(weights_array.sum())
    n_clusters = len(cluster_diffs)
    gained = int(gained_array.sum())
    lost = int(lost_array.sum())
    old_value = float(np.mean(np.concatenate(
        [np.asarray(values, dtype=float) for values in old_by_cluster]
    )))
    new_value = float(np.mean(np.concatenate(
        [np.asarray(values, dtype=float) for values in new_by_cluster]
    )))
    diff = new_value - old_value

    estimate, se, df = cluster_robust_estimate(diffs_array, weights_array)
    if not math.isclose(estimate, diff, rel_tol=1e-12, abs_tol=1e-15):
        raise ValueError("weighted difference disagrees with pooled difference")

    cluster_p, _, _, statistic = cluster_robust_p_value(
        diffs_array, weights_array
    )
    if test_method == "exact_mcnemar":
        p_value = exact_mcnemar_p(gained, lost)
    else:
        p_value = cluster_p

    bootstrap_diffs = bootstrap_paired_difference(
        diffs_array,
        weights_array,
        n_replicates=n_bootstrap,
        rng=rng,
    )
    ci_95_low, ci_95_high = percentile_ci(bootstrap_diffs, 0.95)
    ci_90_low, ci_90_high = percentile_ci(bootstrap_diffs, 0.90)

    matched_or = gained / lost if lost > 0 else math.inf if gained > 0 else math.nan
    bootstrap_ors = bootstrap_paired_or(
        gained_array,
        lost_array,
        n_replicates=n_bootstrap,
        rng=rng,
    )
    finite_ors = bootstrap_ors[np.isfinite(bootstrap_ors)]
    if finite_ors.size:
        or_ci_low, or_ci_high = percentile_ci(finite_ors, 0.95)
    else:
        or_ci_low = or_ci_high = math.nan

    naive_variance = (
        float(np.var(flat_diffs, ddof=1)) / len(flat_diffs)
        if len(flat_diffs) > 1
        else 0.0
    )
    clustered = bool(np.any(weights_array > 1))
    design_effect = None
    effective_n = None
    if clustered and naive_variance > 0:
        design_effect = (se**2) / naive_variance
        effective_n = n_units / design_effect

    equivalence_tests = []
    for margin in margins:
        result = tost_p_values(diffs_array, weights_array, margin)
        equivalence_tests.append(
            {
                "margin": float(margin),
                "margin_pp": float(margin * 100.0),
                "p_lower": result["p_lower"],
                "p_upper": result["p_upper"],
                "tost_p": result["tost_p"],
                "equivalent": result["tost_p"] < 0.05,
                "ci_90_within_margin": (
                    ci_90_low > -margin and ci_90_high < margin
                ),
            }
        )

    nnt = 1.0 / abs(diff) if diff != 0 else None

    return {
        "comparison": f"{new_name} vs {old_name}",
        "old_name": old_name,
        "new_name": new_name,
        "n_units": n_units,
        "n_clusters": n_clusters,
        "old_value": old_value,
        "new_value": new_value,
        "diff": diff,
        "diff_pp": diff * 100.0,
        "ci_95_low": ci_95_low,
        "ci_95_high": ci_95_high,
        "ci_95_low_pp": ci_95_low * 100.0,
        "ci_95_high_pp": ci_95_high * 100.0,
        "ci_90_low": ci_90_low,
        "ci_90_high": ci_90_high,
        "ci_90_low_pp": ci_90_low * 100.0,
        "ci_90_high_pp": ci_90_high * 100.0,
        "gained": gained,
        "lost": lost,
        "unchanged": n_units - gained - lost,
        "matched_or": float(matched_or),
        "matched_or_ci_95_low": or_ci_low,
        "matched_or_ci_95_high": or_ci_high,
        "nnt": float(nnt) if nnt is not None else None,
        "standard_error": se,
        "standard_error_pp": se * 100.0,
        "test_statistic": float(statistic),
        "df": int(df),
        "p_value": float(p_value),
        "p_value_method": test_method,
        "cluster_robust_p_value": float(cluster_p),
        "design_effect": design_effect,
        "effective_n": effective_n,
        "equivalence_tests": equivalence_tests,
    }
