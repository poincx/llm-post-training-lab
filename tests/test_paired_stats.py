import math

import numpy as np
import pytest
from scipy.stats import ttest_1samp

from scripts.analysis.paired_stats import (
    analyse_paired_clusters,
    cluster_robust_estimate,
    cluster_robust_p_value,
    exact_mcnemar_p,
    holm_adjust,
    percentile_ci,
    tost_p_values,
)


def test_holm_adjust_matches_known_step_down_values():
    raw = [0.01, 0.04, 0.03]
    adjusted = holm_adjust(raw)
    assert adjusted == pytest.approx([0.03, 0.06, 0.06])


def test_holm_adjust_handles_empty_and_single_values():
    assert holm_adjust([]) == []
    assert holm_adjust([0.2]) == pytest.approx([0.2])


def test_exact_mcnemar_p_handles_no_discordant_pairs():
    assert exact_mcnemar_p(0, 0) == 1.0
    assert exact_mcnemar_p(10, 0) == pytest.approx(2 * 0.5**10)


def test_cluster_robust_estimate_matches_one_sample_t_test_for_single_units():
    diffs = np.array([-1, 0, 1, 1, 0, -1, 1, 0], dtype=float)
    weights = np.ones_like(diffs)
    estimate, se, df = cluster_robust_estimate(diffs, weights)
    assert estimate == pytest.approx(diffs.mean())
    assert se == pytest.approx(diffs.std(ddof=1) / math.sqrt(len(diffs)))
    assert df == len(diffs) - 1

    p_value, _, _, _ = cluster_robust_p_value(diffs, weights)
    reference = ttest_1samp(diffs, 0.0)
    assert p_value == pytest.approx(float(reference.pvalue))


def test_tost_accepts_small_difference_inside_margin():
    diffs = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    weights = np.ones_like(diffs)
    result = tost_p_values(diffs, weights, margin=0.01)
    assert result["tost_p"] < 0.05


def test_tost_rejects_difference_outside_margin():
    diffs = np.array([1.0, 1.0, 1.0, 1.0])
    weights = np.ones_like(diffs)
    result = tost_p_values(diffs, weights, margin=0.5)
    assert result["tost_p"] > 0.99


def test_percentile_ci_is_symmetric_for_uniform_grid():
    samples = np.linspace(-1.0, 1.0, 10_001)
    low, high = percentile_ci(samples, 0.90)
    assert low == pytest.approx(-0.9, abs=1e-6)
    assert high == pytest.approx(0.9, abs=1e-6)


def test_analyse_paired_clusters_reports_clustered_inference():
    old = [np.array([0, 1]), np.array([1, 1]), np.array([0, 0])]
    new = [np.array([1, 1]), np.array([1, 0]), np.array([1, 0])]
    rng = np.random.default_rng(7)
    result = analyse_paired_clusters(
        old,
        new,
        old_name="old",
        new_name="new",
        test_method="cluster_robust_t",
        margins=[0.05, 0.10],
        rng=rng,
        n_bootstrap=200,
    )
    assert result["comparison"] == "new vs old"
    assert result["n_units"] == 6
    assert result["n_clusters"] == 3
    assert result["gained"] == 2
    assert result["lost"] == 1
    assert result["diff_pp"] == pytest.approx((2 - 1) / 6 * 100.0)
    assert result["matched_or"] == pytest.approx(2.0)
    assert result["design_effect"] is not None
    assert result["effective_n"] is not None
    assert len(result["equivalence_tests"]) == 2
    assert result["p_value_method"] == "cluster_robust_t"


def test_analyse_paired_clusters_uses_exact_mcnemar_for_example_level():
    old = [np.array([0]), np.array([1]), np.array([1]), np.array([0])]
    new = [np.array([1]), np.array([1]), np.array([0]), np.array([0])]
    result = analyse_paired_clusters(
        old,
        new,
        old_name="old",
        new_name="new",
        test_method="exact_mcnemar",
        margins=[],
        rng=np.random.default_rng(7),
        n_bootstrap=100,
    )
    assert result["p_value"] == pytest.approx(exact_mcnemar_p(1, 1))
    assert result["design_effect"] is None
    assert result["effective_n"] is None


def test_analyse_paired_clusters_validates_binary_scores():
    with pytest.raises(ValueError, match="binary scores"):
        analyse_paired_clusters(
            [np.array([0]), np.array([1])],
            [np.array([2]), np.array([1])],
            old_name="old",
            new_name="new",
            test_method="exact_mcnemar",
            margins=[],
            rng=np.random.default_rng(0),
            n_bootstrap=10,
        )
