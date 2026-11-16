import pytest

from llm_post_training_lab.evaluation.metrics import exact_match


def test_exact_match_all_correct():
    assert exact_match(["42", "10"], ["42", "10"]) == 1.0


def test_exact_match_partially_correct():
    assert exact_match(["42", "11"], ["42", "10"]) == 0.5


def test_exact_match_ignores_outer_whitespace():
    assert exact_match([" 42 "], ["42"]) == 1.0


def test_exact_match_empty_references():
    with pytest.raises(ValueError):
        exact_match([], [])


def test_exact_match_different_lengths():
    with pytest.raises(ValueError):
        exact_match(["42"], ["42", "10"])
