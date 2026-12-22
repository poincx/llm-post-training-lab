import numpy as np
import pytest

from scripts.analysis.audit_gsm8k_rule4 import (
    QUESTION_LABEL,
    audit_model_runs,
    split_prediction,
)
from scripts.analysis.gsm8k_audit_decisions import is_review_candidate
from scripts.analysis.paired_gsm8k import (
    analyse_comparisons,
    apply_false_positives,
    model_summary,
)
from scripts.analysis.paired_stats import holm_adjust


def test_split_prediction_strips_full_question_echo():
    question = "Tom has 3 apples and buys 2 more. How many apples?"
    prediction = f"{question} 3 + 2 = 5."

    completion_start, kind = split_prediction(prediction, question)

    assert kind == "question_echo"
    assert prediction[completion_start:].strip() == "3 + 2 = 5."


def test_split_prediction_strips_question_label_echo():
    question = "Tom has 3 apples."
    prediction = f"{QUESTION_LABEL}Tom has 3 apples. 3 + 2 = 5."

    completion_start, kind = split_prediction(prediction, question)

    assert kind == "question_label_echo"
    assert prediction[completion_start:].strip() == "3 + 2 = 5."


def test_audit_model_runs_tracks_no_number_and_review_candidates():
    question = "Tom has 3 apples and buys 2 more."
    records = [
        {
            "index": 0,
            "question": question,
            "prediction": question,
        },
        {
            "index": 1,
            "question": question,
            "prediction": "Let me think about this.",
        },
        {
            "index": 2,
            "question": question,
            "prediction": "#### 5",
        },
    ]
    evaluation_samples = {
        "0": {"score": 1.0},
        "1": {"score": 0.0},
        "2": {"score": 1.0},
    }

    rows, stats = audit_model_runs(
        records,
        evaluation_samples,
        model="SFT",
        run_id="sft_lora",
    )

    assert stats == {
        "model": "SFT",
        "run_id": "sft_lora",
        "rule4_reached": 2,
        "rule4_no_number_ids": [1],
        "audited_samples": 1,
    }
    assert len(rows) == 1
    row = rows[0]
    assert row["model"] == "SFT"
    assert row["run_id"] == "sft_lora"
    assert row["example_id"] == 0
    assert row["prediction_extracted"] == "2"
    assert row["extracted_token_location"] == "prompt_echo"
    assert is_review_candidate(row)


def test_apply_false_positives_only_changes_confirmed_scores():
    ids = [10, 11, 12]
    arrays = {
        "Base": np.array([1, 1, 0], dtype=np.int8),
        "SFT": np.array([1, 0, 0], dtype=np.int8),
        "GRPO": np.array([1, 1, 1], dtype=np.int8),
    }

    adjusted = apply_false_positives(
        arrays,
        ids,
        {"GRPO": frozenset({10})},
    )

    assert adjusted["GRPO"].tolist() == [0, 1, 1]
    assert arrays["GRPO"].tolist() == [1, 1, 1]
    assert adjusted["SFT"].tolist() == arrays["SFT"].tolist()

    with pytest.raises(ValueError, match="not scored correct"):
        apply_false_positives(arrays, ids, {"SFT": frozenset({12})})
    with pytest.raises(ValueError, match="Missing audited example ID"):
        apply_false_positives(arrays, ids, {"Base": frozenset({99})})


def test_analyse_comparisons_applies_holm_across_all_three_comparisons():
    ids = list(range(10))
    arrays = {
        "Base": np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0], dtype=np.int8),
        "SFT": np.array([0, 0, 1, 1, 0, 0, 0, 0, 0, 0], dtype=np.int8),
        "GRPO": np.array([1, 0, 1, 1, 1, 0, 1, 0, 0, 0], dtype=np.int8),
    }

    results = analyse_comparisons(
        arrays,
        rng=np.random.default_rng(7),
        n_bootstrap=100,
    )

    assert [result["comparison"] for result in results] == [
        "SFT vs Base",
        "GRPO vs SFT",
        "GRPO vs Base",
    ]
    expected_holm = holm_adjust([result["mcnemar_exact_p"] for result in results])
    for result, expected in zip(results, expected_holm):
        assert result["holm_adjusted_p"] == pytest.approx(expected)
        assert result["p_value"] == result["mcnemar_exact_p"]
        assert result["diff"] == result["accuracy_diff"]
        assert result["diff_pp"] == result["accuracy_diff_pp"]
        assert result["old_accuracy"] == result["old_value"]
        assert result["new_accuracy"] == result["new_value"]

    summary = model_summary(arrays)
    assert summary["Base"]["correct"] == 6
    assert summary["Base"]["incorrect"] == 4
    assert summary["Base"]["n_samples"] == len(ids)
    assert summary["Base"]["accuracy"] == pytest.approx(0.6)
