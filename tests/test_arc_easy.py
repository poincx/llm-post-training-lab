import pytest

from llm_post_training_lab.evaluation.arc_easy import (
    evaluate_arc_easy_records,
    extract_arc_answer,
)


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("A", "A"),
        ("B.", "B"),
        ("C) The answer is C", "C"),
        ("D. breathing mask", "D"),
        ("The answer is B", "B"),
        ("I do not know", None),
        ("", None),
    ],
)
def test_extract_arc_answer(response, expected):
    assert extract_arc_answer(response) == expected


def test_evaluate_arc_easy_records():
    records = [
        {
            "example_id": "question_1",
            "answer_key": "A",
            "response": "D. Option D",
        },
        {
            "example_id": "question_2",
            "answer_key": "B",
            "response": "B. Option B",
        },
        {
            "example_id": "question_3",
            "answer_key": "C",
            "response": "I do not know",
        },
    ]

    result = evaluate_arc_easy_records(records)

    assert result["task"] == "arc_easy"
    assert result["num_examples"] == 3
    assert result["metrics"]["accuracy"] == pytest.approx(1 / 3)
    assert result["metrics"]["correct"] == 1
    assert result["metrics"]["incorrect"] == 2
    assert result["metrics"]["unparsed"] == 1


def test_evaluate_arc_easy_rejects_empty_records():
    with pytest.raises(ValueError):
        evaluate_arc_easy_records([])
