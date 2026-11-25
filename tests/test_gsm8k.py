import pytest

from llm_post_training_lab.evaluation.gsm8k import (
    evaluate_gsm8k,
    extract_gsm8k_answer,
    gsm8k_exact_match,
    normalize_answer,
)


def test_extract_official_gsm8k_answer():
    text = "The calculation is 8 * 8 = 64.\n#### 64"
    assert extract_gsm8k_answer(text) == "64"


def test_extract_negative_answer():
    assert extract_gsm8k_answer("#### -12") == "-12"


def test_extract_answer_with_commas():
    assert extract_gsm8k_answer("#### 1,234") == "1234"


def test_extract_boxed_answer():
    assert extract_gsm8k_answer(r"The answer is \boxed{42}") == "42"


def test_extract_missing_answer():
    assert extract_gsm8k_answer("I cannot solve this problem.") is None


def test_normalize_integer():
    assert normalize_answer("42.0") == "42"


def test_normalize_decimal():
    assert normalize_answer("3.5") == "3.5"


def test_normalize_invalid_value():
    assert normalize_answer("hello") is None


def test_gsm8k_exact_match_correct():
    assert gsm8k_exact_match(
        "The answer is 42.",
        "Some reasoning...\n#### 42",
    )


def test_gsm8k_exact_match_incorrect():
    assert not gsm8k_exact_match(
        "The answer is 43.",
        "Some reasoning...\n#### 42",
    )


def test_gsm8k_reference_without_answer():
    with pytest.raises(ValueError):
        gsm8k_exact_match("The answer is 42.", "Unknown")


def test_evaluate_gsm8k():
    predictions = [
        "The answer is 42.",
        "The answer is 10.",
        "The answer is 99.",
    ]

    references = [
        "#### 42",
        "#### 20",
        "#### 99",
    ]

    result = evaluate_gsm8k(predictions, references)

    assert result["correct"] == 2
    assert result["total"] == 3
    assert result["accuracy"] == pytest.approx(2 / 3)
    assert result["results"] == [True, False, True]


from llm_post_training_lab.evaluation.gsm8k import evaluate_gsm8k_records


def test_evaluate_gsm8k_records():
    records = [
        {
            "index": 0,
            "prediction": "The answer is 18.",
            "reference": "#### 18",
        },
        {
            "index": 1,
            "prediction": r"\boxed{5}",
            "reference": "#### 3",
        },
    ]

    result = evaluate_gsm8k_records(records)

    assert result["task"] == "gsm8k"
    assert result["num_examples"] == 2
    assert result["metrics"]["accuracy"] == 0.5
    assert result["metrics"]["correct"] == 1
    assert result["metrics"]["incorrect"] == 1
    assert result["samples"][0]["score"] == 1.0
    assert result["samples"][1]["score"] == 0.0


# @pytest.mark.parametrize(
#     ("prediction", "expected"),
#     [
#         # Index 3: 明确的自然语言最终答案
#         (
#             "So, James runs a total of **180 meters** each week.",
#             "180",
#         ),
#         # Index 37: 输出被截断，没有最终答案
#         (
#             "Since John cannot sell a fraction of a Lego set, he",
#             None,
#         ),
#         # Index 39: 最后的数字只是数学表达式中的系数
#         (
#             r"Total distance = 2T + T = 3T",
#             None,
#         ),
#         # Index 44: 明确表达负数结果
#         (
#             "Since the net profit is negative, it means Charlie incurs a loss of $160.00.",
#             "-160.00",
#         ),
#     ],
# )
# def test_extract_gsm8k_answer_without_markers(prediction, expected):
#     assert extract_gsm8k_answer(prediction) == expected
