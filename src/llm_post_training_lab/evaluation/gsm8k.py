import re
from decimal import Decimal, InvalidOperation

_CORE = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"  # 必须以数字开头
_NUM = rf"[-−]?[ \t]*\\?\$?[ \t]*{_CORE}"  # 允许 -、$、\$、−


def _clean(s: str) -> str | None:
    s = re.sub(r"[\s,$\\]", "", s).replace("−", "-")
    try:
        d = Decimal(s)
    except InvalidOperation:
        return None
    if d == d.to_integral_value():
        return str(int(d))  # 18.00 -> "18"
    return format(d.normalize(), "f")


def _last_boxed(text: str) -> str | None:
    """取最后一个 \\boxed{...} 的内容（支持嵌套花括号）。"""
    key = "\\boxed{"
    idx = text.rfind(key)
    if idx == -1:
        return None
    start = i = idx + len(key)
    depth = 1
    while i < len(text) and depth:
        depth += (text[i] == "{") - (text[i] == "}")
        i += 1
    return text[start : i - 1] if depth == 0 else None


def extract_gsm8k_answer(text: str) -> str | None:
    # 1. 官方 #### 标记：数字必须独占一行，避免匹配 "#### 1. Step"
    m = re.findall(rf"^[ \t]*####[ \t]*({_NUM})[ \t]*\.?[ \t]*$", text, re.MULTILINE)
    if m:
        return _clean(m[-1])

    # 2. \boxed{}：只接受内容本身是一个完整数字
    boxed = _last_boxed(text)
    if boxed is not None:
        m = re.fullmatch(rf"[ \t]*({_NUM})[ \t]*", boxed)
        if m:
            return _clean(m.group(1))
        return None

    # 3. 明确的最终答案短语
    m = re.findall(
        rf"(?:final answer|answer)(?:\s+is)?\s*[:=]?\s*\**\s*({_NUM})",
        text,
        re.IGNORECASE,
    )
    if m:
        return _clean(m[-1])

    # 4. 兜底：最后一个数字
    m = re.findall(rf"(?<![\w.,])[-−]?\$?{_CORE}", text)
    if m:
        return _clean(m[-1])
    return None


def normalize_answer(answer: str | None) -> str | None:
    """Normalize a numeric answer for comparison."""
    if answer is None:
        return None

    answer = answer.strip().replace(",", "")

    try:
        value = float(answer)
    except ValueError:
        return None

    if not value.is_integer():
        return str(value)

    return str(int(value))


def gsm8k_exact_match(prediction: str, reference: str) -> bool:
    """Compare a model prediction with a GSM8K reference answer."""
    predicted_answer = extract_gsm8k_answer(prediction)
    reference_answer = extract_gsm8k_answer(reference)

    if reference_answer is None:
        raise ValueError("Could not extract the reference answer.")

    return (
        normalize_answer(predicted_answer) == normalize_answer(reference_answer)
        and predicted_answer is not None
    )


def evaluate_gsm8k(
    predictions: list[str],
    references: list[str],
) -> dict:
    """Evaluate a batch of GSM8K predictions."""
    if len(predictions) != len(references):
        raise ValueError("Predictions and references must have equal length.")

    if not references:
        raise ValueError("References cannot be empty.")

    results = [
        gsm8k_exact_match(pred, ref) for pred, ref in zip(predictions, references)
    ]

    correct = sum(results)
    total = len(results)

    return {
        "correct": correct,
        "total": total,
        "accuracy": correct / total,
        "results": results,
    }


from typing import Any

from llm_post_training_lab.evaluation.schema import (
    EvaluationResult,
    EvaluationSample,
)


def evaluate_gsm8k_records(
    records: list[dict[str, Any]],
) -> EvaluationResult:
    """Evaluate GSM8K prediction records using the unified schema."""

    samples: list[EvaluationSample] = []

    for record in records:
        predicted = extract_gsm8k_answer(record["prediction"])
        reference = extract_gsm8k_answer(record["reference"])

        is_correct = (
            predicted is not None
            and reference is not None
            and normalize_answer(predicted) == normalize_answer(reference)
        )

        samples.append(
            {
                "example_id": str(record["index"]),
                "prediction": predicted or "",
                "reference": reference or "",
                "score": float(is_correct),
                "details": {
                    "prediction_extracted": predicted,
                    "reference_extracted": reference,
                },
            }
        )

    total = len(samples)
    correct = sum(sample["score"] for sample in samples)

    return {
        "task": "gsm8k",
        "num_examples": total,
        "metrics": {
            "accuracy": correct / total if total else 0.0,
            "correct": correct,
            "incorrect": total - correct,
        },
        "samples": samples,
    }
