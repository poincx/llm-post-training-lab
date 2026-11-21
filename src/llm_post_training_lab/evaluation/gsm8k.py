import re


def extract_gsm8k_answer(text: str) -> str | None:
    """Extract the final numerical answer from GSM8K text."""

    # 1. Prefer the official GSM8K answer marker.
    matches = re.findall(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if matches:
        return matches[-1].replace(",", "")

    # 2. Look for LaTeX boxed answers.
    matches = re.findall(
        r"\\boxed\{(-?[\d,]+(?:\.\d+)?)\}",
        text,
    )
    if matches:
        return matches[-1].replace(",", "")

    # 3. Look for explicit final-answer phrases.
    matches = re.findall(
        r"(?:final answer|the answer is|answer:)"
        r"\s*[:=]?\s*\$?\s*(-?[\d,]+(?:\.\d+)?)",
        text,
        re.IGNORECASE,
    )
    if matches:
        return matches[-1].replace(",", "")

    # 4. Fall back to the last number in the generated text.
    matches = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
    if matches:
        return matches[-1].replace(",", "")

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
