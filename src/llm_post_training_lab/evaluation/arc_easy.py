import re
from typing import Any

from llm_post_training_lab.evaluation.schema import (
    EvaluationResult,
    EvaluationSample,
)


def extract_arc_answer(response: str) -> str | None:
    """Extract an answer label (A-D) from model output."""

    text = response.strip()

    # Match outputs such as "B", "B.", or "B. breathing mask".
    match = re.match(r"^\s*([A-D])(?:\s*[.):\-]|\s*$)", text, re.IGNORECASE)
    if match:
        return match.group(1).upper()

    # Match outputs such as "The answer is B".
    match = re.search(
        r"\banswer\s*(?:is|:)\s*([A-D])\b",
        text,
        re.IGNORECASE,
    )
    if match:
        return match.group(1).upper()

    return None


def evaluate_arc_easy_records(
    records: list[dict[str, Any]],
) -> EvaluationResult:
    """Evaluate ARC-Easy predictions."""

    if not records:
        raise ValueError("ARC-Easy records cannot be empty.")

    samples: list[EvaluationSample] = []
    correct = 0

    for record in records:
        predicted = extract_arc_answer(record["response"])
        reference = record["answer_key"].upper()

        is_correct = predicted == reference

        if is_correct:
            correct += 1

        samples.append(
            {
                "example_id": str(record["example_id"]),
                "prediction": record["response"],
                "reference": reference,
                "score": float(is_correct),
                "details": {
                    "predicted_key": predicted,
                    "answer_key": reference,
                    "is_correct": is_correct,
                },
            }
        )

    total = len(samples)

    return {
        "task": "arc_easy",
        "num_examples": total,
        "metrics": {
            "accuracy": correct / total,
            "correct": float(correct),
            "incorrect": float(total - correct),
            "unparsed": float(
                sum(sample["details"]["predicted_key"] is None for sample in samples)
            ),
        },
        "samples": samples,
    }
