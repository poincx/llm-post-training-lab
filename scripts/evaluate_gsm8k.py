import json
from pathlib import Path

from llm_post_training_lab.evaluation.gsm8k import (
    extract_gsm8k_answer,
    normalize_answer,
)


def main():
    project_root = Path(__file__).resolve().parents[1]

    experiment_dir = project_root / "experiments/baseline_050"
    prediction_file = experiment_dir / "predictions.jsonl"

    results = []

    with prediction_file.open(encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)

            predicted = extract_gsm8k_answer(record["prediction"])
            reference = extract_gsm8k_answer(record["reference"])

            is_correct = (
                predicted is not None
                and reference is not None
                and normalize_answer(predicted) == normalize_answer(reference)
            )

            results.append(
                {
                    "index": record["index"],
                    "predicted_answer": predicted,
                    "reference_answer": reference,
                    "correct": is_correct,
                }
            )

    total = len(results)
    correct = sum(item["correct"] for item in results)
    accuracy = correct / total if total else 0.0

    metrics = {
        "dataset": "GSM8K",
        "num_examples": total,
        "correct": correct,
        "incorrect": total - correct,
        "accuracy": accuracy,
        "results": results,
    }

    output_file = experiment_dir / "metrics.json"

    with output_file.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(f"Total: {total}")
    print(f"Correct: {correct}")
    print(f"Incorrect: {total - correct}")
    print(f"Accuracy: {accuracy:.2%}")
    print(f"Saved to: {output_file}")


if __name__ == "__main__":
    main()
