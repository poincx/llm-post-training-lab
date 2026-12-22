# import json
# from pathlib import Path
#
# from llm_post_training_lab.evaluation.gsm8k import (
#     extract_gsm8k_answer,
#     normalize_answer,
# )
#
#
# def main():
#     project_root = Path(__file__).resolve().parents[2]
#
#     experiment_dir = project_root / "experiments/scratch/gsm8k"
#     prediction_file = experiment_dir / "predictions.jsonl"
#
#     results = []
#
#     with prediction_file.open(encoding="utf-8") as f:
#         for line in f:
#             record = json.loads(line)
#
#             predicted = extract_gsm8k_answer(record["prediction"])
#             reference = extract_gsm8k_answer(record["reference"])
#
#             is_correct = (
#                 predicted is not None
#                 and reference is not None
#                 and normalize_answer(predicted) == normalize_answer(reference)
#             )
#
#             results.append(
#                 {
#                     "index": record["index"],
#                     "predicted_answer": predicted,
#                     "reference_answer": reference,
#                     "correct": is_correct,
#                 }
#             )
#
#     total = len(results)
#     correct = sum(item["correct"] for item in results)
#     accuracy = correct / total if total else 0.0
#
#     metrics = {
#         "dataset": "GSM8K",
#         "num_examples": total,
#         "correct": correct,
#         "incorrect": total - correct,
#         "accuracy": accuracy,
#         "results": results,
#     }
#
#     output_file = experiment_dir / "metrics.json"
#
#     with output_file.open("w", encoding="utf-8") as f:
#         json.dump(metrics, f, ensure_ascii=False, indent=2)
#
#     print(f"Total: {total}")
#     print(f"Correct: {correct}")
#     print(f"Incorrect: {total - correct}")
#     print(f"Accuracy: {accuracy:.2%}")
#     print(f"Saved to: {output_file}")
#
#
# if __name__ == "__main__":
#     main()

# 以上是 M0 时期的代码


import argparse
import json
from pathlib import Path

from llm_post_training_lab.evaluation.gsm8k import evaluate_gsm8k_records
from llm_post_training_lab.experiment_runs import write_task_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Experiment task directory.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]

    experiment_dir = (
        args.output_dir
        if args.output_dir is not None
        else project_root / "experiments/scratch/gsm8k"
    )
    prediction_file = experiment_dir / "predictions.jsonl"

    with prediction_file.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    result = evaluate_gsm8k_records(records)

    output_file = experiment_dir / "evaluation.json"

    with output_file.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    metrics_file = write_task_metrics(experiment_dir, result)

    print(f"Task: {result['task']}")
    print(f"Total: {result['num_examples']}")
    print(f"Accuracy: {result['metrics']['accuracy']:.2%}")
    print(f"Saved to: {output_file}")
    print(f"Metrics saved to: {metrics_file}")


if __name__ == "__main__":
    main()
