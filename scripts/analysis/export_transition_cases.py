import argparse
import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

DEFAULT_RUNS = {
    "base": "experiments/runs/baseline_full/eval/gsm8k",
    "sft": "experiments/runs/sft_lora/eval/gsm8k",
    "grpo": "experiments/runs/grpo_gsm8k/eval/gsm8k",
}

DEFAULT_OUTPUT = "experiments/analysis/gsm8k_transition_cases.jsonl"


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_run(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (samples_by_id, predictions_by_id), keyed by normalized string ID."""
    evaluation = json.loads((root / "evaluation.json").read_text(encoding="utf-8"))
    samples = {str(sample["example_id"]): sample for sample in evaluation["samples"]}
    predictions = {
        str(row["index"]): row for row in read_jsonl(root / "predictions.jsonl")
    }

    missing_in_predictions = samples.keys() - predictions.keys()
    missing_in_samples = predictions.keys() - samples.keys()
    if missing_in_predictions or missing_in_samples:
        raise ValueError(
            f"{root}: sample IDs mismatch "
            f"(missing in predictions: {sorted(missing_in_predictions)}, "
            f"missing in samples: {sorted(missing_in_samples)})"
        )

    return samples, predictions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--expected-count", type=int, default=558)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    runs = {model: project_root / path for model, path in DEFAULT_RUNS.items()}
    output = args.output or project_root / DEFAULT_OUTPUT

    data = {model: load_run(root) for model, root in runs.items()}
    base_samples, base_predictions = data["base"]

    output.parent.mkdir(parents=True, exist_ok=True)

    counts: Counter[tuple[int, ...]] = Counter()
    written = 0

    with output.open("w", encoding="utf-8") as f:
        for sample_id in sorted(base_samples, key=int):
            scores = {model: int(data[model][0][sample_id]["score"]) for model in runs}
            pattern = tuple(scores[model] for model in runs)

            # Skip cases where every model agrees
            if len(set(pattern)) == 1:
                continue

            record: dict[str, Any] = {
                "example_id": sample_id,
                "pattern": pattern,
                "question": base_predictions[sample_id]["question"],
                "reference": base_predictions[sample_id]["reference"],
                "models": {},
            }

            for model in runs:
                sample = data[model][0][sample_id]
                prediction = data[model][1][sample_id]

                record["models"][model] = {
                    "score": sample["score"],
                    "prediction_extracted": sample["details"]["prediction_extracted"],
                    "reference_extracted": sample["details"]["reference_extracted"],
                    "prediction": prediction["prediction"],
                }

            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            counts[pattern] += 1
            written += 1

    print(f"Exported: {written}")
    print(f"Output: {output}")
    print("\nPatterns:")
    for pattern, count in counts.most_common():
        print(f"{pattern}: {count}")

    if args.expected_count is not None and written != args.expected_count:
        raise AssertionError(f"Expected {args.expected_count}, got {written}")

    print("\nPASS")


if __name__ == "__main__":
    main()

# uv run python - <<'PY'
# import json
# from collections import Counter
# from pathlib import Path
#
# runs = {
#     "base": Path("experiments/runs/baseline_full/eval/gsm8k"),
#     "sft": Path("experiments/runs/sft_lora/eval/gsm8k"),
#     "grpo": Path("experiments/runs/grpo_gsm8k/eval/gsm8k"),
# }
#
# data = {}
#
# for model, root in runs.items():
#     evaluation = json.loads((root / "evaluation.json").read_text())
#     samples = {}
#     for s in evaluation["samples"]:
#         sample_id = int(s["example_id"])
#         if sample_id in samples:
#             raise ValueError(f"{model}: duplicate example_id {sample_id}")
#         samples[sample_id] = s
#
#     with (root / "predictions.jsonl").open() as f:
#         predictions = {
#             row["index"]: row
#             for line in f
#             if line.strip()
#             for row in [json.loads(line)]
#         }
#
#     if set(samples) != set(predictions):
#         raise ValueError(f"{model}: sample IDs mismatch")
#
#     data[model] = (samples, predictions)
#
# output = Path("experiments/analysis/gsm8k_transition_cases.jsonl")
# output.parent.mkdir(parents=True, exist_ok=True)
#
# counts = Counter()
# written = 0
#
# with output.open("w") as f:
#     for sample_id in sorted(data["base"][0]):
#         scores = {
#             model: data[model][0][sample_id]["score"]
#             for model in runs
#         }
#         pattern = tuple(int(scores[m]) for m in runs)
#
#         if len(set(pattern)) == 1:
#             continue
#
#         record = {
#             "example_id": sample_id,
#             "pattern": pattern,
#             "question": data["base"][1][sample_id]["question"],
#             "reference": data["base"][1][sample_id]["reference"],
#             "models": {},
#         }
#
#         for model in runs:
#             sample = data[model][0][sample_id]
#             prediction = data[model][1][sample_id]
#
#             record["models"][model] = {
#                 "score": sample["score"],
#                 "prediction_extracted":
#                     sample["details"]["prediction_extracted"],
#                 "reference_extracted":
#                     sample["details"]["reference_extracted"],
#                 "prediction": prediction["prediction"],
#             }
#
#         f.write(json.dumps(record, ensure_ascii=False) + "\n")
#         counts[pattern] += 1
#         written += 1
#
# print(f"Exported: {written}")
# print(f"Output: {output}")
# print("\nPatterns:")
# for pattern, count in sorted(counts.items(), reverse=True):
#     print(f"{pattern}: {count}")
#
# assert written == 558, f"Expected 558, got {written}"
# print("\nPASS")
# PY
