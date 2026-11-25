import argparse
import json
from pathlib import Path

from llm_post_training_lab.evaluation.arc_easy import evaluate_arc_easy_records


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Experiment task directory.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]

    experiment_dir = (
        args.output_dir
        if args.output_dir is not None
        else project_root / "experiments/baseline_050/arc_easy"
    )

    input_path = experiment_dir / "predictions.jsonl"
    output_path = experiment_dir / "evaluation.json"

    records = load_jsonl(input_path)
    result = evaluate_arc_easy_records(records)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    metrics = result["metrics"]

    print(f"Task: {result['task']}")
    print(f"Total: {result['num_examples']}")
    print(f"Accuracy: {metrics['accuracy']:.2%}")
    print(f"Correct: {int(metrics['correct'])}")
    print(f"Incorrect: {int(metrics['incorrect'])}")
    print(f"Unparsed: {int(metrics['unparsed'])}")

    print(f"\nSaved evaluation to {output_path}")


if __name__ == "__main__":
    main()
