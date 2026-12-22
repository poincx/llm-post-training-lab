import argparse
import json
from pathlib import Path

from llm_post_training_lab.evaluation.ifeval import evaluate_ifeval_records
from llm_post_training_lab.experiment_runs import write_task_metrics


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

    project_root = Path(__file__).resolve().parents[2]

    experiment_dir = (
        args.output_dir
        if args.output_dir is not None
        else project_root / "experiments/scratch/ifeval"
    )

    input_path = experiment_dir / "predictions.jsonl"
    output_path = experiment_dir / "evaluation.json"

    records = load_jsonl(input_path)
    result = evaluate_ifeval_records(records)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    metrics_file = write_task_metrics(experiment_dir, result)
    metrics = result["metrics"]

    print(f"Task: {result['task']}")
    print(f"Total prompts: {result['num_examples']}")
    print(
        f"Prompt-level strict accuracy: {metrics['prompt_level_strict_accuracy']:.2%}"
    )
    print(
        "Instruction-level strict accuracy: "
        f"{metrics['instruction_level_strict_accuracy']:.2%}"
    )
    print(f"Prompt-level loose accuracy: {metrics['prompt_level_loose_accuracy']:.2%}")
    print(
        "Instruction-level loose accuracy: "
        f"{metrics['instruction_level_loose_accuracy']:.2%}"
    )

    print(f"\nSaved evaluation to {output_path}")
    print(f"Metrics saved to: {metrics_file}")


if __name__ == "__main__":
    main()
