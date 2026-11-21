import argparse
import subprocess
import sys
from pathlib import Path

import yaml

TASK_SCRIPTS = {
    "gsm8k": ("infer_gsm8k.py", "evaluate_gsm8k.py"),
    "ifeval": ("infer_ifeval.py", "evaluate_ifeval.py"),
    "arc_easy": ("infer_arc_easy.py", "evaluate_arc_easy.py"),
}


def main():
    parser = argparse.ArgumentParser(
        description="Run the configured LLM evaluation pipeline."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/baseline.yaml"),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing them.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing prediction files.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    config_path = (project_root / args.config).resolve()

    with config_path.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)

    model_id = config["model"]["id"]
    sample_size = config["evaluation"]["sample_size"]
    tasks = config["evaluation"]["tasks"]

    for task_name, (infer_script, evaluate_script) in TASK_SCRIPTS.items():
        task_config = tasks.get(task_name, {})

        if not task_config.get("enabled", False):
            print(f"\nSkipping disabled task: {task_name}")
            continue

        generation = task_config.get("generation")

        if generation.get("do_sample", False):
            raise ValueError(f"{task_name}: do_sample=true is not supported yet.")

        prediction_file = (
            project_root
            / "experiments"
            / "baseline_050"
            / task_name
            / "predictions.jsonl"
        )

        if prediction_file.exists() and not args.overwrite and not args.dry_run:
            raise FileExistsError(
                f"{prediction_file} already exists. "
                "Use --overwrite to regenerate predictions."
            )

        infer_command = [
            sys.executable,
            str(project_root / "scripts" / infer_script),
            "--model-id",
            model_id,
            "--limit",
            str(sample_size),
            "--max-new-tokens",
            str(generation["max_new_tokens"]),
        ]

        evaluate_command = [
            sys.executable,
            str(project_root / "scripts" / evaluate_script),
        ]

        for command in (infer_command, evaluate_command):
            print("\n$", " ".join(command))

            if not args.dry_run:
                subprocess.run(
                    command,
                    cwd=project_root,
                    check=True,
                )

    print("\nEvaluation pipeline completed.")


if __name__ == "__main__":
    main()
