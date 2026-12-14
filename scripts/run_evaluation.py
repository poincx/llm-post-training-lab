import argparse
import json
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
    adapter_id = config["model"].get("adapter_id")
    sample_size = config["evaluation"]["sample_size"]
    tasks = config["evaluation"]["tasks"]

    task_results = {}
    experiment_dir = project_root / config["experiment"]["output_dir"]

    for task_name, (infer_script, evaluate_script) in TASK_SCRIPTS.items():
        task_config = tasks.get(task_name, {})

        if not task_config.get("enabled", False):
            print(f"\nSkipping disabled task: {task_name}")
            continue

        generation = task_config.get("generation")

        if generation.get("do_sample", False):
            raise ValueError(f"{task_name}: do_sample=true is not supported yet.")

        data_dir = project_root / "data" / task_name

        if sample_size == 0:
            data_file = data_dir / "test-all.jsonl"
        else:
            data_file = data_dir / f"test-{sample_size}.jsonl"

        output_dir = project_root / config["experiment"]["output_dir"] / task_name

        if not data_file.exists():
            raise FileNotFoundError(f"Dataset file not found: {data_file}")

        prediction_file = output_dir / "predictions.jsonl"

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
            "--data-file",
            str(data_file),
            "--output-dir",
            str(output_dir),
            "--max-new-tokens",
            str(generation["max_new_tokens"]),
        ]

        if generation.get("repetition_penalty") is not None:
            infer_command.extend(
                ["--repetition-penalty", str(generation["repetition_penalty"])]
            )

        if adapter_id:
            infer_command.extend(["--adapter-id", adapter_id])

        evaluate_command = [
            sys.executable,
            str(project_root / "scripts" / evaluate_script),
            "--output-dir",
            str(output_dir),
        ]

        for command in (infer_command, evaluate_command):
            print("\n$", " ".join(command))

            if not args.dry_run:
                subprocess.run(
                    command,
                    cwd=project_root,
                    check=True,
                )

                if command == infer_command:
                    metadata_file = output_dir / "run_metadata.json"

                    if not metadata_file.exists():
                        raise FileNotFoundError(
                            f"Run metadata not found: {metadata_file}"
                        )

                    with metadata_file.open(encoding="utf-8") as f:
                        metadata = json.load(f)

                    task_results[task_name] = metadata

                    print(f"\n{task_name} runtime summary:")
                    print(f"  Model loading: {metadata['model_load_seconds']} s")
                    print(f"  Inference: {metadata['inference_seconds']} s")
                    print(f"  Total: {metadata['total_seconds']} s")
                    print(f"  Peak GPU memory: {metadata['peak_gpu_memory_mb']} MB")

    if not args.dry_run:
        experiment_metadata = {
            "experiment_name": config["experiment"]["name"],
            "model_id": model_id,
            "adapter_id": adapter_id,
            "sample_size": sample_size,
            "tasks": task_results,
        }

        metadata_file = experiment_dir / "experiment_metadata.json"
        metadata_file.write_text(
            json.dumps(experiment_metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    print("\nEvaluation pipeline completed.")


if __name__ == "__main__":
    main()
