import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

from llm_post_training_lab.experiment_runs import RunLayout, get_git_state
from llm_post_training_lab.metadata import sha256_file
from llm_post_training_lab.utils.environment import collect_environment

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TASK_MODULES = {
    "gsm8k": ("infer_gsm8k", "score_gsm8k"),
    "ifeval": ("infer_ifeval", "score_ifeval"),
    "arc_easy": ("infer_arc_easy", "score_arc_easy"),
}


def _resolve_adapter(
    experiments_dir: Path,
    adapter_run_id: str | None,
) -> tuple[Path | None, str | None, str | None]:
    """Resolve an adapter run reference to (directory, source_run_id, sha256)."""
    if adapter_run_id is None:
        return None, None, None

    source_layout = RunLayout(experiments_dir, adapter_run_id)
    source_metadata = source_layout.load_metadata()
    if source_metadata is None:
        raise FileNotFoundError(
            f"Adapter source run metadata not found: {source_layout.metadata_path}"
        )

    source_adapter = source_metadata.get("adapter")
    if not isinstance(source_adapter, dict):
        raise TypeError(
            f"Run {adapter_run_id!r} has no adapter to evaluate "
            f"(kind={source_metadata.get('kind')!r})"
        )

    path_value = source_adapter.get("path")
    sha_value = source_adapter.get("sha256")
    if not isinstance(path_value, str) or not path_value:
        raise ValueError(
            f"Run {adapter_run_id!r} does not store a local adapter path; "
            "evaluate the original training run or resolve its source first."
        )
    if not isinstance(sha_value, str) or not sha_value:
        raise ValueError(f"Run {adapter_run_id!r} adapter is missing sha256")

    adapter_file = (source_layout.run_dir / path_value).resolve()
    if not adapter_file.is_relative_to(source_layout.run_dir.resolve()):
        raise ValueError(
            f"Adapter path escapes source run directory: {path_value!r}"
        )
    if not adapter_file.is_file():
        raise FileNotFoundError(f"Adapter file not found: {adapter_file}")
    actual_sha = sha256_file(adapter_file)
    if actual_sha != sha_value:
        raise ValueError(
            f"Adapter sha256 mismatch for run {adapter_run_id!r}: "
            f"metadata has {sha_value}, actual {actual_sha}"
        )

    adapter_dir = adapter_file.parent
    if not (adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(
            f"Adapter config not found next to adapter: {adapter_dir}"
        )
    return adapter_dir, adapter_run_id, sha_value


def _validate_existing_metadata(
    existing: dict | None,
    *,
    run_id: str,
    adapter_run_id: str | None,
    adapter_sha: str | None,
    model_id: str,
    dry_run: bool = False,
) -> None:
    if existing is None:
        if adapter_run_id == run_id:
            raise FileNotFoundError(
                f"Training metadata not found for run {run_id!r}; "
                "run training before evaluating its adapter."
            )
        return

    kind = existing.get("kind")
    base_model = existing.get("base_model")
    if isinstance(base_model, dict) and base_model.get("id") != model_id:
        raise ValueError(
            f"Config model.id {model_id!r} does not match metadata "
            f"base_model.id {base_model.get('id')!r} for run {run_id!r}"
        )

    evaluation = existing.get("evaluation")
    existing_tasks = (
        evaluation.get("tasks") if isinstance(evaluation, dict) else None
    )
    if existing_tasks and not dry_run:
        tasks_label = (
            ", ".join(str(task) for task in existing_tasks)
            if isinstance(existing_tasks, list)
            else str(existing_tasks)
        )
        raise FileExistsError(
            f"Run {run_id!r} already contains evaluation results "
            f"({tasks_label}) and is immutable; create a new run_id for "
            "another evaluation."
        )

    if adapter_run_id is None:
        if kind != "baseline":
            raise ValueError(
                f"Existing run {run_id!r} has kind={kind!r}; a baseline config "
                "cannot write into it"
            )
        return

    adapter = existing.get("adapter")
    if not isinstance(adapter, dict):
        raise TypeError(f"Existing run {run_id!r} has no adapter metadata")
    if adapter_run_id == run_id:
        if kind not in {"sft", "grpo"}:
            raise ValueError(
                f"Run {run_id!r} has kind={kind!r}; expected sft or grpo when "
                "evaluating its own adapter"
            )
        if adapter.get("sha256") != adapter_sha:
            raise ValueError(
                f"Adapter sha256 for run {run_id!r} does not match metadata"
            )
        return

    if kind != "eval_only":
        raise ValueError(
            f"Evaluating adapter from {adapter_run_id!r} into run {run_id!r} "
            f"requires a new run_id (existing kind={kind!r})"
        )
    if adapter.get("source_run_id") != adapter_run_id:
        raise ValueError(
            f"Run {run_id!r} already references adapter run "
            f"{adapter.get('source_run_id')!r}, not {adapter_run_id!r}"
        )
    if adapter.get("sha256") != adapter_sha:
        raise ValueError(
            f"Adapter sha256 for run {run_id!r} does not match source run "
            f"{adapter_run_id!r}"
        )


def _base_model_metadata(
    task_results: dict,
    *,
    model_id: str,
    configured_revision: str | None,
) -> dict:
    resolved_revision = next(
        (
            metadata.get("model_revision")
            for metadata in task_results.values()
            if metadata.get("model_revision")
        ),
        configured_revision,
    )
    resolved_revision_source = next(
        (
            metadata.get("model_revision_source")
            for metadata in task_results.values()
            if metadata.get("model_revision_source")
        ),
        "runtime_config" if configured_revision else "not_captured",
    )
    resolved_model_path = next(
        (
            metadata.get("model_path")
            for metadata in task_results.values()
            if metadata.get("model_path")
        ),
        None,
    )
    base_model = {
        "id": model_id,
        "revision": resolved_revision,
        "revision_source": resolved_revision_source,
    }
    if resolved_model_path is not None:
        base_model["path"] = resolved_model_path
    return base_model


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description="Run the configured LLM evaluation pipeline."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/eval/baseline.yaml"),
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Override experiment.run_id from the config (new id for eval-only reruns).",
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
    args = parser.parse_args(argv)

    project_root = PROJECT_ROOT
    config_path = (project_root / args.config).resolve()
    with config_path.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)

    experiment_config = config["experiment"]
    model_config = config["model"]
    run_id = args.run_id or experiment_config.get("run_id")
    if not run_id:
        raise ValueError(
            "experiment.run_id must be set in the config or provided with --run-id"
        )

    experiments_dir = project_root / "experiments"
    layout = RunLayout(experiments_dir, run_id)

    if model_config.get("adapter_id") is not None:
        raise ValueError(
            "model.adapter_id is no longer supported; use model.adapter_run_id "
            "to reference a formal run under experiments/runs/"
        )
    adapter_run_id = model_config.get("adapter_run_id")
    if adapter_run_id is not None and not isinstance(adapter_run_id, str):
        raise ValueError("model.adapter_run_id must be a string")

    adapter_dir, _, adapter_sha = _resolve_adapter(
        experiments_dir, adapter_run_id
    )
    existing_metadata = layout.load_metadata()
    _validate_existing_metadata(
        existing_metadata,
        run_id=run_id,
        adapter_run_id=adapter_run_id,
        adapter_sha=adapter_sha,
        model_id=model_config["id"],
        dry_run=args.dry_run,
    )

    if args.dry_run and isinstance(existing_metadata, dict):
        evaluation = existing_metadata.get("evaluation")
        if isinstance(evaluation, dict) and evaluation.get("tasks"):
            print(
                "Note: this run already contains evaluation results; executing "
                "these commands would be rejected. Use a new --run-id."
            )

    config_entry = None
    if not args.dry_run:
        layout.ensure_dirs()
        config_entry = layout.snapshot_config(config_path, "eval")

    model_id = model_config["id"]
    model_revision = model_config.get("revision")
    model_dtype = model_config["dtype"]
    device_map = model_config["device_map"]
    sample_size = config["evaluation"]["sample_size"]
    seed = config["evaluation"]["seed"]
    tasks = config["evaluation"]["tasks"]

    if adapter_dir is not None:
        try:
            adapter_arg = adapter_dir.relative_to(project_root).as_posix()
        except ValueError:
            adapter_arg = str(adapter_dir)
    else:
        adapter_arg = None

    task_results = {}

    for task_name, (infer_module, score_module) in TASK_MODULES.items():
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

        output_dir = layout.task_dir(task_name)

        if not data_file.exists():
            raise FileNotFoundError(f"Dataset file not found: {data_file}")

        prediction_file = output_dir / "predictions.jsonl"

        if (
            prediction_file.exists()
            and not args.overwrite
            and not args.dry_run
        ):
            raise FileExistsError(
                f"{prediction_file} already exists. "
                "Use --overwrite to regenerate predictions."
            )

        infer_command = [
            sys.executable,
            "-m",
            f"scripts.eval.{infer_module}",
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
            "--dtype",
            str(model_dtype),
            "--device-map",
            str(device_map),
            "--seed",
            str(seed),
        ]

        if model_revision:
            infer_command.extend(["--revision", str(model_revision)])

        if generation.get("repetition_penalty") is not None:
            infer_command.extend(
                ["--repetition-penalty", str(generation["repetition_penalty"])]
            )

        if adapter_arg:
            infer_command.extend(["--adapter-id", adapter_arg])

        score_command = [
            sys.executable,
            "-m",
            f"scripts.eval.{score_module}",
            "--output-dir",
            str(output_dir),
        ]

        for command in (infer_command, score_command):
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
        for task_name in task_results:
            metrics_file = layout.task_dir(task_name) / "metrics.json"
            if not metrics_file.is_file():
                raise FileNotFoundError(
                    f"Task metrics not found after scoring: {metrics_file}"
                )

        base_model = _base_model_metadata(
            task_results,
            model_id=model_id,
            configured_revision=model_revision,
        )
        if existing_metadata is None:
            kind = "baseline" if adapter_run_id is None else "eval_only"
            adapter_entry = (
                None
                if adapter_run_id is None
                else {
                    "source_run_id": adapter_run_id,
                    "sha256": adapter_sha,
                }
            )
            metadata = layout.create_metadata(
                kind=kind,
                base_model=base_model,
                environment=collect_environment(),
                git=get_git_state(project_root),
                configs=[config_entry],
                adapter=adapter_entry,
                evaluation={
                    "tasks": sorted(task_results),
                    "sample_size": sample_size,
                },
            )
        else:
            metadata = existing_metadata
            layout.merge_config(metadata, config_entry)
            layout.merge_evaluation(
                metadata,
                sorted(task_results),
                sample_size=sample_size,
            )
            if not metadata.get("base_model"):
                metadata["base_model"] = base_model

        layout.collect_artifacts(metadata, layout.eval_dir)
        layout.write_summary(metadata)
        layout.write_metadata(metadata)
        layout.ensure_readme_stub(
            kind=metadata["kind"],
            base_model_id=model_id,
            description=experiment_config.get("description"),
        )
        print(f"\nRun metadata saved to: {layout.metadata_path}")

    print("\nEvaluation pipeline completed.")


if __name__ == "__main__":
    main()
