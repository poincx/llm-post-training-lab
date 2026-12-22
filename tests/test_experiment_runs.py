import json
import subprocess
from pathlib import Path

import pytest
import yaml

from llm_post_training_lab.experiment_runs import (
    RunLayout,
    get_git_state,
    write_task_metrics,
)
from scripts.utils.validate_experiments import validate_experiments


def _write_config(path: Path, payload: str = "evaluation:\n  sample_size: 50\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")
    return path


def test_snapshot_config_is_immutable(tmp_path: Path):
    layout = RunLayout(tmp_path / "experiments", "run_001")
    config = _write_config(tmp_path / "source.yaml")

    first = layout.snapshot_config(config, "eval")
    second = layout.snapshot_config(config, "eval")

    assert first == second
    assert first["path"] == "config/eval.yaml"
    assert (layout.run_dir / "config/eval.yaml").read_bytes() == config.read_bytes()

    config.write_text("changed: true\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Create a new run_id"):
        layout.snapshot_config(config, "eval")


def test_layout_generates_valid_run_metadata_and_summary(tmp_path: Path):
    experiments_dir = tmp_path / "experiments"
    layout = RunLayout(experiments_dir, "20261217_base_001")
    config = _write_config(tmp_path / "eval.yaml")
    config_entry = layout.snapshot_config(config, "eval")

    metadata = layout.create_metadata(
        kind="baseline",
        base_model={
            "id": "Qwen/Qwen3-0.6B-Base",
            "revision": "a" * 40,
            "revision_source": "runtime_config",
        },
        environment={"python_version": "3.14.10"},
        git={"commit": "b" * 40, "dirty": False},
        configs=[config_entry],
        adapter=None,
        evaluation={"tasks": ["gsm8k"], "sample_size": 50},
    )
    layout.ensure_readme_stub(kind="baseline", base_model_id="Qwen/Qwen3-0.6B-Base")

    task_dir = layout.task_dir("gsm8k")
    write_task_metrics(
        task_dir,
        {
            "task": "gsm8k",
            "num_examples": 2,
            "metrics": {"accuracy": 0.5},
        },
    )
    (task_dir / "predictions.jsonl").write_text("{}\n", encoding="utf-8")
    (task_dir / "evaluation.json").write_text("{}\n", encoding="utf-8")

    layout.collect_artifacts(metadata, layout.eval_dir)
    layout.write_summary(metadata)
    layout.write_metadata(metadata)

    artifact_paths = {entry["path"] for entry in metadata["artifacts"]}
    assert "eval/gsm8k/metrics.json" not in artifact_paths
    assert "eval/gsm8k/predictions.jsonl" in artifact_paths
    assert "eval/gsm8k/evaluation.json" in artifact_paths

    with pytest.raises(ValueError, match="committed evidence"):
        layout.record_artifact(metadata, task_dir / "metrics.json")

    summary = json.loads(layout.summary_path.read_text(encoding="utf-8"))
    assert summary["tasks"]["gsm8k"]["metrics"]["accuracy"] == 0.5

    result = validate_experiments(experiments_dir)
    assert result.errors == []
    assert result.warnings == []
    assert result.checked_runs == 1


def test_get_git_state_returns_commit_and_dirty_flag(monkeypatch):
    outputs = iter(
        [
            subprocess.CompletedProcess([], 0, "a" * 40 + "\n", ""),
            subprocess.CompletedProcess([], 0, " M scripts/eval/run.py\n", ""),
        ]
    )
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: next(outputs))

    result = get_git_state(Path("/tmp"))

    assert result == {"commit": "a" * 40, "dirty": True}


def test_eval_run_creates_baseline_run_metadata(tmp_path: Path, monkeypatch):
    project_root = tmp_path
    config_path = project_root / "configs/eval/baseline.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(
        yaml.safe_dump(
            {
                "experiment": {
                    "name": "baseline_50",
                    "run_id": "baseline_50",
                },
                "model": {
                    "id": "Qwen/Qwen3-0.6B-Base",
                    "revision": "a" * 40,
                    "dtype": "bfloat16",
                    "device_map": "auto",
                },
                "evaluation": {
                    "sample_size": 50,
                    "seed": 42,
                    "tasks": {
                        "gsm8k": {
                            "enabled": True,
                            "generation": {
                                "max_new_tokens": 16,
                                "do_sample": False,
                            },
                        }
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    data_file = project_root / "data/gsm8k/test-50.jsonl"
    data_file.parent.mkdir(parents=True)
    data_file.write_text("{}\n", encoding="utf-8")

    from scripts.eval import run as eval_run

    monkeypatch.setattr(eval_run, "PROJECT_ROOT", project_root)
    monkeypatch.setattr(
        eval_run,
        "get_git_state",
        lambda root=None: {"commit": "b" * 40, "dirty": False},
    )
    monkeypatch.setattr(
        eval_run,
        "collect_environment",
        lambda: {"python_version": "3.14.10"},
    )

    def fake_run(command, cwd=None, check=None):
        output_dir = Path(command[command.index("--output-dir") + 1])
        output_dir.mkdir(parents=True, exist_ok=True)
        if "scripts.eval.infer_gsm8k" in command:
            (output_dir / "predictions.jsonl").write_text("{}\n", encoding="utf-8")
            (output_dir / "run_metadata.json").write_text(
                json.dumps(
                    {
                        "model_revision": "a" * 40,
                        "model_revision_source": "runtime_config",
                        "model_load_seconds": 0.1,
                        "inference_seconds": 0.2,
                        "total_seconds": 0.3,
                        "peak_gpu_memory_mb": 10.0,
                    }
                ),
                encoding="utf-8",
            )
        else:
            (output_dir / "evaluation.json").write_text("{}", encoding="utf-8")
            (output_dir / "metrics.json").write_text(
                json.dumps(
                    {
                        "task": "gsm8k",
                        "num_examples": 50,
                        "metrics": {"accuracy": 0.5},
                    }
                ),
                encoding="utf-8",
            )
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(eval_run.subprocess, "run", fake_run)

    eval_run.main(["--config", "configs/eval/baseline.yaml"])

    run_dir = project_root / "experiments/runs/baseline_50"
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["kind"] == "baseline"
    assert metadata["adapter"] is None
    assert metadata["configs"] == [
        {
            "path": "config/eval.yaml",
            "sha256": metadata["configs"][0]["sha256"],
        }
    ]
    assert metadata["evaluation"]["tasks"] == ["gsm8k"]
    artifact_paths = {entry["path"] for entry in metadata["artifacts"]}
    assert "eval/gsm8k/predictions.jsonl" in artifact_paths
    assert "eval/gsm8k/metrics.json" not in artifact_paths
    assert (run_dir / "summary.json").is_file()
    assert (run_dir / "README.md").is_file()

    result = validate_experiments(project_root / "experiments")
    assert result.errors == []
    assert result.warnings == []


def test_eval_run_creates_eval_only_run_with_adapter_reference(
    tmp_path: Path, monkeypatch
):
    project_root = tmp_path
    experiments_dir = project_root / "experiments"

    source_layout = RunLayout(experiments_dir, "grpo_src")
    source_config = _write_config(project_root / "source_config.yaml")
    source_config_entry = source_layout.snapshot_config(source_config, "train")
    source_layout.train_dir.mkdir(parents=True)
    adapter_file = source_layout.train_dir / "adapter_model.safetensors"
    adapter_file.write_bytes(b"adapter weights")
    (source_layout.train_dir / "adapter_config.json").write_text(
        "{}\n", encoding="utf-8"
    )
    source_metadata = source_layout.create_metadata(
        kind="grpo",
        base_model={
            "id": "Qwen/Qwen3-0.6B-Base",
            "revision": "a" * 40,
            "revision_source": "runtime_config",
        },
        environment={"python_version": "3.14.10"},
        git={"commit": "b" * 40, "dirty": False},
        configs=[source_config_entry],
        adapter={
            "path": "train/adapter_model.safetensors",
            "sha256": "c" * 64,
        },
        evaluation={"tasks": ["gsm8k"], "sample_size": 50},
    )
    import hashlib

    adapter_sha = hashlib.sha256(adapter_file.read_bytes()).hexdigest()
    source_metadata["adapter"]["sha256"] = adapter_sha
    write_task_metrics(
        source_layout.task_dir("gsm8k"),
        {"task": "gsm8k", "num_examples": 1, "metrics": {"accuracy": 1.0}},
    )
    source_layout.collect_artifacts(source_metadata, source_layout.train_dir)
    source_layout.write_summary(source_metadata)
    source_layout.write_metadata(source_metadata)
    source_layout.ensure_readme_stub(
        kind="grpo", base_model_id="Qwen/Qwen3-0.6B-Base"
    )

    config_path = project_root / "configs/eval/grpo.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(
        yaml.safe_dump(
            {
                "experiment": {
                    "name": "grpo_eval_rp11",
                    "run_id": "grpo_eval_rp11",
                },
                "model": {
                    "id": "Qwen/Qwen3-0.6B-Base",
                    "revision": "a" * 40,
                    "adapter_run_id": "grpo_src",
                    "dtype": "bfloat16",
                    "device_map": "auto",
                },
                "evaluation": {
                    "sample_size": 50,
                    "seed": 42,
                    "tasks": {
                        "gsm8k": {
                            "enabled": True,
                            "generation": {
                                "max_new_tokens": 16,
                                "do_sample": False,
                                "repetition_penalty": 1.1,
                            },
                        }
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    data_file = project_root / "data/gsm8k/test-50.jsonl"
    data_file.parent.mkdir(parents=True)
    data_file.write_text("{}\n", encoding="utf-8")

    from scripts.eval import run as eval_run

    monkeypatch.setattr(eval_run, "PROJECT_ROOT", project_root)
    monkeypatch.setattr(
        eval_run,
        "get_git_state",
        lambda root=None: {"commit": "b" * 40, "dirty": False},
    )
    monkeypatch.setattr(
        eval_run,
        "collect_environment",
        lambda: {"python_version": "3.14.10"},
    )

    def fake_run(command, cwd=None, check=None):
        output_dir = Path(command[command.index("--output-dir") + 1])
        output_dir.mkdir(parents=True, exist_ok=True)
        if "scripts.eval.infer_gsm8k" in command:
            (output_dir / "predictions.jsonl").write_text("{}\n", encoding="utf-8")
            (output_dir / "run_metadata.json").write_text(
                json.dumps(
                    {
                        "model_revision": "a" * 40,
                        "model_revision_source": "runtime_config",
                        "model_load_seconds": 0.1,
                        "inference_seconds": 0.2,
                        "total_seconds": 0.3,
                        "peak_gpu_memory_mb": 10.0,
                    }
                ),
                encoding="utf-8",
            )
        else:
            (output_dir / "evaluation.json").write_text("{}", encoding="utf-8")
            (output_dir / "metrics.json").write_text(
                json.dumps(
                    {
                        "task": "gsm8k",
                        "num_examples": 50,
                        "metrics": {"accuracy": 0.5},
                    }
                ),
                encoding="utf-8",
            )
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(eval_run.subprocess, "run", fake_run)

    eval_run.main(["--config", "configs/eval/grpo.yaml"])

    metadata = json.loads(
        (experiments_dir / "runs/grpo_eval_rp11/metadata.json").read_text(
            encoding="utf-8"
        )
    )
    assert metadata["kind"] == "eval_only"
    assert metadata["adapter"] == {
        "source_run_id": "grpo_src",
        "sha256": adapter_sha,
    }

    result = validate_experiments(experiments_dir)
    assert result.errors == []
    assert result.checked_runs == 2


def test_merge_evaluation_rejects_completed_run(tmp_path: Path):
    layout = RunLayout(tmp_path / "experiments", "run_done")
    metadata = {"evaluation": {"tasks": ["gsm8k"]}}

    with pytest.raises(FileExistsError, match="immutable"):
        layout.merge_evaluation(metadata, ["ifeval"])


def test_eval_run_refuses_to_overwrite_completed_run(
    tmp_path: Path, monkeypatch
):
    project_root = tmp_path
    experiments_dir = project_root / "experiments"
    config_path = project_root / "configs/eval/baseline.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(
        yaml.safe_dump(
            {
                "experiment": {
                    "name": "baseline_done",
                    "run_id": "baseline_done",
                },
                "model": {
                    "id": "Qwen/Qwen3-0.6B-Base",
                    "revision": "a" * 40,
                    "dtype": "bfloat16",
                    "device_map": "auto",
                },
                "evaluation": {
                    "sample_size": 50,
                    "seed": 42,
                    "tasks": {
                        "gsm8k": {
                            "enabled": True,
                            "generation": {
                                "max_new_tokens": 16,
                                "do_sample": False,
                            },
                        }
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    layout = RunLayout(experiments_dir, "baseline_done")
    config_entry = layout.snapshot_config(config_path, "eval")
    layout.create_metadata(
        kind="baseline",
        base_model={
            "id": "Qwen/Qwen3-0.6B-Base",
            "revision": "a" * 40,
            "revision_source": "runtime_config",
        },
        environment={"python_version": "3.14.10"},
        git={"commit": "b" * 40, "dirty": False},
        configs=[config_entry],
        adapter=None,
        evaluation={"tasks": ["gsm8k"], "sample_size": 50},
    )

    from scripts.eval import run as eval_run

    monkeypatch.setattr(eval_run, "PROJECT_ROOT", project_root)

    with pytest.raises(FileExistsError, match="immutable"):
        eval_run.main(
            ["--config", "configs/eval/baseline.yaml", "--overwrite"]
        )
