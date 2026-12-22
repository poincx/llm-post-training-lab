import json
from pathlib import Path

from scripts.utils.validate_experiments import validate_experiments


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _make_run(
    tmp_path: Path,
    *,
    run_id: str = "20261217_base_001",
    kind: str = "baseline",
    tasks: tuple[str, ...] = ("gsm8k",),
    source_run_id: str | None = None,
    adapter_sha: str | None = None,
) -> tuple[Path, dict]:
    experiments_dir = tmp_path / "experiments"
    run_dir = experiments_dir / "runs" / run_id
    run_dir.mkdir(parents=True)

    (run_dir / "README.md").write_text("# Test run\n", encoding="utf-8")
    _write_json(run_dir / "summary.json", {"tasks": {task: {} for task in tasks}})
    for task in tasks:
        _write_json(run_dir / "eval" / task / "metrics.json", {"accuracy": 0.5})

    eval_config = run_dir / "config" / "eval.yaml"
    eval_config.parent.mkdir(parents=True)
    eval_config.write_text("evaluation:\n  sample_size: 50\n", encoding="utf-8")
    config_entries = [
        {"path": "config/eval.yaml", "sha256": _sha(eval_config)},
    ]

    artifacts = []
    adapter = None
    if kind in {"sft", "grpo"}:
        train_config = run_dir / "config" / "train.yaml"
        train_config.write_text("training:\n  epochs: 1\n", encoding="utf-8")
        config_entries.append(
            {"path": "config/train.yaml", "sha256": _sha(train_config)}
        )
        adapter_file = run_dir / "train" / "adapter_model.safetensors"
        adapter_file.parent.mkdir()
        adapter_file.write_bytes(b"adapter weights")
        adapter_sha = _sha(adapter_file)
        artifacts.append(
            {
                "path": "train/adapter_model.safetensors",
                "sha256": adapter_sha,
                "size_bytes": adapter_file.stat().st_size,
            }
        )
        adapter = {
            "path": "train/adapter_model.safetensors",
            "sha256": adapter_sha,
        }
    elif kind == "eval_only":
        adapter = {
            "source_run_id": source_run_id,
            "sha256": adapter_sha,
        }

    metadata = {
        "schema_version": 1,
        "run_id": run_id,
        "kind": kind,
        "created_at": "2026-12-17T17:20:00+00:00",
        "git": {
            "commit": "645dced000000000000000000000000000000000",
            "dirty": False,
        },
        "environment": {
            "python_version": "3.14.10",
            "torch_version": "2.15.0+cu134",
        },
        "base_model": {
            "id": "Qwen/Qwen3-0.6B-Base",
            "revision": "da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
            "revision_source": "runtime_config",
        },
        "configs": config_entries,
        "adapter": adapter,
        "evaluation": {
            "tasks": list(tasks),
            "sample_size": 50,
        },
        "artifacts": artifacts,
    }
    _write_json(run_dir / "metadata.json", metadata)
    return run_dir, metadata


def _sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_valid_baseline_run_passes(tmp_path: Path):
    _make_run(tmp_path)

    result = validate_experiments(tmp_path / "experiments")

    assert result.errors == []
    assert result.warnings == []
    assert result.checked_runs == 1


def test_missing_runs_directory_is_valid(tmp_path: Path):
    result = validate_experiments(tmp_path / "experiments")

    assert result.errors == []
    assert result.checked_runs == 0


def test_run_id_must_match_directory_and_required_files_exist(tmp_path: Path):
    run_dir, metadata = _make_run(tmp_path)
    metadata["run_id"] = "different_run"
    _write_json(run_dir / "metadata.json", metadata)
    (run_dir / "summary.json").unlink()

    result = validate_experiments(tmp_path / "experiments")

    assert any("must match directory name" in error for error in result.errors)
    assert any("summary.json" in error for error in result.errors)


def test_config_hash_mismatch_is_reported(tmp_path: Path):
    run_dir, _ = _make_run(tmp_path)
    (run_dir / "config" / "eval.yaml").write_text("changed: true\n", encoding="utf-8")

    result = validate_experiments(tmp_path / "experiments")

    assert any("config sha256 mismatch" in error for error in result.errors)


def test_missing_artifact_warns_by_default_and_fails_when_required(tmp_path: Path):
    run_dir, _ = _make_run(tmp_path, run_id="grpo_run_001", kind="grpo")
    (run_dir / "train" / "adapter_model.safetensors").unlink()

    result = validate_experiments(tmp_path / "experiments")
    assert result.errors == []
    assert any("artifact not present locally" in warning for warning in result.warnings)

    strict = validate_experiments(
        tmp_path / "experiments", require_artifacts=True
    )
    assert any("artifact not present locally" in error for error in strict.errors)


def test_artifact_hash_mismatch_is_reported(tmp_path: Path):
    run_dir, _ = _make_run(tmp_path, run_id="grpo_run_001", kind="grpo")
    (run_dir / "train" / "adapter_model.safetensors").write_bytes(b"tampered")

    result = validate_experiments(tmp_path / "experiments")

    assert any("artifact" in error and "mismatch" in error for error in result.errors)


def test_eval_only_requires_existing_source_with_matching_adapter(tmp_path: Path):
    _, source_metadata = _make_run(tmp_path, run_id="grpo_run_001", kind="grpo")
    source_sha = source_metadata["adapter"]["sha256"]
    _make_run(
        tmp_path,
        run_id="grpo_eval_rp11",
        kind="eval_only",
        source_run_id="grpo_run_001",
        adapter_sha=source_sha,
    )

    result = validate_experiments(tmp_path / "experiments")
    assert result.errors == []
    assert result.checked_runs == 2

    run_dir = tmp_path / "experiments" / "runs" / "grpo_eval_rp11"
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    metadata["adapter"]["sha256"] = "0" * 64
    _write_json(run_dir / "metadata.json", metadata)
    mismatch = validate_experiments(tmp_path / "experiments")
    assert any("does not match source run" in error for error in mismatch.errors)

    metadata["adapter"]["source_run_id"] = "missing_run"
    _write_json(run_dir / "metadata.json", metadata)
    missing = validate_experiments(tmp_path / "experiments")
    assert any("references unknown run" in error for error in missing.errors)


def test_adapter_must_be_listed_in_artifacts(tmp_path: Path):
    run_dir, metadata = _make_run(tmp_path, run_id="grpo_run_001", kind="grpo")
    metadata["artifacts"] = []
    _write_json(run_dir / "metadata.json", metadata)

    result = validate_experiments(tmp_path / "experiments")

    assert any("must also be listed in artifacts" in error for error in result.errors)


def test_nested_or_non_yaml_config_is_reported(tmp_path: Path):
    run_dir, metadata = _make_run(tmp_path)
    nested = run_dir / "config" / "nested" / "extra.yaml"
    nested.parent.mkdir()
    nested.write_text("x: 1\n", encoding="utf-8")
    metadata["configs"].append(
        {"path": "config/nested/extra.yaml", "sha256": _sha(nested)}
    )
    _write_json(run_dir / "metadata.json", metadata)

    result = validate_experiments(tmp_path / "experiments")

    assert any("directly under config/" in error for error in result.errors)


def test_unexpected_file_under_runs_is_reported(tmp_path: Path):
    runs_dir = tmp_path / "experiments" / "runs"
    runs_dir.mkdir(parents=True)
    (runs_dir / "stray.txt").write_text("x", encoding="utf-8")

    result = validate_experiments(tmp_path / "experiments")

    assert any("unexpected file under runs/" in error for error in result.errors)
