"""Validate formal experiment runs under experiments/runs/<run_id>/."""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from llm_post_training_lab.metadata import sha256_file

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SCHEMA_VERSION = 1
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
TASK_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
GIT_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
VALID_KINDS = {"baseline", "sft", "grpo", "eval_only"}
MISSING = object()


@dataclass
class ValidationResult:
    """Errors and non-fatal warnings collected during validation."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checked_runs: int = 0

    def error(self, message: str) -> None:
        self.errors.append(message)

    def warning(self, message: str) -> None:
        self.warnings.append(message)


def _is_nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(SHA256_RE.fullmatch(value))


def _resolve_run_path(
    run_dir: Path,
    value: Any,
    label: str,
    result: ValidationResult,
    prefix: str,
) -> Path | None:
    if not _is_nonempty_str(value):
        result.error(f"{prefix}: {label} must be a non-empty relative path")
        return None
    raw = Path(value)
    if raw.is_absolute():
        result.error(f"{prefix}: {label} must be relative to the run directory")
        return None
    run_root = run_dir.resolve()
    resolved = (run_root / raw).resolve()
    if not resolved.is_relative_to(run_root) or resolved == run_root:
        result.error(f"{prefix}: {label} escapes the run directory: {value!r}")
        return None
    return resolved


def _relative_posix(run_dir: Path, path: Path) -> str:
    return path.resolve().relative_to(run_dir.resolve()).as_posix()


def _load_json(
    path: Path,
    label: str,
    result: ValidationResult,
) -> Any:
    if not path.is_file():
        result.error(f"{label}: required file not found: {path.name}")
        return MISSING
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        result.error(f"{label}: invalid JSON in {path.name}: {exc}")
        return MISSING


def _validate_timestamp(value: Any, prefix: str, result: ValidationResult) -> None:
    if not _is_nonempty_str(value):
        result.error(f"{prefix}: created_at must be an ISO-8601 string")
        return
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        result.error(f"{prefix}: created_at is not valid ISO-8601: {exc}")
        return
    if parsed.tzinfo is None:
        result.error(f"{prefix}: created_at must include a timezone")


def _validate_git(metadata: dict[str, Any], prefix: str, result: ValidationResult) -> None:
    git = metadata.get("git")
    if not isinstance(git, dict):
        result.error(f"{prefix}: git must be an object with commit and dirty")
        return
    commit = git.get("commit")
    if not isinstance(commit, str) or not GIT_COMMIT_RE.fullmatch(commit):
        result.error(f"{prefix}: git.commit must be a 40-character lowercase hex SHA")
    if not isinstance(git.get("dirty"), bool):
        result.error(f"{prefix}: git.dirty must be a boolean")


def _validate_environment(
    metadata: dict[str, Any], prefix: str, result: ValidationResult
) -> None:
    environment = metadata.get("environment")
    if not isinstance(environment, dict) or not environment:
        result.error(f"{prefix}: environment must be a non-empty object")
        return
    if not _is_nonempty_str(environment.get("python_version")):
        result.error(f"{prefix}: environment.python_version must be a non-empty string")


def _validate_base_model(
    metadata: dict[str, Any], prefix: str, result: ValidationResult
) -> None:
    base_model = metadata.get("base_model")
    if not isinstance(base_model, dict):
        result.error(f"{prefix}: base_model must be an object")
        return
    if not _is_nonempty_str(base_model.get("id")):
        result.error(f"{prefix}: base_model.id must be a non-empty string")
    if "revision" not in base_model:
        result.error(f"{prefix}: base_model.revision is required (string or null)")
    else:
        revision = base_model.get("revision")
        if revision is not None and not _is_nonempty_str(revision):
            result.error(f"{prefix}: base_model.revision must be a string or null")
    if not _is_nonempty_str(base_model.get("revision_source")):
        result.error(f"{prefix}: base_model.revision_source must be a non-empty string")


def _validate_configs(
    run_dir: Path,
    metadata: dict[str, Any],
    prefix: str,
    result: ValidationResult,
) -> None:
    configs = metadata.get("configs")
    if not isinstance(configs, list) or not configs:
        result.error(f"{prefix}: configs must be a non-empty list")
        return

    config_root = (run_dir / "config").resolve()
    seen_paths: set[str] = set()
    for index, entry in enumerate(configs):
        label = f"configs[{index}]"
        if not isinstance(entry, dict):
            result.error(f"{prefix}: {label} must be an object")
            continue
        resolved = _resolve_run_path(
            run_dir, entry.get("path"), f"{label}.path", result, prefix
        )
        if resolved is None:
            continue
        rel_path = _relative_posix(run_dir, resolved)
        if resolved.parent != config_root or resolved.suffix not in {".yaml", ".yml"}:
            result.error(
                f"{prefix}: {label}.path must be a .yaml/.yml file directly "
                f"under config/: {rel_path}"
            )
        if rel_path in seen_paths:
            result.error(f"{prefix}: duplicate config path: {rel_path}")
        seen_paths.add(rel_path)

        expected_sha = entry.get("sha256")
        if not _is_valid_sha256(expected_sha):
            result.error(f"{prefix}: {label}.sha256 must be 64 lowercase hex characters")
            continue
        if not resolved.is_file():
            result.error(f"{prefix}: config file not found: {rel_path}")
            continue
        actual_sha = sha256_file(resolved)
        if actual_sha != expected_sha:
            result.error(
                f"{prefix}: config sha256 mismatch for {rel_path}: "
                f"expected {expected_sha}, got {actual_sha}"
            )


def _validate_evaluation(
    run_dir: Path,
    metadata: dict[str, Any],
    prefix: str,
    result: ValidationResult,
) -> None:
    evaluation = metadata.get("evaluation")
    if not isinstance(evaluation, dict):
        result.error(f"{prefix}: evaluation must be an object")
        return

    if "sample_size" in evaluation:
        sample_size = evaluation.get("sample_size")
        if (
            not isinstance(sample_size, int)
            or isinstance(sample_size, bool)
            or sample_size < 0
        ):
            result.error(f"{prefix}: evaluation.sample_size must be a non-negative int")

    tasks = evaluation.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        result.error(f"{prefix}: evaluation.tasks must be a non-empty list")
        return

    seen_tasks: set[str] = set()
    for task in tasks:
        if not isinstance(task, str) or not TASK_NAME_RE.fullmatch(task):
            result.error(f"{prefix}: invalid task name: {task!r}")
            continue
        if task in seen_tasks:
            result.error(f"{prefix}: duplicate task name: {task}")
            continue
        seen_tasks.add(task)
        metrics_path = run_dir / "eval" / task / "metrics.json"
        metrics = _load_json(metrics_path, f"{prefix}/eval/{task}", result)
        if metrics is not MISSING and not isinstance(metrics, dict):
            result.error(
                f"{prefix}: eval/{task}/metrics.json must contain a JSON object"
            )


def _validate_artifacts(
    run_dir: Path,
    metadata: dict[str, Any],
    prefix: str,
    result: ValidationResult,
    require_artifacts: bool,
) -> dict[str, dict[str, Any]]:
    artifacts = metadata.get("artifacts")
    if not isinstance(artifacts, list):
        result.error(f"{prefix}: artifacts must be a list")
        return {}

    artifact_map: dict[str, dict[str, Any]] = {}
    for index, entry in enumerate(artifacts):
        label = f"artifacts[{index}]"
        if not isinstance(entry, dict):
            result.error(f"{prefix}: {label} must be an object")
            continue
        resolved = _resolve_run_path(
            run_dir, entry.get("path"), f"{label}.path", result, prefix
        )
        if resolved is None:
            continue
        rel_path = _relative_posix(run_dir, resolved)
        if rel_path in artifact_map:
            result.error(f"{prefix}: duplicate artifact path: {rel_path}")

        expected_sha = entry.get("sha256")
        if not _is_valid_sha256(expected_sha):
            result.error(f"{prefix}: {label}.sha256 must be 64 lowercase hex characters")
            expected_sha = None

        size_bytes = entry.get("size_bytes")
        if (
            not isinstance(size_bytes, int)
            or isinstance(size_bytes, bool)
            or size_bytes < 0
        ):
            result.error(f"{prefix}: {label}.size_bytes must be a non-negative int")
            size_bytes = None

        is_committed_evidence = (
            rel_path in {"README.md", "metadata.json", "summary.json"}
            or rel_path.startswith("config/")
            or (rel_path.startswith("eval/") and rel_path.endswith("/metrics.json"))
        )
        if is_committed_evidence:
            result.error(
                f"{prefix}: {label}.path points to committed evidence, not a large "
                f"ignored artifact: {rel_path}"
            )

        artifact_map[rel_path] = {
            "path": rel_path,
            "sha256": expected_sha,
            "size_bytes": size_bytes,
        }
        if expected_sha is None:
            continue

        if not resolved.exists():
            message = f"{prefix}: artifact not present locally: {rel_path}"
            if require_artifacts:
                result.error(message)
            else:
                result.warning(message)
            continue
        if not resolved.is_file():
            result.error(f"{prefix}: artifact path is not a file: {rel_path}")
            continue

        if size_bytes is not None:
            actual_size = resolved.stat().st_size
            if actual_size != size_bytes:
                result.error(
                    f"{prefix}: artifact size mismatch for {rel_path}: "
                    f"expected {size_bytes}, got {actual_size}"
                )
        actual_sha = sha256_file(resolved)
        if actual_sha != expected_sha:
            result.error(
                f"{prefix}: artifact sha256 mismatch for {rel_path}: "
                f"expected {expected_sha}, got {actual_sha}"
            )

    return artifact_map


def _validate_adapter(
    run_dir: Path,
    metadata: dict[str, Any],
    kind: Any,
    artifact_map: dict[str, dict[str, Any]],
    prefix: str,
    result: ValidationResult,
) -> None:
    if "adapter" not in metadata:
        result.error(f"{prefix}: adapter is required (null for baseline)")
        return

    adapter = metadata.get("adapter")
    if kind == "baseline":
        if adapter is not None:
            result.error(f"{prefix}: adapter must be null for baseline runs")
        return

    if not isinstance(adapter, dict):
        result.error(f"{prefix}: adapter must be an object for {kind} runs")
        return

    expected_sha = adapter.get("sha256")
    if not _is_valid_sha256(expected_sha):
        result.error(f"{prefix}: adapter.sha256 must be 64 lowercase hex characters")
        expected_sha = None

    if kind == "eval_only":
        if not _is_nonempty_str(adapter.get("source_run_id")):
            result.error(f"{prefix}: adapter.source_run_id is required for eval_only")
        if "path" in adapter and adapter.get("path") is not None:
            result.error(f"{prefix}: eval_only adapter must not declare a local path")
        return

    if kind not in {"sft", "grpo"}:
        return

    if adapter.get("source_run_id") is not None:
        result.error(f"{prefix}: {kind} adapter must not set source_run_id")

    resolved = _resolve_run_path(
        run_dir, adapter.get("path"), "adapter.path", result, prefix
    )
    if resolved is None:
        return
    rel_path = _relative_posix(run_dir, resolved)
    if not resolved.is_relative_to((run_dir / "train").resolve()):
        result.error(f"{prefix}: adapter.path must be under train/: {rel_path}")
    if rel_path not in artifact_map:
        result.error(
            f"{prefix}: adapter.path must also be listed in artifacts: {rel_path}"
        )
    elif expected_sha is not None and artifact_map[rel_path].get("sha256") != expected_sha:
        result.error(
            f"{prefix}: adapter.sha256 does not match the artifacts entry for {rel_path}"
        )


def _validate_run(
    run_dir: Path,
    require_artifacts: bool,
) -> tuple[ValidationResult, dict[str, Any] | None]:
    result = ValidationResult()
    result.checked_runs = 1
    prefix = f"runs/{run_dir.name}"

    readme_path = run_dir / "README.md"
    if not readme_path.is_file():
        result.error(f"{prefix}: required file not found: README.md")
    elif not readme_path.read_text(encoding="utf-8").strip():
        result.error(f"{prefix}: README.md must not be empty")

    summary = _load_json(run_dir / "summary.json", prefix, result)
    if summary is not MISSING:
        if not isinstance(summary, dict):
            result.error(f"{prefix}: summary.json must contain a JSON object")
        elif not summary:
            result.error(f"{prefix}: summary.json must not be an empty object")

    metadata = _load_json(run_dir / "metadata.json", prefix, result)
    if metadata is MISSING:
        return result, None
    if not isinstance(metadata, dict):
        result.error(f"{prefix}: metadata.json must contain a JSON object")
        return result, None

    if metadata.get("schema_version") != SCHEMA_VERSION:
        result.error(f"{prefix}: schema_version must be {SCHEMA_VERSION}")

    run_id = metadata.get("run_id")
    if not isinstance(run_id, str) or not RUN_ID_RE.fullmatch(run_id):
        result.error(f"{prefix}: run_id must match {RUN_ID_RE.pattern}")
    elif run_id != run_dir.name:
        result.error(f"{prefix}: run_id {run_id!r} must match directory name")

    kind = metadata.get("kind")
    if kind not in VALID_KINDS:
        result.error(f"{prefix}: kind must be one of {sorted(VALID_KINDS)}")

    _validate_timestamp(metadata.get("created_at"), prefix, result)
    _validate_git(metadata, prefix, result)
    _validate_environment(metadata, prefix, result)
    _validate_base_model(metadata, prefix, result)
    _validate_configs(run_dir, metadata, prefix, result)
    _validate_evaluation(run_dir, metadata, prefix, result)
    artifact_map = _validate_artifacts(
        run_dir, metadata, prefix, result, require_artifacts
    )
    _validate_adapter(
        run_dir,
        metadata,
        kind,
        artifact_map,
        prefix,
        result,
    )

    return result, metadata


def _validate_eval_only_references(
    records: dict[str, dict[str, Any]],
    result: ValidationResult,
) -> None:
    for run_id, metadata in records.items():
        if metadata.get("kind") != "eval_only":
            continue
        adapter = metadata.get("adapter")
        if not isinstance(adapter, dict):
            continue
        source_run_id = adapter.get("source_run_id")
        expected_sha = adapter.get("sha256")
        if not _is_nonempty_str(source_run_id):
            continue
        prefix = f"runs/{run_id}"
        if source_run_id == run_id:
            result.error(f"{prefix}: adapter.source_run_id cannot reference itself")
            continue
        source_metadata = records.get(source_run_id)
        if source_metadata is None:
            result.error(
                f"{prefix}: adapter.source_run_id references unknown run "
                f"{source_run_id!r}"
            )
            continue
        source_adapter = source_metadata.get("adapter")
        source_sha = (
            source_adapter.get("sha256")
            if isinstance(source_adapter, dict)
            else None
        )
        if not _is_valid_sha256(source_sha):
            result.error(
                f"{prefix}: source run {source_run_id!r} has no valid adapter sha256"
            )
        elif _is_valid_sha256(expected_sha) and source_sha != expected_sha:
            result.error(
                f"{prefix}: adapter.sha256 does not match source run "
                f"{source_run_id!r}"
            )


def validate_experiments(
    experiments_dir: Path,
    *,
    runs_dir: Path | None = None,
    require_artifacts: bool = False,
) -> ValidationResult:
    """Validate every run directory under experiments/runs/."""
    root = Path(experiments_dir).resolve()
    target = Path(runs_dir).resolve() if runs_dir is not None else root / "runs"
    combined = ValidationResult()
    if not target.exists():
        return combined
    if not target.is_dir():
        combined.error(f"runs path is not a directory: {target}")
        return combined

    records: dict[str, dict[str, Any]] = {}
    for entry in sorted(target.iterdir()):
        if entry.name == ".DS_Store":
            continue
        if not entry.is_dir():
            combined.error(f"unexpected file under runs/: {entry.name}")
            continue
        run_result, metadata = _validate_run(entry, require_artifacts)
        combined.checked_runs += run_result.checked_runs
        combined.errors.extend(run_result.errors)
        combined.warnings.extend(run_result.warnings)
        if metadata is not None:
            records[entry.name] = metadata

    _validate_eval_only_references(records, combined)
    return combined


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate formal experiment runs under experiments/runs/."
    )
    parser.add_argument(
        "--experiments-dir",
        type=Path,
        default=PROJECT_ROOT / "experiments",
        help="Path to the experiments directory (default: project experiments/).",
    )
    parser.add_argument(
        "--require-artifacts",
        action="store_true",
        help="Fail when declared ignored large artifacts are missing locally.",
    )
    args = parser.parse_args(argv)

    result = validate_experiments(
        args.experiments_dir,
        require_artifacts=args.require_artifacts,
    )
    for warning in result.warnings:
        print(f"WARNING: {warning}")
    for error in result.errors:
        print(f"ERROR: {error}", file=sys.stderr)

    if result.errors:
        print(
            f"Experiment validation failed with {len(result.errors)} error(s).",
            file=sys.stderr,
        )
        return 1

    if result.checked_runs == 0:
        print("No formal runs found under experiments/runs/; nothing to validate.")
    else:
        print(f"Validated {result.checked_runs} run(s) successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
