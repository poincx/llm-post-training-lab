"""Helpers for the formal ``experiments/runs/<run_id>/`` layout."""

from __future__ import annotations

import json
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from llm_post_training_lab.metadata import sha256_file

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SCHEMA_VERSION = 1
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
ROLE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
COMMITTED_CONFIG_SUFFIXES = {".yaml", ".yml"}


def is_committed_run_evidence(relative_path: str) -> bool:
    """Return whether a run-relative path belongs to the committed evidence set."""
    parts = PurePosixPath(relative_path).parts
    if len(parts) == 1 and parts[0] in {"README.md", "metadata.json", "summary.json"}:
        return True
    if (
        len(parts) == 2
        and parts[0] == "config"
        and PurePosixPath(parts[1]).suffix in COMMITTED_CONFIG_SUFFIXES
    ):
        return True
    return (
        len(parts) == 3
        and parts[0] == "eval"
        and parts[2] == "metrics.json"
    )


def get_git_state(project_root: Path | None = None) -> dict[str, Any]:
    """Return the current Git commit and tracked-worktree dirty state."""
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    try:
        commit_result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        status_result = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"Cannot record Git state for {root}: {exc}") from exc

    commit = commit_result.stdout.strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise RuntimeError(f"Unexpected git commit value: {commit!r}")
    return {
        "commit": commit,
        "dirty": bool(status_result.stdout.strip()),
    }


def base_model_metadata(model_id: str, revision_info: Any) -> dict[str, Any]:
    """Build the ``metadata.json`` base_model block from revision provenance."""
    metadata: dict[str, Any] = {
        "id": model_id,
        "revision": revision_info.revision,
        "revision_source": revision_info.source,
    }
    if getattr(revision_info, "path", None) is not None:
        metadata["path"] = revision_info.path
    return metadata


def write_json_atomic(path: Path, payload: Any) -> None:
    """Write JSON with a trailing newline via a temporary sibling file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f".{path.name}.tmp")
    temp_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temp_path.replace(path)


def write_task_metrics(task_dir: Path, evaluation_result: dict[str, Any]) -> Path:
    """Write the compact, committed ``metrics.json`` for one evaluation task."""
    task_dir = Path(task_dir)
    payload = {
        "task": evaluation_result["task"],
        "num_examples": int(evaluation_result["num_examples"]),
        "metrics": evaluation_result["metrics"],
    }
    path = task_dir / "metrics.json"
    write_json_atomic(path, payload)
    return path


class RunLayout:
    """Paths and metadata operations for one formal run directory."""

    def __init__(self, experiments_dir: Path, run_id: str) -> None:
        if not isinstance(run_id, str) or not RUN_ID_RE.fullmatch(run_id):
            raise ValueError(f"Invalid run_id: {run_id!r}")
        self.experiments_dir = Path(experiments_dir).resolve()
        self.run_id = run_id
        self.runs_dir = self.experiments_dir / "runs"
        self.run_dir = self.runs_dir / run_id
        self.config_dir = self.run_dir / "config"
        self.train_dir = self.run_dir / "train"
        self.eval_dir = self.run_dir / "eval"
        self.metadata_path = self.run_dir / "metadata.json"
        self.summary_path = self.run_dir / "summary.json"
        self.readme_path = self.run_dir / "README.md"

    @classmethod
    def from_project_root(cls, project_root: Path, run_id: str) -> RunLayout:
        return cls(Path(project_root) / "experiments", run_id)

    def task_dir(self, task: str) -> Path:
        return self.eval_dir / task

    def ensure_dirs(self) -> None:
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.eval_dir.mkdir(parents=True, exist_ok=True)

    def snapshot_config(self, source_path: Path, role: str) -> dict[str, str]:
        """Copy a YAML config into config/<role>.yaml and return its entry."""
        if not ROLE_RE.fullmatch(role):
            raise ValueError(f"Invalid config role: {role!r}")
        source = Path(source_path)
        if source.suffix not in COMMITTED_CONFIG_SUFFIXES:
            raise ValueError(
                f"Config snapshot must be .yaml or .yml: {source}"
            )
        if not source.is_file():
            raise FileNotFoundError(f"Config file not found: {source}")

        target = self.config_dir / f"{role}{source.suffix}"
        target.parent.mkdir(parents=True, exist_ok=True)
        content = source.read_bytes()
        if target.exists():
            if target.read_bytes() != content:
                raise RuntimeError(
                    f"Config snapshot conflict at {target}: existing snapshot "
                    "differs. Create a new run_id instead of overwriting settings."
                )
        else:
            target.write_bytes(content)
        return {
            "path": target.relative_to(self.run_dir).as_posix(),
            "sha256": sha256_file(target),
        }

    def load_metadata(self) -> dict[str, Any] | None:
        if not self.metadata_path.exists():
            return None
        data = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise TypeError(f"metadata.json must contain an object: {self.metadata_path}")
        return data

    def write_metadata(self, metadata: dict[str, Any]) -> None:
        write_json_atomic(self.metadata_path, metadata)

    def create_metadata(
        self,
        *,
        kind: str,
        base_model: dict[str, Any],
        environment: dict[str, Any],
        configs: list[dict[str, str]] | None = None,
        adapter: dict[str, Any] | None = None,
        evaluation: dict[str, Any] | None = None,
        git: dict[str, Any] | None = None,
        created_at: str | None = None,
    ) -> dict[str, Any]:
        if self.metadata_path.exists():
            raise FileExistsError(
                f"Run metadata already exists for {self.run_id}: {self.metadata_path}"
            )
        self.ensure_dirs()
        metadata: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "kind": kind,
            "created_at": created_at or datetime.now(UTC).isoformat(),
            "git": git if git is not None else get_git_state(),
            "environment": environment,
            "base_model": base_model,
            "configs": list(configs or []),
            "adapter": adapter,
            "evaluation": evaluation or {"tasks": []},
            "artifacts": [],
        }
        self.write_metadata(metadata)
        return metadata

    def ensure_readme_stub(
        self,
        *,
        kind: str,
        base_model_id: str,
        description: str | None = None,
    ) -> None:
        if self.readme_path.exists():
            return
        self.run_dir.mkdir(parents=True, exist_ok=True)
        lines = [
            f"# {self.run_id}",
            "",
            f"- **Kind**: `{kind}`",
            f"- **Base model**: `{base_model_id}`",
        ]
        if description:
            lines.append(f"- **Description**: {description}")
        lines.extend(
            [
                "",
                "## Results",
                "",
                "Summarize the run outcome here and reference only Git-tracked evidence.",
                "",
                "## Reproduction",
                "",
                "Record the exact command(s) used to produce this run.",
                "",
            ]
        )
        self.readme_path.write_text("\n".join(lines), encoding="utf-8")

    def merge_config(self, metadata: dict[str, Any], entry: dict[str, str]) -> None:
        configs = metadata.setdefault("configs", [])
        path = entry["path"]
        sha256 = entry["sha256"]
        for existing in configs:
            if isinstance(existing, dict) and existing.get("path") == path:
                if existing.get("sha256") != sha256:
                    raise RuntimeError(
                        f"Config entry conflict for {path} in {self.run_id}"
                    )
                return
        configs.append({"path": path, "sha256": sha256})
        configs.sort(key=lambda item: item.get("path", ""))

    def merge_evaluation(
        self,
        metadata: dict[str, Any],
        tasks: list[str],
        *,
        sample_size: int | None = None,
    ) -> None:
        evaluation = metadata.setdefault("evaluation", {})
        if not isinstance(evaluation, dict):
            raise TypeError("metadata.evaluation must be an object")
        if evaluation.get("tasks"):
            raise FileExistsError(
                f"Run {self.run_id!r} already records evaluation tasks and is "
                "immutable; create a new run_id instead of overwriting them."
            )
        evaluation["tasks"] = list(tasks)
        if sample_size is not None:
            evaluation["sample_size"] = sample_size

    def record_artifact(self, metadata: dict[str, Any], path: Path) -> dict[str, Any]:
        artifact_path = Path(path)
        if not artifact_path.is_absolute():
            artifact_path = self.run_dir / artifact_path
        artifact_path = artifact_path.resolve()
        run_root = self.run_dir.resolve()
        if not artifact_path.is_relative_to(run_root):
            raise ValueError(f"Artifact path escapes run directory: {artifact_path}")
        if not artifact_path.is_file():
            raise FileNotFoundError(f"Artifact file not found: {artifact_path}")

        relative_path = artifact_path.relative_to(run_root).as_posix()
        if is_committed_run_evidence(relative_path):
            raise ValueError(
                f"Refusing to record committed evidence as an ignored artifact: "
                f"{relative_path}"
            )
        entry = {
            "path": relative_path,
            "sha256": sha256_file(artifact_path),
            "size_bytes": artifact_path.stat().st_size,
        }
        artifacts = metadata.setdefault("artifacts", [])
        artifacts[:] = [
            item
            for item in artifacts
            if not (isinstance(item, dict) and item.get("path") == relative_path)
        ]
        artifacts.append(entry)
        artifacts.sort(key=lambda item: item.get("path", ""))
        return entry

    def collect_artifacts(
        self, metadata: dict[str, Any], directory: Path
    ) -> list[dict[str, Any]]:
        target = Path(directory)
        if not target.is_absolute():
            target = self.run_dir / target
        if not target.exists():
            return []
        if target.is_file():
            return [self.record_artifact(metadata, target)]
        recorded: list[dict[str, Any]] = []
        for path in sorted(target.rglob("*")):
            if not path.is_file():
                continue
            relative_path = path.resolve().relative_to(self.run_dir.resolve()).as_posix()
            if is_committed_run_evidence(relative_path):
                continue
            recorded.append(self.record_artifact(metadata, path))
        return recorded

    def write_summary(self, metadata: dict[str, Any]) -> dict[str, Any]:
        evaluation = metadata.get("evaluation", {})
        tasks = evaluation.get("tasks", []) if isinstance(evaluation, dict) else []
        task_summaries: dict[str, Any] = {}
        for task in tasks:
            metrics_path = self.task_dir(task) / "metrics.json"
            if not metrics_path.is_file():
                raise FileNotFoundError(
                    f"Missing task metrics for summary: {metrics_path}"
                )
            task_data = json.loads(metrics_path.read_text(encoding="utf-8"))
            if not isinstance(task_data, dict):
                raise TypeError(f"metrics.json must contain an object: {metrics_path}")
            task_summaries[task] = task_data

        summary = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "kind": metadata.get("kind"),
            "tasks": task_summaries,
        }
        write_json_atomic(self.summary_path, summary)
        return summary
