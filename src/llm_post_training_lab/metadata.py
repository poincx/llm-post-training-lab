"""Helpers for recording reproducible provenance metadata."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CHUNK_SIZE = 1024 * 1024

REVISION_SOURCE_CONFIG = "runtime_config"
REVISION_SOURCE_LOCAL_CACHE = "resolved_from_local_cache"
REVISION_SOURCE_LOCAL_DIR = "local_directory"
REVISION_SOURCE_AMBIGUOUS = "ambiguous_local_cache"
REVISION_SOURCE_NOT_CAPTURED = "not_captured"


@dataclass(frozen=True)
class ModelRevisionInfo:
    """Resolved model revision and how it was obtained."""

    revision: str | None
    source: str
    path: str | None = None

    def as_metadata(self) -> dict[str, str]:
        metadata = {
            "model_revision": self.revision,
            "model_revision_source": self.source,
        }
        if self.path is not None:
            metadata["model_path"] = self.path
        return metadata


def sha256_file(path: str | Path, chunk_size: int = DEFAULT_CHUNK_SIZE) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _hf_repo_cache_dir(model_id: str) -> Path | None:
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
    except ImportError:
        return None
    repo_folder = "models--" + model_id.replace("/", "--")
    return Path(HF_HUB_CACHE) / repo_folder


def _cached_main_revision(model_id: str) -> str | None:
    """Read refs/main from the local Hugging Face cache if it is valid."""
    repo_dir = _hf_repo_cache_dir(model_id)
    if repo_dir is None:
        return None
    ref_path = repo_dir / "refs" / "main"
    if not ref_path.is_file():
        return None
    revision = ref_path.read_text(encoding="utf-8").strip()
    if revision and (repo_dir / "snapshots" / revision).is_dir():
        return revision
    return None


def _has_local_snapshots(model_id: str) -> bool:
    repo_dir = _hf_repo_cache_dir(model_id)
    if repo_dir is None:
        return False
    snapshots_dir = repo_dir / "snapshots"
    return snapshots_dir.is_dir() and any(snapshots_dir.iterdir())


def resolve_model_revision_info(
    model_id: str | Path,
    revision: str | None = None,
    *,
    local_files_only: bool = False,
) -> ModelRevisionInfo:
    """Resolve a model ID to the snapshot commit hash and record provenance.

    Explicit revisions take precedence. Without one, the local cache's
    ``refs/main`` is checked first, then ``snapshot_download``. Failures never
    interrupt the calling workflow: local directories, ambiguous caches, and
    uncaptured revisions are reported with distinct source markers.
    """
    model_path = Path(model_id).expanduser()
    if model_path.is_dir():
        return ModelRevisionInfo(
            revision=revision,
            source=REVISION_SOURCE_LOCAL_DIR,
            path=str(model_path.resolve()),
        )

    if revision is None:
        cached_revision = _cached_main_revision(str(model_id))
        if cached_revision is not None:
            return ModelRevisionInfo(
                revision=cached_revision,
                source=REVISION_SOURCE_LOCAL_CACHE,
            )

    try:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError
    except ImportError:
        return ModelRevisionInfo(
            revision=revision,
            source=(
                REVISION_SOURCE_CONFIG if revision else REVISION_SOURCE_NOT_CAPTURED
            ),
        )

    try:
        snapshot_path = snapshot_download(
            str(model_id),
            revision=revision,
            local_files_only=local_files_only,
        )
    except (OSError, ValueError, EntryNotFoundError, HfHubHTTPError):
        if revision is not None:
            return ModelRevisionInfo(
                revision=revision,
                source=REVISION_SOURCE_CONFIG,
            )
        source = (
            REVISION_SOURCE_AMBIGUOUS
            if _has_local_snapshots(str(model_id))
            else REVISION_SOURCE_NOT_CAPTURED
        )
        return ModelRevisionInfo(revision=None, source=source)

    resolved = Path(snapshot_path).name or None
    if resolved is None:
        return ModelRevisionInfo(
            revision=revision,
            source=(
                REVISION_SOURCE_CONFIG if revision else REVISION_SOURCE_NOT_CAPTURED
            ),
        )
    return ModelRevisionInfo(
        revision=resolved,
        source=(
            REVISION_SOURCE_CONFIG if revision else REVISION_SOURCE_LOCAL_CACHE
        ),
    )


def resolve_model_revision(
    model_id: str | Path,
    revision: str | None = None,
    *,
    local_files_only: bool = False,
) -> str | None:
    """Convenience wrapper returning only the resolved revision string."""
    return resolve_model_revision_info(
        model_id,
        revision,
        local_files_only=local_files_only,
    ).revision
