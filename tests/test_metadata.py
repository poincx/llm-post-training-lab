import hashlib
from pathlib import Path

from llm_post_training_lab.metadata import (
    ModelRevisionInfo,
    resolve_model_revision,
    resolve_model_revision_info,
    sha256_file,
)


def test_sha256_file(tmp_path: Path):
    path = tmp_path / "data.jsonl"
    content = b'{"example": 1}\n'
    path.write_bytes(content)

    assert sha256_file(path) == hashlib.sha256(content).hexdigest()


def test_resolve_model_revision_local_directory(tmp_path: Path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    info = resolve_model_revision_info(model_dir)
    assert info.revision is None
    assert info.source == "local_directory"
    assert info.path == str(model_dir.resolve())
    assert info.as_metadata() == {
        "model_revision": None,
        "model_revision_source": "local_directory",
        "model_path": str(model_dir.resolve()),
    }

    configured = resolve_model_revision_info(model_dir, "abc123")
    assert configured.revision == "abc123"
    assert configured.source == "local_directory"
    assert resolve_model_revision(model_dir) is None


def test_resolve_model_revision_reads_refs_main_first(monkeypatch, tmp_path: Path):
    import huggingface_hub.constants

    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", tmp_path)

    repo_dir = tmp_path / "models--org--model"
    snapshot = repo_dir / "snapshots" / "deadbeef"
    snapshot.mkdir(parents=True)
    refs_dir = repo_dir / "refs"
    refs_dir.mkdir()
    (refs_dir / "main").write_text("deadbeef\n", encoding="utf-8")

    def fail_snapshot_download(*args, **kwargs):
        raise AssertionError("refs/main should be used without snapshot_download")

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fail_snapshot_download)

    info = resolve_model_revision_info("org/model", local_files_only=True)
    assert info.revision == "deadbeef"
    assert info.source == "resolved_from_local_cache"


def test_resolve_model_revision_uses_snapshot_download(monkeypatch, tmp_path: Path):
    import huggingface_hub
    import huggingface_hub.constants

    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", tmp_path)
    snapshot = tmp_path / "snapshots" / "deadbeef"
    snapshot.mkdir(parents=True)

    def fake_snapshot_download(repo_id, revision=None, local_files_only=False):
        assert repo_id == "org/model"
        assert revision is None
        assert local_files_only is True
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)

    info = resolve_model_revision_info("org/model", local_files_only=True)
    assert info.revision == "deadbeef"
    assert info.source == "resolved_from_local_cache"


def test_resolve_model_revision_ambiguous_local_cache(monkeypatch, tmp_path: Path):
    import huggingface_hub
    import huggingface_hub.constants

    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", tmp_path)
    snapshots = tmp_path / "models--org--model" / "snapshots"
    (snapshots / "one").mkdir(parents=True)
    (snapshots / "two").mkdir()

    def fake_snapshot_download(*args, **kwargs):
        raise OSError("no refs/main")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)

    info = resolve_model_revision_info("org/model", local_files_only=True)
    assert info.revision is None
    assert info.source == "ambiguous_local_cache"


def test_resolve_model_revision_not_captured(monkeypatch, tmp_path: Path):
    import huggingface_hub
    import huggingface_hub.constants

    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", tmp_path)

    def fake_snapshot_download(*args, **kwargs):
        raise OSError("not cached")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)

    info = resolve_model_revision_info("org/model", local_files_only=True)
    assert info.revision is None
    assert info.source == "not_captured"

    configured = resolve_model_revision_info("org/model", "main", local_files_only=True)
    assert configured.revision == "main"
    assert configured.source == "runtime_config"


def test_model_revision_info_as_metadata():
    info = ModelRevisionInfo(revision="deadbeef", source="runtime_config")
    assert info.as_metadata() == {
        "model_revision": "deadbeef",
        "model_revision_source": "runtime_config",
    }
