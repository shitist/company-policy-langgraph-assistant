from pathlib import Path
import subprocess

import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

from src import build_index


def test_resolve_embedding_model_accepts_local_path(monkeypatch, tmp_path: Path) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()

    def unexpected_download(**_kwargs):
        raise AssertionError("Local model paths must not call Hugging Face Hub")

    monkeypatch.setattr(build_index, "snapshot_download", unexpected_download)

    assert build_index.resolve_embedding_model(str(model_path)) == str(model_path.resolve())


def test_resolve_embedding_model_prefers_cached_snapshot(monkeypatch, tmp_path: Path) -> None:
    snapshot_path = tmp_path / "snapshot"
    snapshot_path.mkdir()
    calls = []

    def fake_snapshot_download(*, repo_id: str, local_files_only: bool = False) -> str:
        calls.append((repo_id, local_files_only))
        return str(snapshot_path)

    monkeypatch.setattr(build_index, "snapshot_download", fake_snapshot_download)

    resolved = build_index.resolve_embedding_model("example/cached-model")

    assert resolved == str(snapshot_path)
    assert calls == [("example/cached-model", True)]


def test_resolve_embedding_model_fails_fast_after_cache_miss(monkeypatch) -> None:
    calls = []

    def fake_snapshot_download(*, repo_id: str, local_files_only: bool = False) -> str:
        calls.append((repo_id, local_files_only))
        raise LocalEntryNotFoundError("not cached")

    monkeypatch.setattr(build_index, "snapshot_download", fake_snapshot_download)

    with pytest.raises(build_index.EmbeddingModelNotReadyError):
        build_index.resolve_embedding_model("example/new-model")

    assert calls == [("example/new-model", True)]


def test_initialize_embedding_model_downloads_in_explicit_subprocess(
    monkeypatch, tmp_path: Path
) -> None:
    downloaded_path = tmp_path / "downloaded"
    downloaded_path.mkdir()
    ready = False

    def fake_snapshot_download(*, repo_id: str, local_files_only: bool = False) -> str:
        assert local_files_only is True
        if not ready:
            raise LocalEntryNotFoundError("not cached")
        return str(downloaded_path)

    def fake_run(command, **kwargs):
        nonlocal ready
        ready = True
        assert command[-2:] == ["src.download_embedding", "example/new-model"]
        assert kwargs["timeout"] == 15
        return subprocess.CompletedProcess(command, 0, stdout=str(downloaded_path), stderr="")

    monkeypatch.setattr(build_index, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(build_index.subprocess, "run", fake_run)

    resolved = build_index.initialize_embedding_model("example/new-model", timeout_seconds=15)

    assert resolved == str(downloaded_path)


def test_initialize_embedding_model_has_a_hard_timeout(monkeypatch) -> None:
    def cache_miss(**_kwargs):
        raise LocalEntryNotFoundError("not cached")

    def timeout(command, **_kwargs):
        raise subprocess.TimeoutExpired(command, 3)

    monkeypatch.setattr(build_index, "snapshot_download", cache_miss)
    monkeypatch.setattr(build_index.subprocess, "run", timeout)

    with pytest.raises(build_index.EmbeddingModelDownloadError, match="3-second limit"):
        build_index.initialize_embedding_model("example/slow-model", timeout_seconds=3)
