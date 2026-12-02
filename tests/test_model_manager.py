from pathlib import Path

import pytest

from oblivion.model_manager import ModelManager, RemoteGGUF


def test_installed_models_only_lists_gguf_files(tmp_path: Path):
    (tmp_path / "alpha.gguf").write_bytes(b"model")
    (tmp_path / "notes.txt").write_text("not a model")
    (tmp_path / "unfinished.gguf.partial").write_bytes(b"partial")

    manager = ModelManager(tmp_path)

    assert [path.name for path in manager.installed_models()] == ["alpha.gguf"]


def test_discover_rejects_invalid_repository_id(tmp_path: Path):
    manager = ModelManager(tmp_path)

    with pytest.raises(ValueError):
        manager.discover("../not-a-repository")


def test_download_rejects_path_traversal(tmp_path: Path):
    manager = ModelManager(tmp_path)
    remote = RemoteGGUF("owner/repo", "../outside.gguf", 100)

    with pytest.raises(ValueError):
        manager.download(remote)


def test_installed_projectors_are_not_listed_as_chat_models(tmp_path):
    (tmp_path / "Qwen2.5-VL-7B-Q4_K_M.gguf").write_bytes(b"model")
    (tmp_path / "mmproj-Qwen2.5-VL-f16.gguf").write_bytes(b"projector")
    (tmp_path / "vision.mmproj.gguf").write_bytes(b"projector")
    manager = ModelManager(tmp_path)

    assert [path.name for path in manager.installed_models()] == ["Qwen2.5-VL-7B-Q4_K_M.gguf"]
    assert {path.name for path in manager.installed_projectors()} == {
        "mmproj-Qwen2.5-VL-f16.gguf", "vision.mmproj.gguf",
    }
