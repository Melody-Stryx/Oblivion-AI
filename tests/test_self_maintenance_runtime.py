from __future__ import annotations

from pathlib import Path

import pytest

from oblivion.app import ModelLoadWorker
from oblivion.self_maintenance import SelfMaintenanceEngine


class _Model:
    def __init__(self, first_error: Exception):
        self.first_error = first_error
        self.calls = []

    def load(self, path, *, context_size, threads, mmproj_path=None):
        self.calls.append(mmproj_path)
        if mmproj_path is not None:
            raise self.first_error


def test_model_load_worker_falls_back_to_text_when_projector_is_incompatible():
    model = _Model(RuntimeError(
        "mtmd_init_from_file: mismatch between text model (n_embd = 5120) "
        "and mmproj (n_embd = 16384)"
    ))
    worker = ModelLoadWorker(
        model, "model.gguf", 8192, 8, "mmproj-Qwen3VL.gguf"
    )
    completed = []
    failed = []
    worker.completed.connect(lambda *args: completed.append(args))
    worker.failed.connect(failed.append)

    worker.run()

    assert model.calls == ["mmproj-Qwen3VL.gguf", None]
    assert not failed
    assert completed[0][0:2] == ("model.gguf", "")
    assert "incompatible" in completed[0][2]


def test_model_load_worker_does_not_hide_unrelated_model_errors():
    model = _Model(RuntimeError("CUDA out of memory"))
    worker = ModelLoadWorker(
        model, "model.gguf", 8192, 8, "mmproj.gguf"
    )
    completed = []
    failed = []
    worker.completed.connect(lambda *args: completed.append(args))
    worker.failed.connect(failed.append)

    worker.run()

    assert model.calls == ["mmproj.gguf"]
    assert not completed
    assert "CUDA out of memory" in failed[0]


def test_automatic_recovery_is_persisted(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "oblivion.self_maintenance.data_directory", lambda: tmp_path
    )
    engine = SelfMaintenanceEngine(project_root=tmp_path)

    incident = engine.record_automatic_recovery(
        category="model_projector_mismatch",
        summary="Loaded text model without incompatible projector.",
        details="n_embd mismatch",
        repaired_settings={"mmproj_path": ""},
    )

    assert incident["status"] == "recovered"
    saved = engine._history()
    assert len(saved) == 1
    assert saved[0]["repair"]["repaired_settings"]["mmproj_path"] == ""
