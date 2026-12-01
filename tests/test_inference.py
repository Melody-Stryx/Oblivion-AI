from threading import Event

import pytest

from oblivion.inference import LocalModel, ModelNotConfiguredError


def test_model_requires_existing_gguf(tmp_path):
    runtime = LocalModel()
    with pytest.raises(ModelNotConfiguredError):
        runtime.load(str(tmp_path / "missing.gguf"))
    invalid = tmp_path / "model.bin"
    invalid.write_bytes(b"not a model")
    with pytest.raises(ModelNotConfiguredError):
        runtime.load(str(invalid))


def test_stream_requires_loaded_model():
    runtime = LocalModel()
    with pytest.raises(ModelNotConfiguredError):
        list(runtime.stream([{"role": "user", "content": "Hello"}]))


def test_close_is_safe_without_model():
    LocalModel().close()
