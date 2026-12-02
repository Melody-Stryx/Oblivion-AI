from threading import Event

import pytest

from oblivion.inference import LocalModel, ModelNotConfiguredError, _filter_reasoning_chunks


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



def test_reasoning_blocks_are_removed_across_stream_chunks():
    chunks = iter(["Hello ", "<thi", "nk>private thoughts", "</thi", "nk>World"])
    assert "".join(_filter_reasoning_chunks(chunks)) == "Hello World"


def test_unclosed_reasoning_block_is_not_exposed():
    chunks = iter(["Visible", "<think>private thoughts without a closing tag"])
    assert "".join(_filter_reasoning_chunks(chunks)) == "Visible"



def test_qwen3_reasoning_mode_is_not_disabled_and_private_tokens_are_filtered():
    class FakeModel:
        def __init__(self):
            self.messages = None

        def create_chat_completion(self, *, messages, **kwargs):
            self.messages = messages
            return iter([
                {"choices": [{"delta": {"content": "<think>private reasoning</think>Answer"}}]}
            ])

    runtime = LocalModel()
    fake = FakeModel()
    runtime._model = fake
    runtime._loaded_path = "C:/models/Qwen3-14B-Q4_K_M.gguf"

    result = "".join(runtime.stream([{"role": "user", "content": "Solve this"}]))

    assert fake.messages[-1]["content"] == "Solve this"
    assert "/no_think" not in fake.messages[-1]["content"]
    assert result == "Answer"


def test_complete_uses_non_streaming_local_completion_and_filters_reasoning():
    class FakeModel:
        def __init__(self):
            self.kwargs = None

        def create_chat_completion(self, *, messages, **kwargs):
            self.kwargs = kwargs
            return iter([{
                "choices": [{"delta": {"content": '<think>private</think>{"memories":[]}'}}]
            }])

    runtime = LocalModel()
    fake = FakeModel()
    runtime._model = fake
    result = runtime.complete([{"role": "user", "content": "Extract memories"}])

    assert fake.kwargs["stream"] is True
    assert result == '{"memories":[]}'



def test_background_completion_is_interrupted_for_foreground_chat():
    from oblivion.inference import InferenceInterruptedError

    class FakeModel:
        def create_chat_completion(self, *, messages, **kwargs):
            def chunks():
                yield {"choices": [{"delta": {"content": "partial"}}]}
                runtime.prioritize_foreground()
                yield {"choices": [{"delta": {"content": "not consumed"}}]}
            return chunks()

    runtime = LocalModel()
    runtime._model = FakeModel()
    with pytest.raises(InferenceInterruptedError):
        runtime.complete(
            [{"role": "user", "content": "Background task"}],
            background=True,
        )


def test_foreground_completion_ignores_background_priority_flag():
    class FakeModel:
        def create_chat_completion(self, *, messages, **kwargs):
            return iter([{
                "choices": [{"delta": {"content": "foreground answer"}}]
            }])

    runtime = LocalModel()
    runtime._model = FakeModel()
    runtime.prioritize_foreground()
    assert runtime.complete(
        [{"role": "user", "content": "Chat"}],
        background=False,
    ) == "foreground answer"
