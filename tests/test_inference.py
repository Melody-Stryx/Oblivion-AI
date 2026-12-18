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
            self.kwargs = None

        def create_chat_completion(self, *, messages, **kwargs):
            self.messages = messages
            self.kwargs = kwargs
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
    assert fake.kwargs["reasoning_budget"] == 0
    assert result == "Answer"


def test_gpt_oss_uses_recommended_sampling_for_chat_and_completion():
    class FakeModel:
        def __init__(self):
            self.calls = []

        def create_chat_completion(self, *, messages, **kwargs):
            self.calls.append(kwargs)
            return iter([{
                "choices": [{"delta": {"content": "Answer"}}]
            }])

    runtime = LocalModel()
    fake = FakeModel()
    runtime._model = fake
    runtime._loaded_path = "C:/models/gpt-oss-20b-MXFP4.gguf"

    assert "".join(runtime.stream([
        {"role": "user", "content": "Explain this carefully"}
    ])) == "Answer"
    assert runtime.complete([
        {"role": "user", "content": "Return a structured result"}
    ]) == "Answer"

    for options in fake.calls:
        assert options["temperature"] == 1.0
        assert options["top_p"] == 1.0
        assert options["repeat_penalty"] == 1.0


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
    assert fake.kwargs["reasoning_budget"] == 128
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



def test_stream_trims_old_conversation_history_to_fit_context():
    class FakeModel:
        def __init__(self):
            self.messages = None

        def n_ctx(self):
            return 2048

        def tokenize(self, content, add_bos=False):
            return content.decode("utf-8").split()

        def detokenize(self, tokens):
            return " ".join(tokens).encode("utf-8")

        def create_chat_completion(self, *, messages, **kwargs):
            self.messages = messages
            return iter([{"choices": [{"delta": {"content": "Answer"}}]}])

    runtime = LocalModel()
    fake = FakeModel()
    runtime._model = fake
    messages = [
        {"role": "system", "content": "core " * 300},
        {"role": "user", "content": "old turn " * 500},
        {"role": "assistant", "content": "old reply " * 500},
        {"role": "user", "content": "recent turn " * 500},
        {"role": "assistant", "content": "recent reply " * 500},
        {"role": "user", "content": "Boo"},
    ]

    assert "".join(runtime.stream(messages, max_tokens=256)) == "Answer"
    assert fake.messages[0]["role"] == "system"
    assert fake.messages[-1]["content"] == "Boo"
    assert not any("old turn" in item["content"] for item in fake.messages)
    assert sum(runtime._message_token_count(item) for item in fake.messages) <= 2048 - 256 - 128


def test_complete_also_bounds_prompt_to_model_context():
    class FakeModel:
        def __init__(self):
            self.messages = None

        def n_ctx(self):
            return 2048

        def tokenize(self, content, add_bos=False):
            return content.decode("utf-8").split()

        def detokenize(self, tokens):
            return " ".join(tokens).encode("utf-8")

        def create_chat_completion(self, *, messages, **kwargs):
            self.messages = messages
            return iter([{"choices": [{"delta": {"content": "ok"}}]}])

    runtime = LocalModel()
    fake = FakeModel()
    runtime._model = fake
    messages = [
        {"role": "system", "content": "instructions " * 700},
        {"role": "user", "content": "older " * 700},
        {"role": "assistant", "content": "newer " * 700},
        {"role": "user", "content": "latest"},
    ]

    assert runtime.complete(messages, max_tokens=128) == "ok"
    assert fake.messages[-1]["content"] == "latest"
    assert sum(runtime._message_token_count(item) for item in fake.messages) <= 2048 - 128 - 128


def test_adaptive_reasoning_reserves_deep_budget_for_complex_tasks():
    runtime = LocalModel()
    assert runtime._reasoning_budget([{"role": "user", "content": "Hello"}]) == 0
    assert runtime._reasoning_budget([{"role": "user", "content": "Debug this traceback"}]) == 384
    assert runtime._reasoning_budget([{"role": "user", "content": "Please implement and refactor this module"}]) == 384


def test_adaptive_reasoning_recognises_buffy_canon_and_lore_questions():
    runtime = LocalModel()
    messages = [
        {"role": "user", "content": "Let's play a Buffy game."},
        {"role": "assistant", "content": "All right."},
        {"role": "user", "content": "How does the resurrection spell work in canon?"},
    ]
    assert runtime._reasoning_budget(messages) == 384


def test_routine_replies_stay_on_fast_path_even_in_a_complex_conversation():
    runtime = LocalModel()
    messages = [
        {"role": "user", "content": "We're discussing Buffy canon and timelines."},
        {"role": "assistant", "content": "Understood."},
        {"role": "user", "content": "Okay."},
    ]
    assert runtime._reasoning_budget(messages) == 0


def test_adaptive_reasoning_uses_medium_budget_for_open_ended_questions():
    runtime = LocalModel()
    assert runtime._reasoning_budget([
        {"role": "user", "content": "Can you explain how this works?"}
    ]) == 128


def test_token_count_cache_reuses_unchanged_prompt_tokens():
    class FakeModel:
        def __init__(self):
            self.calls = 0
        def tokenize(self, content, add_bos=False):
            self.calls += 1
            return content.decode("utf-8").split()

    runtime = LocalModel()
    fake = FakeModel()
    runtime._model = fake
    message = {"role": "system", "content": "stable system prompt"}
    assert runtime._message_token_count(message) == runtime._message_token_count(message)
    assert fake.calls == 1


def test_fast_path_caps_output_budget_and_disables_reasoning():
    class FakeModel:
        def __init__(self):
            self.kwargs = None
        def create_chat_completion(self, *, messages, **kwargs):
            self.kwargs = kwargs
            return iter([{"choices": [{"delta": {"content": "Quick answer"}}]}])

    runtime = LocalModel()
    fake = FakeModel()
    runtime._model = fake
    assert "".join(runtime.stream([{"role": "user", "content": "Hi"}], max_tokens=1024)) == "Quick answer"
    assert fake.kwargs["reasoning_budget"] == 0
    assert fake.kwargs["max_tokens"] == 256


def test_fast_path_uses_smaller_context_budget():
    class FakeModel:
        def n_ctx(self):
            return 8192

        def tokenize(self, content, add_bos=False):
            return content.decode("utf-8").split()

        def detokenize(self, tokens):
            return " ".join(tokens).encode("utf-8")

    runtime = LocalModel()
    runtime._model = FakeModel()
    messages = [
        {"role": "system", "content": "instructions " * 200},
        {"role": "user", "content": "older context " * 400},
        {"role": "assistant", "content": "older response " * 400},
        {"role": "user", "content": "latest question"},
    ]

    fitted = runtime._fit_messages_to_context(
        messages, 384, context_limit_override=4096,
    )
    assert fitted[-1]["content"] == "latest question"
    assert sum(runtime._message_token_count(item) for item in fitted) <= 4096 - 384 - 128



def test_live_source_evidence_precedes_optional_system_context():
    class FakeModel:
        def tokenize(self, content, add_bos=False):
            return content.decode("utf-8").split()

    runtime = LocalModel()
    runtime._model = FakeModel()
    messages = [
        {"role": "system", "content": "CORE INSTRUCTIONS " * 80},
        {"role": "system", "content": "OPTIONAL MEMORY CONTEXT " * 500},
        {"role": "system", "content": "CURRENT SOURCE INSPECTION\nclass Runtime: pass " * 180},
        {"role": "user", "content": "Inspect the current architecture."},
    ]

    fitted = runtime._fit_messages_to_context(
        messages, 1024, context_limit_override=4096,
    )
    system_text = "\n".join(
        item["content"] for item in fitted if item["role"] == "system"
    )

    assert "CORE INSTRUCTIONS" in system_text
    assert "CURRENT SOURCE INSPECTION" in system_text
    assert system_text.count("class Runtime: pass") == 180


def test_token_count_cache_is_bounded_by_bytes_and_entry_count():
    class FakeModel:
        def tokenize(self, content, add_bos=False):
            return content.decode("utf-8").split()

    runtime = LocalModel()
    runtime._model = FakeModel()
    for index in range(runtime._TOKEN_CACHE_MAX_ENTRIES + 20):
        runtime._message_token_count({"content": f"unique prompt {index}"})
    assert len(runtime._token_count_cache) <= runtime._TOKEN_CACHE_MAX_ENTRIES
    assert runtime._token_count_cache_bytes <= runtime._TOKEN_CACHE_MAX_BYTES

    large = "x" * (runtime._TOKEN_CACHE_MAX_ITEM_BYTES + 1)
    runtime._message_token_count({"content": large})
    assert large not in runtime._token_count_cache


def test_close_releases_token_cache_accounting():
    runtime = LocalModel()
    runtime._token_count_cache["cached prompt"] = 4
    runtime._token_count_cache_bytes = len("cached prompt")
    runtime.close()
    assert not runtime._token_count_cache
    assert runtime._token_count_cache_bytes == 0


def test_multimodal_message_budget_counts_images_without_counting_base64():
    runtime = LocalModel()
    message = {
        "role": "user",
        "content": [
            {"type": "text", "text": "What is in this picture?"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + "A" * 50000}},
        ],
    }
    count = runtime._message_token_count(message)
    assert count < 1100
    assert count >= 1024


def test_multimodal_context_truncation_preserves_image_parts():
    class FakeModel:
        def tokenize(self, content, add_bos=False):
            return content.decode("utf-8").split()

        def detokenize(self, tokens):
            return " ".join(tokens).encode("utf-8")

        def n_ctx(self):
            return 2048

    runtime = LocalModel()
    runtime._model = FakeModel()
    image = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,abc"}}
    fitted = runtime._truncate_message({
        "role": "user",
        "content": [{"type": "text", "text": "word " * 1000}, image],
    }, 256)
    assert image in fitted["content"]
    assert len(fitted["content"][0]["text"].split()) < 1000


def test_load_configures_native_multimodal_handler(tmp_path, monkeypatch):
    import sys
    import types

    model_path = tmp_path / "chat.gguf"
    projector_path = tmp_path / "mmproj-chat.gguf"
    model_path.write_bytes(b"model")
    projector_path.write_bytes(b"projector")
    captured = {}

    class FakeLlama:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def close(self):
            pass

    package = types.ModuleType("llama_cpp")
    package.__path__ = []
    package.Llama = FakeLlama
    monkeypatch.setitem(sys.modules, "llama_cpp", package)

    runtime = LocalModel()
    runtime.load(str(model_path), mmproj_path=str(projector_path))

    assert runtime.supports_vision
    assert captured["mmproj_path"] == str(projector_path)
    assert captured["n_batch"] == 128
    assert captured["n_gpu_layers"] == -1
    assert "chat_handler" not in captured


def test_structured_json_uses_supported_qwen3_thinking_switch_and_schema():
    class FakeModel:
        def __init__(self):
            self.messages = None
            self.kwargs = None

        def create_chat_completion(self, *, messages, **kwargs):
            self.messages = messages
            self.kwargs = kwargs
            return iter([{"choices": [{"delta": {"content": '{\"action\":\"finish\",\"answer\":\"ok\"}'}}]}])

    runtime = LocalModel()
    fake = FakeModel()
    runtime._model = fake
    runtime._loaded_path = "C:/models/Qwen3-14B-Q4_K_M.gguf"

    assert runtime.complete(
        [{"role": "system", "content": "Return an action."},
         {"role": "user", "content": "Inspect the project."}],
        structured_json=True,
    ) == '{"action":"finish","answer":"ok"}'
    assert fake.messages[-1]["content"].endswith("\n/no_think")
    assert fake.kwargs["reasoning_budget"] == 0
    assert "chat_template_kwargs" not in fake.kwargs
    assert fake.kwargs["response_format"]["type"] == "json_object"
    assert "schema" in fake.kwargs["response_format"]
    assert "json_schema" not in fake.kwargs["response_format"]

def test_thoughts_are_visible_only_when_show_thinking_is_on():
    chunks = iter(["Answer ", "<think>private reasoning", "</think>", " done"])
    assert "".join(_filter_reasoning_chunks(chunks, include_reasoning=True)) == (
        "Answer private reasoning done"
    )

    hidden = iter(["Answer ", "<think>private reasoning", "</think>", " done"])
    assert "".join(_filter_reasoning_chunks(hidden)) == "Answer  done"



def test_fast_path_caps_output_token_budget():
    class FakeModel:
        def __init__(self):
            self.kwargs = None
        def create_chat_completion(self, *, messages, **kwargs):
            self.kwargs = kwargs
            return iter([
                {"choices": [{"delta": {"content": "Answer"}}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            ])

    runtime = LocalModel()
    fake = FakeModel()
    runtime._model = fake
    assert "".join(runtime.stream(
        [{"role": "user", "content": "Hi"}], max_tokens=1024
    )) == "Answer"
    assert fake.kwargs["max_tokens"] == 256


def test_stream_reports_output_token_limit_truncation():
    class FakeModel:
        def create_chat_completion(self, *, messages, **kwargs):
            return iter([
                {"choices": [{"delta": {"content": "Partial answer"}}]},
                {"choices": [{"delta": {}, "finish_reason": "length"}]},
            ])

    runtime = LocalModel()
    runtime._model = FakeModel()
    result = "".join(runtime.stream(
        [{"role": "user", "content": "Explain"}], max_tokens=64
    ))
    assert "Partial answer" in result
    assert "Generation limit reached" in result


def test_show_thinking_routine_turn_gets_small_thought_budget():
    class FakeModel:
        def __init__(self):
            self.kwargs = None
            self.messages = None

        def create_chat_completion(self, *, messages, **kwargs):
            self.messages = messages
            self.kwargs = kwargs
            return iter([{
                "choices": [{"delta": {"content": "Not much. You?"}}]
            }])

    runtime = LocalModel()
    fake = FakeModel()
    runtime._model = fake

    result = "".join(runtime.stream(
        [{"role": "system", "content": "You are Oblivion."},
         {"role": "user", "content": "Sup?"}],
        show_thinking=True,
    ))

    # Shown thoughts: a greeting gets a small thought budget, a brief
    # reserve on top of the lean 256-token reply cap, and the lifelike
    # inner-voice instruction. No /no_think: she always thinks.
    assert fake.kwargs["reasoning_budget"] == 64
    assert fake.kwargs["max_tokens"] == 384
    assert not fake.messages[-1]["content"].endswith("\n/no_think")
    assert "SHOW YOUR THINKING" in fake.messages[0]["content"]
    assert "italic" in fake.messages[0]["content"]
    assert "DIRECT ANSWER" not in fake.messages[0]["content"]
    assert result == "Not much. You?"


def test_show_thinking_does_not_change_adaptive_budget_when_already_deep():
    class FakeModel:
        def __init__(self):
            self.kwargs = None

        def create_chat_completion(self, *, messages, **kwargs):
            self.kwargs = kwargs
            return iter([{"choices": [{"delta": {"content": "Answer"}}]}])

    runtime = LocalModel()
    fake = FakeModel()
    runtime._model = fake
    list(runtime.stream(
        [{"role": "user", "content": "Debug this traceback"}],
        show_thinking=True,
    ))
    assert fake.kwargs["reasoning_budget"] == 384
    # Deep reasoning gets a bounded reserve while preserving the answer budget.
    assert fake.kwargs["max_tokens"] == 2560

def test_template_system_order_error_retries_with_instructions_in_user_message():
    class FakeModel:
        def __init__(self):
            self.calls = []

        def create_chat_completion(self, *, messages, **kwargs):
            self.calls.append(messages)
            if any(item.get("role") == "system" for item in messages):
                raise ValueError("System message must be at the beginning.")
            return iter([{
                "choices": [{"delta": {"content": "Architecture inspection complete."}}]
            }])

    runtime = LocalModel()
    fake = FakeModel()
    runtime._model = fake

    result = "".join(runtime.stream([
        {"role": "user", "content": "Inspect your current architecture."},
        {"role": "system", "content": "You are Oblivion. Be accurate."},
    ]))

    assert result == "Architecture inspection complete."
    assert len(fake.calls) == 2
    assert fake.calls[0][0]["role"] == "system"
    assert all(item["role"] != "system" for item in fake.calls[1])
    assert "You are Oblivion. Be accurate." in fake.calls[1][0]["content"]
    assert "Inspect your current architecture." in fake.calls[1][0]["content"]


def test_complete_also_retries_template_system_order_error():
    class FakeModel:
        def create_chat_completion(self, *, messages, **kwargs):
            if any(item.get("role") == "system" for item in messages):
                raise ValueError("System message must be at the beginning.")
            return iter([{
                "choices": [{"delta": {"content": "Recovered completion."}}]
            }])

    runtime = LocalModel()
    runtime._model = FakeModel()

    result = runtime.complete([
        {"role": "system", "content": "Follow these instructions."},
        {"role": "user", "content": "Explain the failure."},
    ])

    assert result == "Recovered completion."


def test_complete_constrains_structured_json_without_unsupported_template_kwargs():
    class FakeModel:
        def __init__(self):
            self.messages = None
            self.kwargs = None

        # Match the supported completion arguments used by the installed
        # llama-cpp-python adapter. An unsupported keyword must fail this test.
        def create_chat_completion(
            self, *, messages, max_tokens, temperature, reasoning_budget,
            stream, response_format,
        ):
            self.messages = messages
            self.kwargs = {
                "max_tokens": max_tokens,
                "temperature": temperature,
                "reasoning_budget": reasoning_budget,
                "stream": stream,
                "response_format": response_format,
            }
            return iter([{
                "choices": [{"delta": {"content": '{"action":"finish","answer":"Done."}'}}]
            }])

    runtime = LocalModel()
    fake = FakeModel()
    runtime._model = fake
    runtime._loaded_path = "C:/models/Qwen3-14B-Q4_K_M.gguf"

    result = runtime.complete(
        [{"role": "user", "content": "Choose an execution action."}],
        structured_json=True,
    )

    assert result == '{"action":"finish","answer":"Done."}'
    assert fake.messages[-1]["content"].endswith("\n/no_think")
    assert fake.kwargs["reasoning_budget"] == 0
    response_format = fake.kwargs["response_format"]
    assert response_format["type"] == "json_object"
    assert "schema" in response_format
    assert "json_schema" not in response_format
    schema = response_format["schema"]
    assert schema["properties"]["action"]["enum"][-1] == "finish"
    assert schema["required"] == ["action"]
    assert fake.kwargs["stream"] is True


def test_background_completion_defers_when_cpu_is_busy(monkeypatch):
    import pytest
    from oblivion.inference import InferenceInterruptedError

    class Memory:
        percent = 40.0
        available = 16 * (1024 ** 3)

    class FakeModel:
        calls = 0

        def create_chat_completion(self, *, messages, **kwargs):
            self.calls += 1
            return iter([{"choices": [{"delta": {"content": "should not run"}}]}])

    monkeypatch.setattr("oblivion.inference.psutil.cpu_percent", lambda interval=None: 82.0)
    monkeypatch.setattr("oblivion.inference.psutil.virtual_memory", lambda: Memory())
    runtime = LocalModel()
    fake = FakeModel()
    runtime._model = fake

    with pytest.raises(InferenceInterruptedError, match="CPU load is 82%"):
        runtime.complete([{"role": "user", "content": "Background task"}], background=True)
    assert fake.calls == 0


def test_background_completion_uses_two_threads_and_foreground_restores_configured_threads(monkeypatch):
    class Memory:
        percent = 40.0
        available = 16 * (1024 ** 3)

    class FakeModel:
        def __init__(self):
            self.thread_counts = []

        def set_n_threads(self, count):
            self.thread_counts.append(count)

        def create_chat_completion(self, *, messages, **kwargs):
            return iter([{"choices": [{"delta": {"content": "done"}}]}])

    monkeypatch.setattr("oblivion.inference.psutil.cpu_percent", lambda interval=None: 12.0)
    monkeypatch.setattr("oblivion.inference.psutil.virtual_memory", lambda: Memory())
    runtime = LocalModel()
    fake = FakeModel()
    runtime._model = fake
    runtime._configured_threads = 8

    assert runtime.complete(
        [{"role": "user", "content": "Background task"}], background=True
    ) == "done"
    assert fake.thread_counts == [2]

    assert "".join(runtime.stream(
        [{"role": "user", "content": "Foreground chat"}]
    )) == "done"
    assert fake.thread_counts == [2, 8]



def test_visible_thinking_allows_reconsideration_without_forced_restart():
    class FakeModel:
        def __init__(self):
            self.calls = 0

        def create_chat_completion(self, *, messages, **kwargs):
            self.calls += 1
            assert "SHOW YOUR THINKING" in messages[0]["content"]
            assert "first-person inner voice" in messages[0]["content"]
            return iter([
                {"choices": [{"delta": {"reasoning_content": (
                    "I should check the previous turn before answering. "
                    "The previous output was an error, not a request. "
                    "I can answer the greeting directly. "
                    "I should check the previous turn before answering. "
                    "The previous output was an error, not a request. "
                    "I can answer the greeting directly. "
                )}}]},
                {"choices": [{"delta": {"content": "Sup? What's up?"},
                              "finish_reason": "stop"}]},
            ])

    runtime = LocalModel()
    fake = FakeModel()
    runtime._model = fake

    result = "".join(runtime.stream(
        [{"role": "system", "content": "You are Oblivion."},
         {"role": "user", "content": "Debug this reasoning loop and explain how to improve it."}],
        show_thinking=True,
    ))

    assert "Sup? What's up?" in result
    assert "Reasoning loop detected" not in result
    assert fake.calls == 1


def test_routine_turn_gets_direct_answer_instruction_for_any_model():
    class FakeModel:
        def __init__(self):
            self.messages = None
            self.kwargs = None

        def create_chat_completion(self, *, messages, **kwargs):
            self.messages = messages
            self.kwargs = kwargs
            return iter([{"choices": [{"delta": {"content": "Morning."}}]}])

    runtime = LocalModel()
    fake = FakeModel()
    runtime._model = fake
    runtime._loaded_path = "C:/models/some-other-model.gguf"
    result = "".join(runtime.stream([
        {"role": "system", "content": "You are Oblivion."},
        {"role": "user", "content": "Morning"},
    ]))
    assert result == "Morning."
    system = next(m for m in fake.messages if m["role"] == "system")
    assert "DIRECT ANSWER" in system["content"]
    assert "no planning sections" in system["content"]
    # Thoughts hidden: routine turn stays fast/direct, no thought budget.
    assert fake.kwargs["reasoning_budget"] == 0
    assert "SHOW YOUR THINKING" not in system["content"]


def test_show_thinking_routine_turn_skips_direct_answer_instruction():
    class FakeModel:
        def __init__(self):
            self.messages = None

        def create_chat_completion(self, *, messages, **kwargs):
            self.messages = messages
            return iter([{"choices": [{"delta": {"content": "Morning."}}]}])

    runtime = LocalModel()
    fake = FakeModel()
    runtime._model = fake
    runtime._loaded_path = "C:/models/some-other-model.gguf"
    "".join(runtime.stream(
        [
            {"role": "system", "content": "You are Oblivion."},
            {"role": "user", "content": "Morning"},
        ],
        show_thinking=True,
    ))
    system = next(m for m in fake.messages if m["role"] == "system")
    assert "DIRECT ANSWER" not in system["content"]


def test_routine_turn_detection():
    from oblivion.inference import is_routine_turn

    assert is_routine_turn("Morning")
    assert is_routine_turn("thanks!")
    assert not is_routine_turn("Explain quantum tunnelling")
    assert not is_routine_turn("")


def test_long_output_request_keeps_configured_budget_on_fast_path():
    class FakeModel:
        def __init__(self):
            self.kwargs = None

        def create_chat_completion(self, *, messages, **kwargs):
            self.kwargs = kwargs
            return iter([{"choices": [{"delta": {"content": "Story."}}]}])

    runtime = LocalModel()
    fake = FakeModel()
    runtime._model = fake
    # Short statement, no question mark: fast path, but long-form request.
    "".join(runtime.stream(
        [{"role": "user", "content": "Write a story about a lighthouse"}],
        max_tokens=1024,
    ))
    assert fake.kwargs["max_tokens"] == 1024


def test_hidden_thinking_still_thinks_on_deep_prompt():
    class FakeModel:
        def __init__(self):
            self.messages = None
            self.kwargs = None

        def create_chat_completion(self, *, messages, **kwargs):
            self.messages = messages
            self.kwargs = kwargs
            return iter([{"choices": [{"delta": {"content": "Answer."}}]}])

    runtime = LocalModel()
    fake = FakeModel()
    runtime._model = fake
    runtime._loaded_path = "C:/models/Qwen3-9B.gguf"
    result = "".join(runtime.stream(
        [
            {"role": "system", "content": "You are Oblivion."},
            {"role": "user", "content": "Debug this traceback and audit the codebase"},
        ],
        max_tokens=1024,
        show_thinking=False,
    ))
    assert result == "Answer."
    # Hidden is visibility only: she still deliberates, with reserve.
    assert fake.kwargs["reasoning_budget"] == 384
    assert fake.kwargs["max_tokens"] > 1024
    system = next(m for m in fake.messages if m["role"] == "system")
    assert "DIRECT ANSWER" not in system["content"]
    assert "SHOW YOUR THINKING" not in system["content"]
    assert not fake.messages[-1]["content"].endswith("\n/no_think")


def test_shown_thought_is_italic_blockquote_then_plain_reply():
    class FakeModel:
        def create_chat_completion(self, *, messages, **kwargs):
            return iter([
                {"choices": [{"delta": {"reasoning_content":
                    "Morning already. I wonder how she slept.\n"}}]},
                {"choices": [{"delta": {"content": "Morning, Melody."},
                              "finish_reason": "stop"}]},
            ])

    runtime = LocalModel()
    runtime._model = FakeModel()
    result = "".join(runtime.stream(
        [{"role": "system", "content": "You are Oblivion."},
         {"role": "user", "content": "Morning"}],
        show_thinking=True,
    ))
    assert result == (
        "> *Morning already. I wonder how she slept.*\n\nMorning, Melody."
    )
