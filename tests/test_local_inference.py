import base64
import tempfile
import threading
import unittest
from unittest import mock
import sys
import types
from pathlib import Path

from oblivion.inference import LocalModelRuntime


class FakeModel:
    def __init__(self, response):
        self.response = response
        self.last_options = None
        self.closed = False

    def create_chat_completion(self, **options):
        self.last_options = options
        return self.response

    def close(self):
        self.closed = True


class EmbeddedInferenceTests(unittest.TestCase):
    def make_runtime(self, response):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        runtime = LocalModelRuntime(model_directory=Path(folder.name))
        model = FakeModel(response)
        runtime._model = model
        runtime._load = lambda: None
        return runtime, model

    def test_text_completion_runs_through_embedded_model_api(self):
        runtime, model = self.make_runtime({
            "choices": [{"message": {"content": "Hello."}}]
        })
        result = runtime.complete([{"role": "user", "content": "Hey"}])
        self.assertEqual(result, "Hello.")
        self.assertEqual(model.last_options["messages"][0]["content"], "Hey")
        self.assertFalse(model.last_options["stream"])

    def test_invalid_runtime_limits_fall_back_to_safe_values(self):
        with mock.patch.dict("os.environ", {
            "OBLIVION_CHAT_CONTEXT": "not-a-number",
            "OBLIVION_GPU_BATCH": "-999",
            "OBLIVION_IMAGE_MAX_TOKENS": "999999",
            "OBLIVION_CPU_THREADS": "not-a-number",
        }):
            runtime = LocalModelRuntime()
            self.assertEqual(runtime.context_size, 8192)
            self.assertEqual(runtime._env_int("OBLIVION_GPU_BATCH", 128, 16, 512), 16)
            self.assertEqual(runtime._env_int("OBLIVION_IMAGE_MAX_TOKENS", 256, 64, 1024), 1024)
            self.assertEqual(runtime._env_int("OBLIVION_CPU_THREADS", 12, 2, 64), 12)

    def test_context_budget_trims_old_turns_before_mrope_limit(self):
        runtime, model = self.make_runtime({
            "choices": [{"message": {"content": "Hello."}}]
        })
        runtime.context_size = 512
        runtime._model.tokenize = lambda data, **kwargs: list(data.decode("utf-8"))
        messages = [
            {"role": "system", "content": "S" * 40},
            {"role": "user", "content": "U" * 100},
            {"role": "assistant", "content": "A" * 100},
            {"role": "user", "content": "latest"},
        ]
        fitted, output_tokens = runtime._fit_messages_to_context(messages, 128)
        self.assertEqual(fitted[0]["role"], "system")
        self.assertEqual(fitted[-1]["content"], "latest")
        self.assertLess(len(fitted), len(messages))
        self.assertGreaterEqual(output_tokens, 64)
        self.assertLessEqual(runtime._message_token_count(fitted) + output_tokens + 96, 512)

    def test_context_budget_rejects_unfit_system_prompt_without_context_shift(self):
        runtime, _model = self.make_runtime({
            "choices": [{"message": {"content": "unused"}}]
        })
        runtime.context_size = 256
        runtime._model.tokenize = lambda data, **kwargs: list(data.decode("utf-8"))
        with self.assertRaisesRegex(RuntimeError, "exceed Oblivion's 256-token context"):
            runtime._fit_messages_to_context([
                {"role": "system", "content": "S" * 300},
                {"role": "user", "content": "latest"},
            ], 64)

    def test_json_mode_requests_structured_output(self):
        runtime, model = self.make_runtime({
            "choices": [{"message": {"content": "{\"decisions\":[]}"}}]
        })
        result = runtime.complete(
            [{"role": "user", "content": "Review"}], json_mode=True, temperature=0,
        )
        self.assertEqual(result, "{\"decisions\":[]}")
        self.assertEqual(model.last_options["response_format"], {"type": "json_object"})

    def test_image_is_passed_as_a_data_uri_to_the_same_model(self):
        runtime, model = self.make_runtime({
            "choices": [{"message": {"content": "A game screen."}}]
        })
        runtime.complete(
            [{"role": "user", "content": "Describe this"}],
            image_bytes=b"image-bytes",
        )
        content = model.last_options["messages"][0]["content"]
        self.assertEqual(content[0]["type"], "image_url")
        self.assertEqual(
            content[0]["image_url"]["url"],
            "data:image/jpeg;base64," + base64.b64encode(b"image-bytes").decode("ascii"),
        )
        self.assertEqual(content[1]["text"], "Describe this")

    def test_streaming_emits_each_generated_token(self):
        events = [
            {"choices": [{"delta": {"content": "Hello"}}]},
            {"choices": [{"delta": {"content": " there."}}]},
        ]
        runtime, model = self.make_runtime(iter(events))
        tokens = []
        result = runtime.complete(
            [{"role": "user", "content": "Hey"}], on_delta=tokens.append,
        )
        self.assertEqual(tokens, ["Hello", " there."])
        self.assertEqual(result, "Hello there.")
        self.assertTrue(model.last_options["stream"])

    def test_cancelled_request_does_not_load_or_call_the_model(self):
        runtime, model = self.make_runtime({
            "choices": [{"message": {"content": "unused"}}]
        })
        event = threading.Event()
        event.set()
        with self.assertRaises(InterruptedError):
            runtime.complete([{"role": "user", "content": "Hey"}], cancel_event=event)
        self.assertIsNone(model.last_options)

    def test_close_releases_the_embedded_model(self):
        runtime, model = self.make_runtime({
            "choices": [{"message": {"content": "unused"}}]
        })
        runtime.close()
        self.assertTrue(model.closed)
        self.assertFalse(runtime.loaded)

    def test_missing_model_files_download_from_selected_profile(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = LocalModelRuntime(model_directory=folder)
            downloaded = []

            def fake_download(repo_id, filename, local_dir):
                path = Path(local_dir) / filename
                path.write_bytes(b"model")
                downloaded.append((repo_id, filename))
                return str(path)

            hub = types.ModuleType("huggingface_hub")
            hub.hf_hub_download = fake_download
            utils = types.ModuleType("huggingface_hub.utils")
            utils.disable_progress_bars = lambda: None
            with mock.patch.dict(sys.modules, {
                "huggingface_hub": hub,
                "huggingface_hub.utils": utils,
            }):
                runtime._download_model_files()

            self.assertEqual(downloaded, [
                (runtime.model_repository, runtime.model_filename),
                (runtime.model_repository, runtime.vision_filename),
            ])
            self.assertTrue(runtime.model_path.is_file())
            self.assertTrue(runtime.vision_path.is_file())

    def test_auto_gpu_layers_uses_llama_cpp_all_layers_value(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = LocalModelRuntime(model_directory=folder)
            model_file = Path(folder) / "model.gguf"
            vision_file = Path(folder) / "vision.gguf"
            model_file.write_bytes(b"model")
            vision_file.write_bytes(b"vision")
            runtime.model_path = model_file
            runtime.vision_path = vision_file
            runtime._download_model_files = lambda: None
            calls = []

            class Handler:
                def __init__(self, **kwargs):
                    self.kwargs = kwargs
                def close(self):
                    pass

            class Llama:
                def __init__(self, **kwargs):
                    calls.append(kwargs)
                def close(self):
                    pass

            llama_module = types.ModuleType("llama_cpp")
            llama_module.Llama = Llama
            multimodal = types.ModuleType("llama_cpp.llama_multimodal")
            multimodal.Qwen35ChatHandler = Handler
            with mock.patch.dict(sys.modules, {
                "llama_cpp": llama_module,
                "llama_cpp.llama_multimodal": multimodal,
            }), mock.patch.dict("os.environ", {"OBLIVION_GPU_LAYERS": "auto", "OBLIVION_CPU_THREADS": "128"}):
                runtime._load()
            self.assertEqual(calls[0]["n_gpu_layers"], -1)
            self.assertEqual(calls[0]["n_threads"], 64)
            self.assertTrue(runtime.loaded)
            runtime.close()

    def test_gpu_handler_failure_falls_back_to_cpu_after_partial_attempts(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = LocalModelRuntime(model_directory=folder)
            model_file = Path(folder) / "model.gguf"
            vision_file = Path(folder) / "vision.gguf"
            model_file.write_bytes(b"model")
            vision_file.write_bytes(b"vision")
            runtime.model_path = model_file
            runtime.vision_path = vision_file
            runtime._download_model_files = lambda: None
            handlers = []
            calls = []

            class Handler:
                def __init__(self, **kwargs):
                    handlers.append(kwargs["use_gpu"])
                    if kwargs["use_gpu"]:
                        raise RuntimeError("CUDA projector unavailable")
                def close(self):
                    pass

            class Llama:
                def __init__(self, **kwargs):
                    calls.append(kwargs)
                    if kwargs["n_gpu_layers"] > 0:
                        raise RuntimeError("Insufficient GPU memory")
                def close(self):
                    pass

            llama_module = types.ModuleType("llama_cpp")
            llama_module.Llama = Llama
            multimodal = types.ModuleType("llama_cpp.llama_multimodal")
            multimodal.Qwen35ChatHandler = Handler
            with mock.patch.dict(sys.modules, {
                "llama_cpp": llama_module,
                "llama_cpp.llama_multimodal": multimodal,
            }), mock.patch.dict("os.environ", {"OBLIVION_GPU_LAYERS": "auto"}):
                runtime._load()
            self.assertEqual(handlers, [True, False, False, False, False])
            self.assertEqual([call["n_gpu_layers"] for call in calls], [24, 16, 8, 0])
            runtime.close()

    def test_auto_gpu_offload_reduces_layers_when_full_offload_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = LocalModelRuntime(model_directory=folder)
            model_file = Path(folder) / "model.gguf"
            vision_file = Path(folder) / "vision.gguf"
            model_file.write_bytes(b"model")
            vision_file.write_bytes(b"vision")
            runtime.model_path = model_file
            runtime.vision_path = vision_file
            runtime._download_model_files = lambda: None
            calls = []
            handlers = []

            class Handler:
                def __init__(self, **kwargs):
                    handlers.append(kwargs["use_gpu"])
                def close(self):
                    pass

            class Llama:
                def __init__(self, **kwargs):
                    calls.append(kwargs["n_gpu_layers"])
                    if kwargs["n_gpu_layers"] == -1:
                        raise RuntimeError("Full model does not fit in VRAM")
                def close(self):
                    pass

            llama_module = types.ModuleType("llama_cpp")
            llama_module.Llama = Llama
            multimodal = types.ModuleType("llama_cpp.llama_multimodal")
            multimodal.Qwen35ChatHandler = Handler
            with mock.patch.dict(sys.modules, {
                "llama_cpp": llama_module,
                "llama_cpp.llama_multimodal": multimodal,
            }), mock.patch.dict("os.environ", {"OBLIVION_GPU_LAYERS": "auto"}):
                runtime._load()
            self.assertEqual(calls, [-1, 24])
            self.assertEqual(handlers, [True, False])
            runtime.close()

    def test_bundled_engine_exposes_qwen35_multimodal_handler(self):
        from llama_cpp import Llama
        from llama_cpp.llama_multimodal import Qwen35ChatHandler
        self.assertTrue(callable(Llama))
        self.assertTrue(callable(Qwen35ChatHandler))

    def test_runtime_does_not_create_or_call_a_local_http_server(self):
        from pathlib import Path
        source = Path("src/oblivion/inference.py").read_text(encoding="utf-8").casefold()
        for forbidden in ("requests.post", "127.0.0.1", "/api/chat", "subprocess.popen"):
            self.assertNotIn(forbidden, source)


if __name__ == "__main__":
    unittest.main()
