# Third-party notices

Oblivion uses the following local inference components:

- **llama.cpp**: MIT License. https://github.com/ggml-org/llama.cpp
- **llama-cpp-python (JamePeng fork)**: MIT License. https://github.com/JamePeng/llama-cpp-python
- **Qwen3.5 9B model and GGUF vision projector**: Qwen model license is Apache License 2.0. The quantized GGUF files are downloaded from https://huggingface.co/gguf/Qwen3.5-9B-GGUF and remain outside the application runtime archive.

Oblivion also uses the following local text-to-speech components:

- **kokoro-onnx**: MIT License. https://github.com/thewh1teagle/kokoro-onnx
- **Kokoro-82M model and voice packs**: Apache License 2.0. https://huggingface.co/hexgrad/Kokoro-82M
- **ONNX Runtime**: MIT License. https://github.com/microsoft/onnxruntime
- **eSpeak NG / espeakng-loader**: GPL-3.0. https://github.com/espeak-ng/espeak-ng and https://github.com/thewh1teagle/espeakng-loader
- **phonemizer**: GPL-3.0. https://github.com/bootphon/phonemizer

The Qwen3.5 language model and vision projector are downloaded on first launch and kept in the user's local application data directory. They are not included in the application runtime archive. The llama.cpp Python runtime is bundled with the application and performs inference in-process; it does not start a local API server. Preserve upstream license texts and notices when redistributing the bundled runtime.
