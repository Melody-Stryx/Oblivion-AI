# Third-party notices

Oblivion uses the following local text-to-speech components:

- **kokoro-onnx**: MIT License. https://github.com/thewh1teagle/kokoro-onnx
- **Kokoro-82M model and voice packs**: Apache License 2.0. https://huggingface.co/hexgrad/Kokoro-82M
- **ONNX Runtime**: MIT License. https://github.com/microsoft/onnxruntime
- **eSpeak NG / espeakng-loader**: GPL-3.0. https://github.com/espeak-ng/espeak-ng and https://github.com/thewh1teagle/espeakng-loader
- **phonemizer**: GPL-3.0. https://github.com/bootphon/phonemizer

The application downloads the Kokoro model and voice pack on first use and keeps them in the user's local application data directory. Model and voice files are not included in the application runtime archive. Preserve upstream license texts and notices when redistributing the bundled runtime.
