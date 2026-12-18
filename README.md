# Oblivion AI

Oblivion is a local AI companion created by Melody. The language model,
conversation history, learned memories, and optional speech models run on the
user's own machine.

## Supported Windows install

On Windows, use:

```bat
launch.bat
```

That is the supported install and update path. The launcher:

- updates the project files from GitHub;
- downloads the default Qwen3-14B GGUF model if no usable model exists;
- creates the application environment;
- installs the CUDA build of `llama-cpp-python` for GPU offload;
- creates the separate native speech environment;
- generates Oblivion's VoiceDesign voice reference if it does not exist yet;
- starts the desktop app.

## Why `requirements.txt` alone is not enough

`requirements.txt` intentionally does **not** install `llama-cpp-python`.
The application needs a CUDA-enabled wheel matched to the Windows/Python/CUDA
combination, and the launcher installs that wheel separately. Installing only
`requirements.txt` therefore does not produce a runnable GPU application, and
installing a generic CPU build instead can silently lose GPU offload.

Manual installs are possible, but they must provide a compatible
`llama-cpp-python` build themselves and set up the speech environment from
`requirements-tts.txt` separately.

## Development checks

The unit tests cover storage, memory learning and sensitive-data rejection,
stream filtering, and the QLoRA dataset validator. They do not require the
GGUF model, a GPU, or the speech models:

```powershell
python -m compileall -q app.py desktop.py oblivion tools training tests
python -m unittest discover -s tests -v
```

See [docs/ROADMAP.md](docs/ROADMAP.md) for development status. Runtime claims
that still need verification on the target Windows/RTX machine are left
unchecked there.
