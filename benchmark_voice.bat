@echo off
setlocal EnableExtensions
title Oblivion Voice Benchmark
cd /d "%~dp0"

set "DATA_ROOT=%LOCALAPPDATA%\Oblivion"
set "VENV_DIR=%DATA_ROOT%\venvs\qwen-tts"
set "PYTHON=%VENV_DIR%\Scripts\python.exe"
set "HF_HOME=%DATA_ROOT%\huggingface"

if not exist "%~dp0.venv\Scripts\python.exe" (
    echo ERROR: Oblivion's Python environment was not found.
    echo Run launch.bat first, then run this benchmark again.
    pause
    exit /b 1
)

if not exist "%PYTHON%" (
    echo Creating an isolated Qwen TTS environment...
    if not exist "%DATA_ROOT%\venvs" mkdir "%DATA_ROOT%\venvs"
    "%~dp0.venv\Scripts\python.exe" -m venv "%VENV_DIR%"
    if errorlevel 1 goto :failed

    echo Installing CUDA-enabled PyTorch for the benchmark...
    "%PYTHON%" -m pip install --no-warn-script-location torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu126
    if errorlevel 1 goto :failed

    echo Installing Qwen3-TTS in its own environment...
    "%PYTHON%" -m pip install --no-warn-script-location qwen-tts==0.1.1
    if errorlevel 1 goto :failed
)

"%PYTHON%" -c "import torch, qwen_tts; print('Qwen TTS environment ready. CUDA:', torch.cuda.is_available())"
if errorlevel 1 goto :failed

echo.
echo Keep Oblivion running with its chat model loaded, but leave the chat idle.
echo The benchmark will download the Qwen 1.7B model on first use.
echo This does not replace or alter the active Kokoro voice.
echo.
"%PYTHON%" "%~dp0tools\benchmark_qwen_tts.py"
if errorlevel 1 goto :failed
echo.
echo Benchmark complete.
echo Results and WAV files: %DATA_ROOT%\voice-benchmark
pause
exit /b 0

:failed
echo.
echo Voice benchmark could not complete. The active Oblivion voice is unchanged.
pause
exit /b 1
