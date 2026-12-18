@echo off
setlocal EnableExtensions
title Oblivion AI Launcher
cd /d "%~dp0"

set "REPOSITORY=Melody-Stryx/Oblivion-AI"
set "BRANCH=main"
set "TEMP_DIR=%TEMP%\OblivionBootstrap-%RANDOM%-%RANDOM%"
set "ARCHIVE=%TEMP_DIR%\repository.zip"
set "EXTRACT_DIR=%TEMP_DIR%\extracted"
set "ARCHIVE_URL=https://codeload.github.com/%REPOSITORY%/zip/refs/heads/%BRANCH%"
set "LOG_DIR=%LOCALAPPDATA%\Oblivion\logs"
if not exist "%LOG_DIR%" mkdir "%LOG_DIR%" 2>nul
set "LOG_FILE=%LOG_DIR%\launcher.log"
>"%LOG_FILE%" echo Oblivion launcher started %DATE% %TIME%

echo.
echo Updating Oblivion AI from GitHub...
mkdir "%EXTRACT_DIR%" 2>nul
if errorlevel 1 goto :failed

powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; Invoke-WebRequest -Uri '%ARCHIVE_URL%' -OutFile '%ARCHIVE%' -UseBasicParsing; Expand-Archive -LiteralPath '%ARCHIVE%' -DestinationPath '%EXTRACT_DIR%' -Force"
if errorlevel 1 goto :failed

set "REPO_ROOT="
for /d %%D in ("%EXTRACT_DIR%\*") do set "REPO_ROOT=%%~fD"
if not defined REPO_ROOT (
    echo ERROR: The downloaded repository archive is empty.
    goto :failed
)

rem Update this launcher itself before syncing the rest of the repository.
if not exist "%REPO_ROOT%\launch.bat" (
    echo ERROR: The downloaded repository does not contain launch.bat.
    goto :failed
)
copy /y "%REPO_ROOT%\launch.bat" "%TEMP_DIR%\launch.new.bat" >nul
if errorlevel 1 goto :failed
fc /b "%~f0" "%TEMP_DIR%\launch.new.bat" >nul
if errorlevel 1 (
    >"%TEMP_DIR%\apply-update.cmd" (
        echo @echo off
        echo timeout /t 2 /nobreak ^>nul
        echo copy /y "%TEMP_DIR%\launch.new.bat" "%~f0" ^>nul
        echo if errorlevel 1 goto update_failed
        echo start "" "%~f0"
        echo timeout /t 2 /nobreak ^>nul
        echo del "%TEMP_DIR%\launch.new.bat" ^>nul 2^>^&1
        echo del "%%~f0" ^>nul 2^>^&1
        echo rmdir /s /q "%TEMP_DIR%" ^>nul 2^>^&1
        echo exit /b
        echo :update_failed
        echo echo ERROR: Could not replace the launcher.
        echo pause
    )
    start "" /min cmd.exe /c ""%TEMP_DIR%\apply-update.cmd""
    echo Launcher update found. Restarting with the latest version...
    exit /b
)

set "OBLIVION_SOURCE=%REPO_ROOT%"
set "OBLIVION_TARGET=%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; Get-ChildItem -LiteralPath $env:OBLIVION_SOURCE -Force | Where-Object { $_.Name -ne 'launch.bat' } | ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination $env:OBLIVION_TARGET -Recurse -Force -ErrorAction Stop }"
if errorlevel 1 (
    echo ERROR: Could not update the local project files. See the PowerShell error above.
    goto :failed
)
echo Repository files are up to date.

rem Remove the retired benchmark runner from installations updated in place.
if exist "%~dp0benchmark_voice.bat" del /q "%~dp0benchmark_voice.bat"
if exist "%~dp0tools\benchmark_qwen_tts.py" del /q "%~dp0tools\benchmark_qwen_tts.py"
if exist "%LOCALAPPDATA%\Oblivion\venvs\qwen-tts" rmdir /s /q "%LOCALAPPDATA%\Oblivion\venvs\qwen-tts"

rem Ensure a usable main GGUF exists before starting the application.
echo Checking for the local language model...
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\ensure_model.ps1"
if errorlevel 1 goto :failed

rem Reuse the existing environment. Recreating it on every launch can fail
rem because Windows may lock the environment's python.exe.
if exist "%~dp0.venv\Scripts\python.exe" goto :venv_ready

where py >nul 2>nul
if not errorlevel 1 (
    py -3.11 -m venv "%~dp0.venv"
    if errorlevel 1 goto :failed
    goto :venv_ready
)
where python >nul 2>nul
if errorlevel 1 (
    echo ERROR: Python 3.11 is required. Install Python 3.11 and run launch.bat again.
    goto :failed
)
python -m venv "%~dp0.venv"
if errorlevel 1 goto :failed

:venv_ready
set "PYTHON=%~dp0.venv\Scripts\python.exe"
rem Keep the chat model's CUDA 12.6 runtime isolated from native speech CUDA 12.8.
"%PYTHON%" -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)" >nul 2>nul
if errorlevel 1 (
    echo Installing PyTorch with CUDA 12.6 support for the chat model...
    "%PYTHON%" -m pip install --no-warn-script-location torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
    if errorlevel 1 goto :failed
)

echo Installing chatbot dependencies into the project folder...
"%PYTHON%" -m pip install --no-warn-script-location -r "%~dp0requirements.txt"
if errorlevel 1 goto :failed

rem Native Qwen speech has its own environment and CUDA 12.8 runtime.
set "TTS_VENV=%LOCALAPPDATA%\Oblivion\venvs\qwen-stream"
set "TTS_PYTHON=%TTS_VENV%\Scripts\python.exe"
if exist "%TTS_PYTHON%" goto :tts_venv_ready
"%PYTHON%" -m venv "%TTS_VENV%"
if errorlevel 1 goto :tts_setup_warning

:tts_venv_ready
"%TTS_PYTHON%" -m pip install --no-warn-script-location --only-binary=realtimetts-qwen-native -r "%~dp0requirements-tts.txt"
if errorlevel 1 goto :tts_setup_warning
"%TTS_PYTHON%" -m qwentts_cpp doctor
if errorlevel 1 goto :tts_setup_warning
if exist "%LOCALAPPDATA%\Oblivion\voice-benchmark\qwen3_tts_sample.wav" goto :tts_setup_done
echo Generating Oblivion's voice reference with Qwen3 VoiceDesign...
set "HF_HOME=%LOCALAPPDATA%\Oblivion\qwen-native-cache"
"%TTS_PYTHON%" "%~dp0tools\create_voice_reference.py"
if errorlevel 1 goto :tts_setup_warning
goto :tts_setup_done

:tts_setup_warning
echo WARNING: Native streaming voice could not be installed. Chat will still start.
echo Speech setup log: %LOG_FILE%
echo Native speech can be repaired by running launch.bat again.

:tts_setup_done
"%PYTHON%" -c "import llama_cpp" >nul 2>nul
if not errorlevel 1 goto :engine_ready

echo Installing the prebuilt CUDA 12.6 engine for your RTX GPU...
set "WHEEL_DIR=%TEMP_DIR%\wheels"
mkdir "%TEMP_DIR%\wheels" 2>nul
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $h=@{'User-Agent'='Oblivion-AI'}; $r=Invoke-RestMethod -Headers $h -Uri 'https://api.github.com/repos/JamePeng/llama-cpp-python/releases?per_page=100'; $a=$r | Where-Object { -not $_.draft -and -not $_.prerelease } | ForEach-Object { $_.assets } | Where-Object { $_.name.Contains('+cu126-cp311-cp311-win_amd64.whl') } | Select-Object -First 1; if ($null -eq $a) { throw 'No Python 3.11 CUDA 12.6 wheel found.' }; Write-Host ('Downloading ' + $a.name); Invoke-WebRequest -Headers $h -Uri $a.browser_download_url -OutFile (Join-Path $env:WHEEL_DIR $a.name)"
if errorlevel 1 goto :failed
for %%W in ("%TEMP_DIR%\wheels\*.whl") do set "WHEEL_FILE=%%~fW"
if not defined WHEEL_FILE (
    echo ERROR: The CUDA wheel download produced no file.
    goto :failed
)
"%PYTHON%" -m pip install --no-deps "%WHEEL_FILE%"
if errorlevel 1 goto :failed

:engine_ready
"%PYTHON%" -c "import fastapi, uvicorn, llama_cpp, webview; print('Dependencies ready. llama-cpp-python', llama_cpp.__version__)"
if errorlevel 1 goto :failed
echo Starting Oblivion AI...
echo Starting desktop application %DATE% %TIME%>>"%LOG_FILE%"
"%PYTHON%" "%~dp0desktop.py" >>"%LOG_FILE%" 2>&1
if errorlevel 1 goto :runtime_failed

goto :cleanup

:runtime_failed
echo.
echo ERROR: Oblivion stopped during startup or while running.
echo Diagnostic output:
echo %LOG_FILE%
echo.
type "%LOG_FILE%"
echo.
pause
goto :cleanup

:failed
echo.
echo Oblivion AI could not be started. Review the error above.
echo Launcher log: %LOG_FILE%
pause

:cleanup
if exist "%TEMP_DIR%" rmdir /s /q "%TEMP_DIR%" >nul 2>nul
endlocal
