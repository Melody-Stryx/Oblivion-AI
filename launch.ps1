$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

function Stop-WithMessage([string]$Message) {
    Write-Host ""
    Write-Host $Message -ForegroundColor Red
    Write-Host ""
    Read-Host "Press Enter to close"
    exit 1
}

# The pinned CUDA wheel is built for CPython 3.11 on Windows x64.
$PythonCommand = $null
$PythonArgs = @()

if (Get-Command py -ErrorAction SilentlyContinue) {
    $Probe = (& cmd.exe /d /c "py -3.11 --version 2>&1" | Out-String).Trim()
    if ($Probe -match "Python 3\.11") {
        $PythonCommand = "py"
        $PythonArgs = @("-3.11")
    }
}

if (-not $PythonCommand) {
    $Python311 = Join-Path $env:LOCALAPPDATA "Programs\Python\Python311\python.exe"
    if (Test-Path -LiteralPath $Python311) {
        $PythonCommand = $Python311
    }
}

if (-not $PythonCommand) {
    # Prefer Windows Package Manager when available, but do not require it.
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        Write-Host "Installing Python 3.11 through Windows Package Manager..."
        & winget install --id Python.Python.3.11 --exact --silent --accept-package-agreements --accept-source-agreements
    }

    # Python 3.11.9 is the final 3.11 release with an official Windows installer.
    # Later 3.11 security releases are source-only.
    $Python311 = Join-Path $env:LOCALAPPDATA "Programs\Python\Python311\python.exe"
    if (-not (Test-Path -LiteralPath $Python311)) {
        Write-Host "Installing Python 3.11 from python.org..."
        $InstallerPath = Join-Path $env:TEMP "oblivion-python-3.11.9-amd64.exe"
        try {
            Invoke-WebRequest -Uri "https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe" -OutFile $InstallerPath
            $Install = Start-Process -FilePath $InstallerPath -ArgumentList @("/quiet", "InstallAllUsers=0", "PrependPath=0", "Include_launcher=1", "Include_test=0") -Wait -PassThru
            if ($Install.ExitCode -ne 0) {
                throw "Python installer exited with code $($Install.ExitCode)."
            }
        }
        catch {
            Stop-WithMessage ("Could not install Python 3.11 automatically: " + $_.Exception.Message + ". Install Python 3.11.9 from https://www.python.org/downloads/release/python-3119/ and retry.")
        }
        finally {
            Remove-Item -LiteralPath $InstallerPath -Force -ErrorAction SilentlyContinue
        }
    }

    if (Test-Path -LiteralPath $Python311) {
        $PythonCommand = $Python311
    }
    if (-not $PythonCommand -and (Get-Command py -ErrorAction SilentlyContinue)) {
        $Probe = (& cmd.exe /d /c "py -3.11 --version 2>&1" | Out-String).Trim()
        if ($Probe -match "Python 3\.11") {
            $PythonCommand = "py"
            $PythonArgs = @("-3.11")
        }
    }
    if (-not $PythonCommand) {
        Stop-WithMessage "Python 3.11 installation completed, but Python could not be located. Install Python 3.11.9 from https://www.python.org/downloads/release/python-3119/ and retry."
    }
}

$VenvPath = Join-Path $PSScriptRoot ".venv"
$VenvPython = Join-Path $VenvPath "Scripts\python.exe"

# Recreate a virtual environment made with the wrong Python version (e.g. 3.14).
if (Test-Path -LiteralPath $VenvPython) {
    $VenvVersion = (& $VenvPython -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null | Out-String).Trim()
    if ($VenvVersion -ne "3.11") {
        Write-Host "Replacing the existing Python $VenvVersion environment with Python 3.11..."
        Remove-Item -LiteralPath $VenvPath -Recurse -Force
    }
}

if (-not (Test-Path -LiteralPath $VenvPython)) {
    Write-Host "Creating Oblivion's Python 3.11 environment..."
    & $PythonCommand @PythonArgs -m venv $VenvPath
    if ($LASTEXITCODE -ne 0) { Stop-WithMessage "Could not create the virtual environment." }
}

$DependencyStamp = Join-Path $VenvPath "oblivion-dependencies.sha256"
$ProjectFile = Join-Path $PSScriptRoot "pyproject.toml"
$CurrentHash = (Get-FileHash -LiteralPath $ProjectFile -Algorithm SHA256).Hash
$NeedsInstall = -not (Test-Path -LiteralPath $DependencyStamp)

if (-not $NeedsInstall) {
    $SavedHash = (Get-Content -LiteralPath $DependencyStamp -Raw).Trim()
    if ($SavedHash -ne $CurrentHash) { $NeedsInstall = $true }
}
if (-not $NeedsInstall) {
    & $VenvPython -c "import PySide6, llama_cpp" *> $null
    if ($LASTEXITCODE -ne 0) { $NeedsInstall = $true }
}

if ($NeedsInstall) {
    Write-Host "Installing Oblivion's application dependencies..."
    & $VenvPython -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { Stop-WithMessage "Could not upgrade pip." }

    & $VenvPython -m pip install -e ".[dev]"
    if ($LASTEXITCODE -ne 0) { Stop-WithMessage "Oblivion application dependency installation failed." }

    Write-Host "Finding the prebuilt CUDA 12.6 wheel for llama.cpp..."
    try {
        $Headers = @{ "User-Agent" = "Oblivion-AI-Installer" }
        $Release = Invoke-RestMethod -Uri "https://api.github.com/repos/JamePeng/llama-cpp-python/releases/tags/v0.4.9-cu126-win-20261201" -Headers $Headers
        $Wheel = $Release.assets | Where-Object {
            $_.name -match "0\.4\.9.*cu126" -and
            $_.name -match "cp311-cp311-win_amd64\.whl$"
        } | Select-Object -First 1

        if (-not $Wheel) {
            throw "The v0.4.9 CUDA 12.6 CPython 3.11 Windows wheel was not found in the release."
        }

        $WheelPath = Join-Path $VenvPath $Wheel.name
        if (-not (Test-Path -LiteralPath $WheelPath)) {
            Write-Host "Downloading $($Wheel.name)..."
            Invoke-WebRequest -Uri $Wheel.browser_download_url -OutFile $WheelPath
        }
        Write-Host "Installing the prebuilt CUDA inference engine..."
        & $VenvPython -m pip install --force-reinstall $WheelPath
        if ($LASTEXITCODE -ne 0) { throw "The CUDA inference wheel could not be installed." }

        & $VenvPython -c "from llama_cpp import Llama; print('llama.cpp CUDA package loaded')" 
        if ($LASTEXITCODE -ne 0) { throw "llama.cpp could not load. Check CUDA runtime dependencies." }
        Remove-Item -LiteralPath $WheelPath -Force -ErrorAction SilentlyContinue

        Set-Content -LiteralPath $DependencyStamp -Value $CurrentHash -NoNewline
    }
    catch {
        Stop-WithMessage ("Inference engine installation failed: " + $_.Exception.Message)
    }
}

# Keep model weights in the repository's root-level models directory (never in Git).
$ModelsPath = Join-Path $PSScriptRoot "models"
New-Item -ItemType Directory -Force -Path $ModelsPath | Out-Null
$ExistingModels = @(Get-ChildItem -LiteralPath $ModelsPath -Filter "*.gguf" -File -ErrorAction SilentlyContinue)

if ($ExistingModels.Count -eq 0) {
    Write-Host ""
    Write-Host "No GGUF model was found in .\models."
    Write-Host "Recommended for an RTX 4090: Qwen3 14B Q4_K_M (approximately 9 GB)."
    $Choice = Read-Host "Download the recommended model now? [Y]es / [S]kip (default: Y)"
    if ([string]::IsNullOrWhiteSpace($Choice) -or $Choice -match "^(y|yes)$") {
        $ModelName = "Qwen3-14B-Q4_K_M.gguf"
        $ModelPath = Join-Path $ModelsPath $ModelName
        $PartialPath = "$ModelPath.partial"
        $ModelUrl = "https://huggingface.co/Qwen/Qwen3-14B-GGUF/resolve/main/Qwen3-14B-Q4_K_M.gguf"
        $ExpectedHash = "500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0"

        try {
            Write-Host "Downloading Qwen3 14B. This is approximately 9 GB and may take a while..."
            Invoke-WebRequest -Uri $ModelUrl -OutFile $PartialPath
            $ActualHash = (Get-FileHash -LiteralPath $PartialPath -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($ActualHash -ne $ExpectedHash) {
                throw "Model checksum mismatch. The incomplete or altered download will not be used."
            }
            Move-Item -LiteralPath $PartialPath -Destination $ModelPath -Force
            $ExistingModels = @((Get-Item -LiteralPath $ModelPath))
            Write-Host "Model download and SHA256 verification completed." -ForegroundColor Green
        }
        catch {
            Remove-Item -LiteralPath $PartialPath -Force -ErrorAction SilentlyContinue
            Stop-WithMessage ("Model download failed: " + $_.Exception.Message)
        }
    }
}

if ($ExistingModels.Count -eq 1) {
    $SelectedModel = $ExistingModels[0].FullName
    & $VenvPython -c "import json,pathlib,sys; p=pathlib.Path(sys.argv[1]); p.parent.mkdir(parents=True,exist_ok=True); d=json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}; d['model_path']=sys.argv[2]; t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(d,indent=2),encoding='utf-8'); t.replace(p)" (Join-Path $env:LOCALAPPDATA "Oblivion\settings.json") $SelectedModel
    if ($LASTEXITCODE -ne 0) { Stop-WithMessage "Could not save the selected model path." }
    Write-Host "Selected model: $SelectedModel"
}
elseif ($ExistingModels.Count -gt 1) {
    Write-Host "Multiple GGUF files found in .\models. Select the model in Oblivion Settings."
}

Write-Host "Starting Oblivion..."
& $VenvPython -m oblivion
$AppExitCode = $LASTEXITCODE
if ($AppExitCode -ne 0) {
    Write-Host ""
    Write-Host "Oblivion closed with exit code $AppExitCode." -ForegroundColor Yellow
    Read-Host "Press Enter to close"
}
exit $AppExitCode
