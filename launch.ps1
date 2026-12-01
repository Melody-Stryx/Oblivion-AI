$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

function Stop-WithMessage([string]$Message) {
    Write-Host ""
    Write-Host $Message -ForegroundColor Red
    Write-Host ""
    Read-Host "Press Enter to close"
    exit 1
}

# Use the Python launcher when available, but don't assume Python 3.11 is installed.
# Run version probes through cmd.exe so a missing runtime's stderr cannot abort this script.
$PythonCommand = $null
$PythonArgs = @()
$VersionText = ""

if (Get-Command py -ErrorAction SilentlyContinue) {
    $VersionText = (& cmd.exe /d /c "py -3 --version 2>&1" | Out-String).Trim()
    if ($VersionText -match "Python 3\.(\d+)") {
        $MinorVersion = [int]$Matches[1]
        if ($MinorVersion -ge 11) {
            $PythonCommand = "py"
            $PythonArgs = @("-3")
        }
    }
}

if (-not $PythonCommand -and (Get-Command python -ErrorAction SilentlyContinue)) {
    $VersionText = (& cmd.exe /d /c "python --version 2>&1" | Out-String).Trim()
    if ($VersionText -match "Python 3\.(\d+)") {
        $MinorVersion = [int]$Matches[1]
        if ($MinorVersion -ge 11) {
            $PythonCommand = "python"
            $PythonArgs = @()
        }
    }
}

if (-not $PythonCommand) {
    Stop-WithMessage "Python 3.11 or newer was not found. Install it from https://www.python.org/downloads/ and try again."
}

$VenvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $VenvPython)) {
    Write-Host "Creating Oblivion's virtual environment..."
    & $PythonCommand @PythonArgs -m venv (Join-Path $PSScriptRoot ".venv")
    if ($LASTEXITCODE -ne 0) {
        Stop-WithMessage "Could not create the virtual environment."
    }
}

# Reinstall only when the dependency definition changes or the environment is incomplete.
$DependencyStamp = Join-Path $PSScriptRoot ".venv\oblivion-dependencies.sha256"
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
    Write-Host "Installing Oblivion and its dependencies. This may take a few minutes..."
    & $VenvPython -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) {
        Stop-WithMessage "Could not upgrade pip. Check your internet connection and try again."
    }

    & $VenvPython -m pip install -e ".[dev]"
    if ($LASTEXITCODE -ne 0) {
        Stop-WithMessage "Dependency installation failed. The error above should identify the failing package."
    }

    Set-Content -LiteralPath $DependencyStamp -Value $CurrentHash -NoNewline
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
