[CmdletBinding()]
param(
    [string]$Repository = "Melody-Stryx/Oblivion-AI",
    [string]$Branch = "main",
    [string]$Destination = $PSScriptRoot
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Copy-RepositoryContent {
    param(
        [Parameter(Mandatory = $true)][string]$Source,
        [Parameter(Mandatory = $true)][string]$Target,
        [switch]$Root
    )

    if (-not (Test-Path -LiteralPath $Target)) {
        New-Item -ItemType Directory -Path $Target -Force | Out-Null
    }

    Get-ChildItem -LiteralPath $Source -Force | ForEach-Object {
        # Keep the bootstrapper running from its original location.
        if (-not ($Root -and -not $_.PSIsContainer -and $_.Name -in @("launch.ps1"))) {
            $targetPath = Join-Path $Target $_.Name

            if ($_.PSIsContainer) {
                Copy-RepositoryContent -Source $_.FullName -Target $targetPath
            }
            else {
                Copy-Item -LiteralPath $_.FullName -Destination $targetPath -Force
            }
        }
    }
}

$tempDirectory = Join-Path ([System.IO.Path]::GetTempPath()) ("OblivionBootstrap-" + [guid]::NewGuid().ToString("N"))
$archivePath = Join-Path $tempDirectory "repository.zip"
$failed = $false

try {
    if ([string]::IsNullOrWhiteSpace($Destination)) {
        throw "Destination could not be determined. Run launch.ps1 from its containing folder or provide -Destination."
    }

    $Destination = [System.IO.Path]::GetFullPath($Destination)
    New-Item -ItemType Directory -Path $Destination -Force | Out-Null
    New-Item -ItemType Directory -Path $tempDirectory -Force | Out-Null

    $archiveUrl = "https://codeload.github.com/$Repository/zip/refs/heads/$Branch"
    Write-Host "Fetching $Repository ($Branch)..." -ForegroundColor Cyan

    Invoke-WebRequest -Uri $archiveUrl -OutFile $archivePath -UseBasicParsing

    $extractDirectory = Join-Path $tempDirectory "extracted"
    Expand-Archive -LiteralPath $archivePath -DestinationPath $extractDirectory -Force

    $repositoryRoot = Get-ChildItem -LiteralPath $extractDirectory -Directory | Select-Object -First 1
    if ($null -eq $repositoryRoot) {
        throw "The downloaded repository archive did not contain a root directory."
    }

    Copy-RepositoryContent -Source $repositoryRoot.FullName -Target $Destination -Root

    Write-Host "Repository files are up to date." -ForegroundColor Green

    $pythonCommand = Get-Command py -ErrorAction SilentlyContinue
    if ($pythonCommand) {
        $pythonArgs = @("-3.11")
        & py -3.11 -c "import fastapi, uvicorn, llama_cpp" 2>$null
        if ($LASTEXITCODE -ne 0) {
            Write-Host "Installing chatbot dependencies..."
            & py -3.11 -m pip install -r (Join-Path $Destination "requirements.txt")
            if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }
        }
        $pythonExecutable = "py"
        $pythonArgs = @("-3.11", "-m", "uvicorn", "app:app", "--app-dir", $Destination, "--host", "127.0.0.1", "--port", "8000")
    }
    else {
        $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
        if (-not $pythonCommand) { throw "Python 3.11 is required. Install Python 3.11 and run launch.ps1 again." }
        & python -c "import fastapi, uvicorn, llama_cpp" 2>$null
        if ($LASTEXITCODE -ne 0) {
            Write-Host "Installing chatbot dependencies..."
            & python -m pip install -r (Join-Path $Destination "requirements.txt")
            if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }
        }
        $pythonExecutable = "python"
        $pythonArgs = @("-m", "uvicorn", "app:app", "--app-dir", $Destination, "--host", "127.0.0.1", "--port", "8000")
    }

    Write-Host "Starting local chatbot at http://127.0.0.1:8000" -ForegroundColor Cyan
    Start-Process "http://127.0.0.1:8000"
    & $pythonExecutable @pythonArgs
}
catch {
    Write-Host ("ERROR: " + $_.Exception.Message) -ForegroundColor Red
    $failed = $true
}
finally {
    if (Test-Path -LiteralPath $tempDirectory) {
        Remove-Item -LiteralPath $tempDirectory -Recurse -Force -ErrorAction SilentlyContinue
    }
}

Read-Host "Press Enter to close" | Out-Null
if ($failed) { Write-Host "Launcher stopped because of an error." -ForegroundColor Red }