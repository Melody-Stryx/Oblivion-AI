$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$ModelRoot = Join-Path $ProjectRoot "models"
$ModelDirectory = Join-Path $ModelRoot "Qwen3-14B"
$ModelName = "Qwen3-14B-Q4_K_M.gguf"
$ModelPath = Join-Path $ModelDirectory $ModelName
$ModelUrl = "https://huggingface.co/Qwen/Qwen3-14B-GGUF/resolve/main/$ModelName"
$MinimumBytes = 8GB

# This installation specifically requires Qwen3-14B. Other GGUF models must
# not silently satisfy the check, because they may be incompatible or unwanted.
$ExistingModel = Get-ChildItem -LiteralPath $ModelRoot -Filter $ModelName -File -Recurse -ErrorAction SilentlyContinue |
    Where-Object { $_.Length -ge $MinimumBytes } |
    Select-Object -First 1

if (-not $ExistingModel) {
    $LegacyModelRoot = Join-Path $env:LOCALAPPDATA "Oblivion\models"
    if (Test-Path -LiteralPath $LegacyModelRoot) {
        $ExistingModel = Get-ChildItem -LiteralPath $LegacyModelRoot -Filter $ModelName -File -Recurse -ErrorAction SilentlyContinue |
            Where-Object { $_.Length -ge $MinimumBytes } |
            Select-Object -First 1
    }
}

if ($ExistingModel) {
    if ($ExistingModel.FullName -ne $ModelPath) {
        New-Item -ItemType Directory -Path $ModelDirectory -Force | Out-Null
        Copy-Item -LiteralPath $ExistingModel.FullName -Destination $ModelPath -Force
        Write-Host "Copied existing Qwen3-14B model to: $ModelPath"
    }
    else {
        Write-Host "Qwen3-14B model is already installed: $ModelPath"
    }
    exit 0
}

New-Item -ItemType Directory -Path $ModelDirectory -Force | Out-Null

$DriveRoot = [IO.Path]::GetPathRoot($ModelDirectory)
$Drive = [IO.DriveInfo]::new($DriveRoot)
if ($Drive.AvailableFreeSpace -lt ($MinimumBytes + 1GB)) {
    throw "Not enough free space on $DriveRoot. At least 9 GB is required to download Qwen3-14B."
}

$PartialPath = "$ModelPath.part"
Write-Host ""
Write-Host "Qwen3-14B Q4_K_M was not found."
Write-Host "Downloading the required Qwen3-14B model (approximately 9 GB)."
Write-Host "Destination: $ModelPath"
Write-Host "An interrupted download can be resumed by running launch.bat again."
Write-Host ""

$Curl = Get-Command "curl.exe" -ErrorAction SilentlyContinue
if (-not $Curl) {
    throw "curl.exe is required for resumable model downloads. Install or enable Windows curl, then run launch.bat again."
}

& $Curl.Source --fail --location --retry 5 --retry-delay 3 --retry-all-errors --continue-at - --output $PartialPath $ModelUrl
if ($LASTEXITCODE -ne 0) {
    throw "Qwen3-14B download failed (curl exit code $LASTEXITCODE). The partial file was kept so launch.bat can resume it."
}

$Downloaded = Get-Item -LiteralPath $PartialPath -ErrorAction Stop
if ($Downloaded.Length -lt $MinimumBytes) {
    throw "Downloaded Qwen3 model is unexpectedly small ($([math]::Round($Downloaded.Length / 1GB, 2)) GB). The partial file was kept; run launch.bat again to resume."
}

Move-Item -LiteralPath $PartialPath -Destination $ModelPath -Force
Write-Host "Qwen3-14B downloaded successfully: $ModelPath"
