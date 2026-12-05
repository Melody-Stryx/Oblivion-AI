$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$ModelRoot = Join-Path $ProjectRoot "models"
$ModelDirectory = Join-Path $ModelRoot "Qwen3-14B"
$ModelName = "Qwen3-14B-Q4_K_M.gguf"
$ModelPath = Join-Path $ModelDirectory $ModelName
$ModelUrl = "https://huggingface.co/Qwen/Qwen3-14B-GGUF/resolve/main/$ModelName"
$MinimumBytes = 8GB

# Respect an existing model of any name. The application loads the largest
# main GGUF it finds and deliberately ignores mmproj projector files.
$ExistingModel = Get-ChildItem -LiteralPath $ModelRoot -Filter "*.gguf" -File -Recurse -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -notmatch "mmproj" -and $_.Length -gt 1GB } |
    Sort-Object Length -Descending |
    Select-Object -First 1

if (-not $ExistingModel) {
    $LegacyModelRoot = Join-Path $env:LOCALAPPDATA "Oblivion\models"
    if (Test-Path -LiteralPath $LegacyModelRoot) {
        $ExistingModel = Get-ChildItem -LiteralPath $LegacyModelRoot -Filter "*.gguf" -File -Recurse -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -notmatch "mmproj" -and $_.Length -gt 1GB } |
            Sort-Object Length -Descending |
            Select-Object -First 1
    }
}

if ($ExistingModel) {
    Write-Host "Found existing GGUF model: $($ExistingModel.FullName)"
    exit 0
}

New-Item -ItemType Directory -Path $ModelDirectory -Force | Out-Null

$DriveRoot = [IO.Path]::GetPathRoot($ModelDirectory)
$Drive = [IO.DriveInfo]::new($DriveRoot)
if ($Drive.AvailableFreeSpace -lt ($MinimumBytes + 1GB)) {
    throw "Not enough free space on $DriveRoot. At least 10 GB is required to download the 9 GB default model."
}

$PartialPath = "$ModelPath.part"
Write-Host ""
Write-Host "No GGUF model was found."
Write-Host "Downloading the default Qwen3-14B Q4_K_M model (approximately 9 GB)."
Write-Host "Destination: $ModelPath"
Write-Host "An interrupted download can be resumed by running launch.bat again."
Write-Host ""

$Curl = Get-Command "curl.exe" -ErrorAction SilentlyContinue
if (-not $Curl) {
    throw "curl.exe is required for resumable model downloads. Install or enable Windows curl, then run launch.bat again."
}

& $Curl.Source --fail --location --retry 5 --retry-delay 3 --retry-all-errors --continue-at - --output $PartialPath $ModelUrl
if ($LASTEXITCODE -ne 0) {
    throw "Model download failed (curl exit code $LASTEXITCODE). The partial file was kept so launch.bat can resume it."
}

$Downloaded = Get-Item -LiteralPath $PartialPath -ErrorAction Stop
if ($Downloaded.Length -lt $MinimumBytes) {
    throw "Downloaded model is unexpectedly small ($([math]::Round($Downloaded.Length / 1GB, 2)) GB). The partial file was kept; run launch.bat again to resume."
}

Move-Item -LiteralPath $PartialPath -Destination $ModelPath -Force
Write-Host "Model downloaded successfully: $ModelPath"
