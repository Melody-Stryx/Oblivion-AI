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
        if (-not ($Root -and -not $_.PSIsContainer -and $_.Name -ieq "Launcher.ps1")) {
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

try {
    if ([string]::IsNullOrWhiteSpace($Destination)) {
        throw "Destination could not be determined. Run Launcher.ps1 from its containing folder or provide -Destination."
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
    Write-Host "Location: $Destination"
}
catch {
    Write-Error ("Repository download failed: " + $_.Exception.Message)
    exit 1
}
finally {
    if (Test-Path -LiteralPath $tempDirectory) {
        Remove-Item -LiteralPath $tempDirectory -Recurse -Force -ErrorAction SilentlyContinue
    }
}