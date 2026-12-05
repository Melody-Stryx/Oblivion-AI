$ErrorActionPreference = 'Stop'

$repository = 'Melody-Stryx/Oblivion-AI'
$assetName = 'Oblivion-win-x64.zip'
$installDirectory = Join-Path $env:LOCALAPPDATA 'Programs\Oblivion'
$temporaryDirectory = Join-Path $env:TEMP ('Oblivion-' + [guid]::NewGuid().ToString('N'))

try {
    $running = Get-Process -Name 'Oblivion' -ErrorAction SilentlyContinue
    if ($running) {
        throw 'Close Oblivion before installing or updating it.'
    }

    Write-Host 'Finding the latest Oblivion build...'
    $release = Invoke-RestMethod -Uri "https://api.github.com/repos/$repository/releases/latest" -Headers @{ 'User-Agent' = 'Oblivion-Installer' }
    $asset = $release.assets | Where-Object { $_.name -eq $assetName } | Select-Object -First 1
    if (-not $asset) {
        throw 'No Windows build has been published yet. Check the repository Actions tab and try again after the build completes.'
    }

    New-Item -ItemType Directory -Path $temporaryDirectory -Force | Out-Null
    $archive = Join-Path $temporaryDirectory $assetName
    Write-Host 'Downloading Oblivion...'
    Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $archive
    Expand-Archive -Path $archive -DestinationPath $temporaryDirectory -Force

    if (-not (Test-Path (Join-Path $temporaryDirectory 'Oblivion.exe'))) {
        throw 'The downloaded package did not contain Oblivion.exe.'
    }

    New-Item -ItemType Directory -Path $installDirectory -Force | Out-Null
    Copy-Item -Path (Join-Path $temporaryDirectory 'Oblivion.exe') -Destination (Join-Path $installDirectory 'Oblivion.exe') -Force
    Write-Host 'Starting Oblivion...'
    Start-Process -FilePath (Join-Path $installDirectory 'Oblivion.exe')
}
finally {
    if (Test-Path $temporaryDirectory) {
        Remove-Item -Path $temporaryDirectory -Recurse -Force -ErrorAction SilentlyContinue
    }
}
