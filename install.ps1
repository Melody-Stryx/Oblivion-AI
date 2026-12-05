$ErrorActionPreference = 'Stop'

$applicationDirectory = Join-Path $env:LOCALAPPDATA 'Programs\Oblivion'
$applicationFile = Join-Path $applicationDirectory 'Oblivion.html'
$downloadUrl = 'https://raw.githubusercontent.com/Melody-Stryx/Oblivion-AI/main/index.html'

New-Item -ItemType Directory -Path $applicationDirectory -Force | Out-Null
Write-Host 'Downloading Oblivion...'
Invoke-WebRequest -UseBasicParsing -Uri $downloadUrl -OutFile $applicationFile -Headers @{ 'User-Agent' = 'Oblivion-Installer' }

if (-not (Test-Path $applicationFile) -or (Get-Item $applicationFile).Length -lt 5000) {
    throw 'The Oblivion download is incomplete. Please try again.'
}

Write-Host 'Opening Oblivion in your default browser...'
Start-Process -FilePath $applicationFile
