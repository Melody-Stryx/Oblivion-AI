$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

# Resolve the real per-user Local AppData path, create logging before any
# updater or Python work, and fall back to TEMP if the profile path is unavailable.
$LocalAppDataPath = [Environment]::GetFolderPath("LocalApplicationData")
if ([string]::IsNullOrWhiteSpace($LocalAppDataPath)) {
    $LocalAppDataPath = $env:LOCALAPPDATA
}
if ([string]::IsNullOrWhiteSpace($LocalAppDataPath)) {
    $LocalAppDataPath = $env:TEMP
}
$LauncherLogDirectory = Join-Path $LocalAppDataPath "Oblivion\logs"
$LauncherLogPath = Join-Path $LauncherLogDirectory "launcher.log"
try {
    New-Item -ItemType Directory -Force -Path $LauncherLogDirectory -ErrorAction Stop | Out-Null
}
catch {
    $LauncherLogDirectory = Join-Path $env:TEMP "Oblivion\logs"
    $LauncherLogPath = Join-Path $LauncherLogDirectory "launcher.log"
    New-Item -ItemType Directory -Force -Path $LauncherLogDirectory -ErrorAction Stop | Out-Null
}
Write-Host ("Oblivion launcher log: " + $LauncherLogPath) -ForegroundColor Cyan
try {
    Start-Transcript -LiteralPath $LauncherLogPath -Append -ErrorAction Stop | Out-Null
}
catch {
    # Transcript can fail if another launcher already owns it. Keep a direct
    # log file available and continue startup rather than silently losing logs.
    Add-Content -LiteralPath $LauncherLogPath -Value ("[{0}] Transcript unavailable: {1}" -f (Get-Date -Format o), $_.Exception.Message)
}

trap {
    Write-Host ""
    Write-Host ("LAUNCHER ERROR: " + $_.Exception.Message) -ForegroundColor Red
    Write-Host ("Diagnostic log: " + $LauncherLogPath) -ForegroundColor Yellow
    try { Stop-Transcript | Out-Null } catch {}
    Read-Host "Press Enter to close"
    exit 1
}

function Stop-WithMessage([string]$Message) {
    Write-Host ""
    Write-Host $Message -ForegroundColor Red
    Write-Host ""
    Read-Host "Press Enter to close"
    exit 1
}

function Update-Oblivion {
    $Repository = "Melody-Stryx/Oblivion-AI"
    $VersionFile = Join-Path $PSScriptRoot ".oblivion-version"
    $OverrideRoot = Join-Path $PSScriptRoot ".oblivion-local-overrides"
    $TempRoot = Join-Path $env:TEMP ("oblivion-update-" + [guid]::NewGuid().ToString("N"))
    $Headers = @{ "User-Agent" = "Oblivion-AI-Updater"; "Accept" = "application/vnd.github+json" }

    try {
        Write-Host "Checking GitHub for Oblivion updates..."
        $Release = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repository/commits/main" -Headers $Headers
        $LatestCommit = [string]$Release.sha
        if ($LatestCommit -notmatch "^[0-9a-f]{40}$") {
            throw "GitHub returned an invalid commit identifier."
        }

        $InstalledCommit = ""
        if (Test-Path -LiteralPath $VersionFile) {
            $InstalledCommit = (Get-Content -LiteralPath $VersionFile -Raw).Trim()
        }

        if ($InstalledCommit -eq $LatestCommit) {
            Write-Host "Oblivion is up to date."
            return
        }

        Write-Host "Updating Oblivion to $($LatestCommit.Substring(0, 7))..."
        New-Item -ItemType Directory -Force -Path $TempRoot | Out-Null
        $ArchivePath = Join-Path $TempRoot "source.zip"
        $ExtractPath = Join-Path $TempRoot "source"
        Invoke-WebRequest -Uri "https://codeload.github.com/$Repository/zip/$LatestCommit" -OutFile $ArchivePath
        Expand-Archive -LiteralPath $ArchivePath -DestinationPath $ExtractPath -Force

        $SourceRoot = Get-ChildItem -LiteralPath $ExtractPath -Directory | Select-Object -First 1
        if (-not $SourceRoot -or -not (Test-Path -LiteralPath (Join-Path $SourceRoot.FullName "pyproject.toml"))) {
            throw "The downloaded update did not contain a valid Oblivion source tree."
        }

        # Download the previous version as a baseline so local edits can be
        # distinguished from ordinary upstream changes.
        $PreviousRoot = $null
        if ($InstalledCommit -match "^[0-9a-f]{40}$") {
            try {
                $PreviousArchive = Join-Path $TempRoot "previous.zip"
                $PreviousExtract = Join-Path $TempRoot "previous"
                Invoke-WebRequest -Uri "https://codeload.github.com/$Repository/zip/$InstalledCommit" -OutFile $PreviousArchive
                Expand-Archive -LiteralPath $PreviousArchive -DestinationPath $PreviousExtract -Force
                $PreviousRoot = Get-ChildItem -LiteralPath $PreviousExtract -Directory | Select-Object -First 1
            }
            catch {
                throw "Could not retrieve the installed version baseline. No source files were changed, to protect local modifications. $($_.Exception.Message)"
            }
        }

        $ExcludedDirectories = @(".git", ".venv", "venv", "models", "mods", "__pycache__", ".pytest_cache", "build", "dist", ".oblivion-local-overrides")
        $PreservedCount = 0
        foreach ($File in Get-ChildItem -LiteralPath $SourceRoot.FullName -File -Recurse -Force) {
            $RelativePath = $File.FullName.Substring($SourceRoot.FullName.Length).TrimStart([char[]]"\/")
            $Segments = $RelativePath -split "[\\/]"
            if ($Segments | Where-Object { $ExcludedDirectories -contains $_ }) { continue }
            if ($File.Name -eq ".oblivion-version" -or $File.Name -eq ".env" -or
                $File.Name -like "*.sqlite3" -or $File.Name -like "*.db") {
                continue
            }

            $DestinationPath = Join-Path $PSScriptRoot $RelativePath
            $OverridePath = Join-Path $OverrideRoot $RelativePath
            $DestinationDirectory = Split-Path -Parent $DestinationPath
            New-Item -ItemType Directory -Force -Path $DestinationDirectory | Out-Null

            $PreserveLocal = $false
            if ($RelativePath -in @("README.md", "launch.ps1", "Launch Oblivion.bat", "pyproject.toml")) {
                # These files control installation itself. Always restore the
                # trusted upstream copy, even if an older launcher protected
                # a malformed local copy before first-install detection existed.
                if (Test-Path -LiteralPath $OverridePath) {
                    Remove-Item -LiteralPath $OverridePath -Force
                }
            }
            elseif (Test-Path -LiteralPath $OverridePath) {
                if ((Get-FileHash -LiteralPath $OverridePath -Algorithm SHA256).Hash -eq
                    (Get-FileHash -LiteralPath $File.FullName -Algorithm SHA256).Hash) {
                    Remove-Item -LiteralPath $OverridePath -Force
                }
                else {
                    $PreserveLocal = $true
                }
            }
            elseif ((Test-Path -LiteralPath $DestinationPath) -and
                $InstalledCommit -match "^[0-9a-f]{40}$") {
                # Only installations with a recorded prior version have a
                # trustworthy baseline for detecting user edits. On a first
                # install (including a folder containing only launch.ps1),
                # repository files are always replaced by the clean download.
                $BaselinePath = $null
                if ($PreviousRoot) {
                    $BaselinePath = Join-Path $PreviousRoot.FullName $RelativePath
                }

                $HasLocalChanges = $false
                if ($BaselinePath -and (Test-Path -LiteralPath $BaselinePath)) {
                    $HasLocalChanges = (Get-FileHash -LiteralPath $DestinationPath -Algorithm SHA256).Hash -ne
                        (Get-FileHash -LiteralPath $BaselinePath -Algorithm SHA256).Hash
                }
                else {
                    # A missing baseline file is not evidence of a local edit.
                    $HasLocalChanges = (Get-FileHash -LiteralPath $DestinationPath -Algorithm SHA256).Hash -ne
                        (Get-FileHash -LiteralPath $File.FullName -Algorithm SHA256).Hash
                }

                if ($HasLocalChanges) {
                    $OverrideDirectory = Split-Path -Parent $OverridePath
                    New-Item -ItemType Directory -Force -Path $OverrideDirectory | Out-Null
                    Copy-Item -LiteralPath $DestinationPath -Destination $OverridePath -Force
                    $PreserveLocal = $true
                }
            }

            if ($PreserveLocal) {
                $PreservedCount++
                continue
            }
            Copy-Item -LiteralPath $File.FullName -Destination $DestinationPath -Force
        }

        # Reapply protected local files after upstream files have been updated.
        if (Test-Path -LiteralPath $OverrideRoot) {
            foreach ($Override in Get-ChildItem -LiteralPath $OverrideRoot -File -Recurse -Force) {
                $RelativePath = $Override.FullName.Substring($OverrideRoot.Length).TrimStart([char[]]"\/")
                $DestinationPath = Join-Path $PSScriptRoot $RelativePath
                $DestinationDirectory = Split-Path -Parent $DestinationPath
                New-Item -ItemType Directory -Force -Path $DestinationDirectory | Out-Null
                Copy-Item -LiteralPath $Override.FullName -Destination $DestinationPath -Force
            }
        }

        Set-Content -LiteralPath $VersionFile -Value $LatestCommit -NoNewline
        Write-Host "Oblivion updated successfully."
        if ($PreservedCount -gt 0) {
            Write-Host "$PreservedCount locally modified source file(s) were protected in .oblivion-local-overrides." -ForegroundColor Yellow
        }
    }
    catch {
        Write-Host ("Update check failed: " + $_.Exception.Message) -ForegroundColor Yellow
        Write-Host "Continuing with the currently installed version." -ForegroundColor Yellow
    }
    finally {
        Remove-Item -LiteralPath $TempRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}
function Restore-OblivionModBases {
    $BaseRoot = Join-Path $PSScriptRoot ".oblivion-mod-bases"
    if (-not (Test-Path -LiteralPath $BaseRoot)) { return }

    # A marker records that a mod introduced a file which did not exist upstream.
    # Remove that generated file before the updater runs. If upstream later adds
    # the same path, Apply-OblivionMods will detect it and replace the marker with
    # a normal clean-source snapshot.
    $NewFilesRoot = Join-Path $BaseRoot ".new-files"
    if (Test-Path -LiteralPath $NewFilesRoot) {
        foreach ($Marker in Get-ChildItem -LiteralPath $NewFilesRoot -File -Recurse -Force) {
            $RelativePath = $Marker.FullName.Substring($NewFilesRoot.Length).TrimStart([char[]]"\\/")
            if ($RelativePath.EndsWith(".new", [System.StringComparison]::OrdinalIgnoreCase)) {
                $RelativePath = $RelativePath.Substring(0, $RelativePath.Length - 4)
                $DestinationPath = Join-Path $PSScriptRoot $RelativePath
                if (Test-Path -LiteralPath $DestinationPath -PathType Leaf) {
                    Remove-Item -LiteralPath $DestinationPath -Force
                }
            }
        }
    }

    foreach ($BaseFile in Get-ChildItem -LiteralPath $BaseRoot -File -Recurse -Force) {
        if ($BaseFile.FullName.StartsWith($NewFilesRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
            continue
        }
        $RelativePath = $BaseFile.FullName.Substring($BaseRoot.Length).TrimStart([char[]]"\\/")
        $DestinationPath = Join-Path $PSScriptRoot $RelativePath
        $DestinationDirectory = Split-Path -Parent $DestinationPath
        New-Item -ItemType Directory -Force -Path $DestinationDirectory | Out-Null
        Copy-Item -LiteralPath $BaseFile.FullName -Destination $DestinationPath -Force
    }
}

function Apply-OblivionMods {
    $ModRoot = Join-Path $PSScriptRoot "mods"
    $BaseRoot = Join-Path $PSScriptRoot ".oblivion-mod-bases"
    $LegacyOverrideRoot = Join-Path $PSScriptRoot ".oblivion-local-overrides"

    # Migrate files protected by older updater versions into the permanent mod overlay.
    if (Test-Path -LiteralPath $LegacyOverrideRoot) {
        foreach ($LegacyFile in Get-ChildItem -LiteralPath $LegacyOverrideRoot -File -Recurse -Force) {
            $RelativePath = $LegacyFile.FullName.Substring($LegacyOverrideRoot.Length).TrimStart([char[]]"\\/")
            if ($RelativePath.Replace("\\", "/") -ieq "README.md") {
                $QuarantinePath = Join-Path $PSScriptRoot ".oblivion-quarantined-mods\README.md"
                New-Item -ItemType Directory -Force -Path (Split-Path -Parent $QuarantinePath) | Out-Null
                if (-not (Test-Path -LiteralPath $QuarantinePath)) {
                    Move-Item -LiteralPath $LegacyFile.FullName -Destination $QuarantinePath -Force
                }
                else {
                    Remove-Item -LiteralPath $LegacyFile.FullName -Force
                }
                Write-Host "Quarantined README.md from the legacy override system; project documentation is not a mod." -ForegroundColor Yellow
                continue
            }
            $ModPath = Join-Path $ModRoot $RelativePath
            $ModDirectory = Split-Path -Parent $ModPath
            New-Item -ItemType Directory -Force -Path $ModDirectory | Out-Null
            Copy-Item -LiteralPath $LegacyFile.FullName -Destination $ModPath -Force
        }
        Remove-Item -LiteralPath $LegacyOverrideRoot -Recurse -Force
        Write-Host "Migrated protected local changes into the mods folder."
    }

    if (-not (Test-Path -LiteralPath $ModRoot)) {
        New-Item -ItemType Directory -Force -Path $ModRoot | Out-Null
        return
    }

    $DisabledMods = @()
    $SettingsPath = Join-Path $env:LOCALAPPDATA "Oblivion\settings.json"
    if (Test-Path -LiteralPath $SettingsPath) {
        try {
            $SavedSettings = Get-Content -LiteralPath $SettingsPath -Raw | ConvertFrom-Json
            if ($null -ne $SavedSettings.disabled_mods) {
                $DisabledMods = @($SavedSettings.disabled_mods | ForEach-Object { ([string]$_).Replace("\", "/").Trim("/") })
            }
        }
        catch {
            Write-Host "Could not read disabled mod settings. All mods will remain enabled." -ForegroundColor Yellow
        }
    }

    # README.md is repository documentation, never an application mod. Move any
    # copy created by older updater versions out of the active mod overlay.
    $LegacyReadmeMod = Join-Path $ModRoot "README.md"
    if (Test-Path -LiteralPath $LegacyReadmeMod -PathType Leaf) {
        $QuarantinePath = Join-Path $PSScriptRoot ".oblivion-quarantined-mods\README.md"
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $QuarantinePath) | Out-Null
        if (-not (Test-Path -LiteralPath $QuarantinePath)) {
            Move-Item -LiteralPath $LegacyReadmeMod -Destination $QuarantinePath -Force
        }
        else {
            Remove-Item -LiteralPath $LegacyReadmeMod -Force
        }
        Write-Host "Removed README.md from the active mod list; it is project documentation, not a mod." -ForegroundColor Yellow
    }

    $Applied = 0
    $Disabled = 0
    $Deleted = 0
    foreach ($ModFile in Get-ChildItem -LiteralPath $ModRoot -File -Recurse -Force) {
        $RelativePath = $ModFile.FullName.Substring($ModRoot.Length).TrimStart([char[]]"\\/")
        $RelativeKey = $RelativePath.Replace("\", "/")
        if ($RelativeKey.StartsWith(".delete/", [System.StringComparison]::OrdinalIgnoreCase)) {
            continue
        }
        # The bootstrap and package manifest must remain upstream-controlled.
        # Applying stale local copies here can break installation before the
        # application has a chance to inspect or repair mods.
        if ($RelativeKey -in @("launch.ps1", "Launch Oblivion.bat", "pyproject.toml")) {
            Write-Host "Skipping protected installer file in mods: $RelativeKey" -ForegroundColor Yellow
            continue
        }
        $DestinationPath = Join-Path $PSScriptRoot $RelativePath
        $DestinationDirectory = Split-Path -Parent $DestinationPath
        New-Item -ItemType Directory -Force -Path $DestinationDirectory | Out-Null

        # Save the clean upstream file before applying the mod. If this path
        # does not exist upstream, record that fact so disabling the mod later
        # removes the generated file instead of leaving it behind.
        $NewFilesRoot = Join-Path $BaseRoot ".new-files"
        $NewFileMarker = Join-Path $NewFilesRoot ($RelativePath + ".new")
        if (Test-Path -LiteralPath $DestinationPath -PathType Leaf) {
            if (Test-Path -LiteralPath $NewFileMarker) {
                Remove-Item -LiteralPath $NewFileMarker -Force
            }
            $BasePath = Join-Path $BaseRoot $RelativePath
            $BaseDirectory = Split-Path -Parent $BasePath
            New-Item -ItemType Directory -Force -Path $BaseDirectory | Out-Null
            Copy-Item -LiteralPath $DestinationPath -Destination $BasePath -Force
        }
        else {
            $MarkerDirectory = Split-Path -Parent $NewFileMarker
            New-Item -ItemType Directory -Force -Path $MarkerDirectory | Out-Null
            if (-not (Test-Path -LiteralPath $NewFileMarker)) {
                Set-Content -LiteralPath $NewFileMarker -Value "Generated by an Oblivion mod." -NoNewline -Encoding utf8
            }
        }

        if ($DisabledMods -contains $RelativeKey) {
            $Disabled++
            continue
        }

        Copy-Item -LiteralPath $ModFile.FullName -Destination $DestinationPath -Force
        $Applied++
    }

    # Deletion markers are applied after normal overrides so a tombstone wins
    # regardless of whether the same path also has a file mod. Disabling the
    # marker restores the upstream or normal-mod file on the next launch.
    $DeleteRoot = Join-Path $ModRoot ".delete"
    if (Test-Path -LiteralPath $DeleteRoot) {
        foreach ($DeleteMarker in Get-ChildItem -LiteralPath $DeleteRoot -File -Recurse -Force) {
            $RelativePath = $DeleteMarker.FullName.Substring($DeleteRoot.Length).TrimStart([char[]]"\\/")
            $RelativeKey = (".delete/" + $RelativePath.Replace("\", "/"))
            if ($DisabledMods -contains $RelativeKey) {
                $Disabled++
                continue
            }

            $DestinationPath = Join-Path $PSScriptRoot $RelativePath
            if (Test-Path -LiteralPath $DestinationPath -PathType Leaf) {
                $NormalModPath = Join-Path $ModRoot $RelativePath
                if (-not (Test-Path -LiteralPath $NormalModPath -PathType Leaf)) {
                    $BasePath = Join-Path $BaseRoot $RelativePath
                    $BaseDirectory = Split-Path -Parent $BasePath
                    New-Item -ItemType Directory -Force -Path $BaseDirectory | Out-Null
                    Copy-Item -LiteralPath $DestinationPath -Destination $BasePath -Force
                }
                Remove-Item -LiteralPath $DestinationPath -Force
                $Deleted++
            }
        }
    }

    Write-Host "Applied $Applied local mod(s); $Deleted file(s) deleted; $Disabled disabled."
}

# Restore clean upstream files before updating, preventing previously applied
# mods from being mistaken for user edits by the updater.
Restore-OblivionModBases
Update-Oblivion
Apply-OblivionMods

# Repair a known malformed message_by_id definition left by an interrupted/older update.
# Explicit mod copies are repaired too, so the same bad line is not reintroduced next launch.
$StorageCandidates = @(
    (Join-Path $PSScriptRoot "src\oblivion\storage.py"),
    (Join-Path $PSScriptRoot "mods\src\oblivion\storage.py")
)
foreach ($StoragePath in $StorageCandidates) {
    if (Test-Path -LiteralPath $StoragePath) {
        $StorageSource = Get-Content -LiteralPath $StoragePath -Raw
        $RepairedSource = [regex]::Replace(
            $StorageSource,
            '(?m)^([ \t]*)def message_by_id\(self, message_id: int\) -> dict\[str, str\] \| None:[ \t]+with self\._connect\(\) as db:',
            '$1def message_by_id(self, message_id: int) -> dict[str, str] | None:' + "`r`n" + '$1    with self._connect() as db'
        )
        if ($RepairedSource -cne $StorageSource) {
            Set-Content -LiteralPath $StoragePath -Value $RepairedSource -NoNewline -Encoding utf8
            Write-Host "Repaired malformed storage.py in $StoragePath." -ForegroundColor Yellow
        }
    }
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

# Validate the package manifest before pip sees it. This also repairs malformed
# manifests left behind by older first-install updater behaviour.
$ProjectFile = Join-Path $PSScriptRoot "pyproject.toml"
& $PythonCommand @PythonArgs -c "import tomllib,sys; tomllib.load(open(sys.argv[1], 'rb'))" $ProjectFile 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "The project manifest is missing or malformed. Restoring the trusted GitHub copy..."
    $RepairManifestPath = Join-Path $env:TEMP ("oblivion-pyproject-" + [guid]::NewGuid().ToString("N") + ".toml")
    try {
        Invoke-WebRequest -Uri "https://raw.githubusercontent.com/Melody-Stryx/Oblivion-AI/main/pyproject.toml" -OutFile $RepairManifestPath
        & $PythonCommand @PythonArgs -c "import tomllib,sys; tomllib.load(open(sys.argv[1], 'rb'))" $RepairManifestPath 2>$null
        if ($LASTEXITCODE -ne 0) {
            throw "The downloaded project manifest is not valid TOML."
        }
        Copy-Item -LiteralPath $RepairManifestPath -Destination $ProjectFile -Force
        Remove-Item -LiteralPath (Join-Path $PSScriptRoot "mods\pyproject.toml") -Force -ErrorAction SilentlyContinue
        Remove-Item -LiteralPath (Join-Path $PSScriptRoot ".oblivion-local-overrides\pyproject.toml") -Force -ErrorAction SilentlyContinue
        Write-Host "Restored pyproject.toml successfully." -ForegroundColor Green
    }
    catch {
        Stop-WithMessage ("Could not restore the project manifest: " + $_.Exception.Message)
    }
    finally {
        Remove-Item -LiteralPath $RepairManifestPath -Force -ErrorAction SilentlyContinue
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
    # Windows PowerShell 5.1 turns native stderr into a terminating error
    # when ErrorActionPreference is Stop, even with redirection. Probe with
    # Continue so a failed import means "reinstall", not "launcher dies".
    $PreviousErrorActionPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        & $VenvPython -c "import PySide6, llama_cpp, oblivion; from importlib.util import find_spec; assert find_spec('oblivion.app') is not None and find_spec('oblivion.runtime') is not None" *> $null
        if ($LASTEXITCODE -ne 0) { $NeedsInstall = $true }
    }
    catch {
        $NeedsInstall = $true
    }
    finally {
        $ErrorActionPreference = $PreviousErrorActionPreference
    }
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
# Model discovery and downloads are handled inside the Local Model Library.

# The recovery script must be parseable before it can validate other mods.
# If its own override is malformed, restore the saved upstream copy first.
$HealthScript = Join-Path $PSScriptRoot "src\oblivion\mod_health.py"
$HealthScriptValid = $true
$PreviousErrorActionPreference = $ErrorActionPreference
try {
    $ErrorActionPreference = "Continue"
    & $VenvPython -m py_compile $HealthScript 2>$null
    if ($LASTEXITCODE -ne 0) { $HealthScriptValid = $false }
}
catch {
    $HealthScriptValid = $false
}
finally {
    $ErrorActionPreference = $PreviousErrorActionPreference
}
if (-not $HealthScriptValid) {
    $HealthBase = Join-Path $PSScriptRoot ".oblivion-mod-bases\src\oblivion\mod_health.py"
    if (Test-Path -LiteralPath $HealthBase) {
        Copy-Item -LiteralPath $HealthBase -Destination $HealthScript -Force
        $FailedMod = "src/oblivion/mod_health.py"
        $SettingsPath = Join-Path $env:LOCALAPPDATA "Oblivion\settings.json"
        $SavedSettings = [pscustomobject]@{}
        if (Test-Path -LiteralPath $SettingsPath) {
            try { $SavedSettings = Get-Content -LiteralPath $SettingsPath -Raw | ConvertFrom-Json } catch { $SavedSettings = [pscustomobject]@{} }
        }
        $DisabledMods = @()
        if ($null -ne $SavedSettings.disabled_mods) { $DisabledMods = @($SavedSettings.disabled_mods) }
        $DisabledMods += $FailedMod
        $DisabledMods = @($DisabledMods | Select-Object -Unique)
        $SavedSettings | Add-Member -NotePropertyName disabled_mods -NotePropertyValue $DisabledMods -Force
        $SettingsDirectory = Split-Path -Parent $SettingsPath
        New-Item -ItemType Directory -Force -Path $SettingsDirectory | Out-Null
        $Utf8NoBom = [System.Text.UTF8Encoding]::new($false)
        [System.IO.File]::WriteAllText($SettingsPath, ($SavedSettings | ConvertTo-Json -Depth 20), $Utf8NoBom)

        $FailureReportPath = Join-Path $env:LOCALAPPDATA "Oblivion\mod_failures.json"
        $FailureEntry = @{
            status = "fallback_active"
            reason = "The mod recovery bootstrap failed Python syntax validation."
            recorded_at = (Get-Date).ToString("o")
        }
        $FailureEntries = @{}
        $FailureEntries[$FailedMod] = $FailureEntry
        $FailureReport = @{ failures = $FailureEntries }
        [System.IO.File]::WriteAllText($FailureReportPath, ($FailureReport | ConvertTo-Json -Depth 20), $Utf8NoBom)
        Write-Host "FELL BACK TO ORIGINAL FILE: $FailedMod" -ForegroundColor Yellow
    }
}

# Validate enabled mods after dependencies are installed. Failed individual
# overrides are disabled and their clean upstream files are restored. The mod
# sources remain available for Oblivion to inspect and repair.
Write-Host "Checking local mods..."
& $VenvPython $HealthScript
if ($LASTEXITCODE -ne 0) {
    Write-Host "The mod health check could not complete. Continuing with the current installation." -ForegroundColor Yellow
}

Write-Host "Starting Oblivion runtime supervisor..."
& $VenvPython -m oblivion.runtime start
if ($LASTEXITCODE -ne 0) {
    Write-Host "The independent runtime supervisor could not start. See the runtime log; the chat application will still launch." -ForegroundColor Yellow
}

Write-Host "Starting Oblivion..."
& $VenvPython -m oblivion
$AppExitCode = $LASTEXITCODE
if ($AppExitCode -ne 0) {
    Write-Host ""
    Write-Host "Oblivion closed with exit code $AppExitCode." -ForegroundColor Yellow
}
Write-Host ""
Write-Host ("Launcher log: " + $LauncherLogPath) -ForegroundColor Cyan
try { Stop-Transcript | Out-Null } catch {}
Read-Host "Oblivion has closed. Press Enter to close this window"
exit $AppExitCode
