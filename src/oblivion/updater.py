from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path

OWNER = "Melody-Stryx"
REPO = "Oblivion-AI"
ASSET_NAME = "Oblivion-runtime.zip"
RUNTIME_DIR = "_OblivionRuntime"
APP_EXE = "OblivionRuntime.exe"
USER_AGENT = "Oblivion-AI-Runtime-Updater"


class RuntimeUpdateError(RuntimeError):
    pass


def _request_json(url: str) -> dict:
    request = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"}
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_safely(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for info in bundle.infolist():
            target = (destination / info.filename).resolve()
            if target != root and root not in target.parents:
                raise RuntimeUpdateError("The update archive contains an unsafe path.")
        bundle.extractall(destination)
    if not (destination / APP_EXE).is_file():
        raise RuntimeUpdateError(f"The update package is missing {APP_EXE}.")


class RuntimeUpdateManager:
    """Download and stage runtime updates without interrupting the running app."""

    def __init__(self, install_dir: Path | None = None):
        self.install_dir = Path(install_dir or Path.cwd()).resolve()
        self.runtime_dir = self.install_dir / RUNTIME_DIR
        self.pending_dir = self.install_dir / (RUNTIME_DIR + ".pending")

    def check_and_stage(self) -> str | None:
        release = _request_json(
            f"https://api.github.com/repos/{OWNER}/{REPO}/releases/latest"
        )
        version = str(release.get("tag_name", "")).strip()
        if not version:
            raise RuntimeUpdateError("GitHub did not return a runtime release version.")

        installed_marker = self.runtime_dir / ".release-version"
        installed = installed_marker.read_text(encoding="utf-8").strip() if installed_marker.is_file() else ""
        pending_marker = self.pending_dir / ".release-version"
        pending = pending_marker.read_text(encoding="utf-8").strip() if pending_marker.is_file() else ""
        if version in {installed, pending}:
            return None

        asset = next(
            (item for item in release.get("assets", []) if item.get("name") == ASSET_NAME),
            None,
        )
        if not asset or not asset.get("browser_download_url"):
            raise RuntimeUpdateError(f"The release is missing {ASSET_NAME}.")

        temp_root = Path(tempfile.mkdtemp(prefix=".oblivion-update-", dir=self.install_dir))
        try:
            archive = temp_root / ASSET_NAME
            staging = temp_root / "runtime"
            request = urllib.request.Request(
                asset["browser_download_url"], headers={"User-Agent": USER_AGENT}
            )
            with urllib.request.urlopen(request, timeout=90) as response, archive.open("wb") as output:
                shutil.copyfileobj(response, output, length=1024 * 1024)

            expected = str(asset.get("digest") or "")
            if expected.startswith("sha256:") and _sha256(archive).lower() != expected.split(":", 1)[1].lower():
                raise RuntimeUpdateError("The downloaded runtime failed its SHA-256 check.")

            _extract_safely(archive, staging)
            (staging / ".release-version").write_text(version, encoding="utf-8")

            replacement = self.install_dir / (RUNTIME_DIR + ".pending-new")
            if replacement.exists():
                shutil.rmtree(replacement, ignore_errors=True)
            staging.rename(replacement)
            if self.pending_dir.exists():
                shutil.rmtree(self.pending_dir, ignore_errors=True)
            replacement.rename(self.pending_dir)
            return version
        finally:
            shutil.rmtree(temp_root, ignore_errors=True)

    def schedule_activation_after_exit(self, process_id: int | None = None) -> bool:
        """Start a hidden Windows helper that swaps the runtime after this process exits."""
        if os.name != "nt" or not (self.pending_dir / APP_EXE).is_file():
            return False

        script = self.install_dir / ".oblivion-apply-update.cmd"
        script.write_text(
            "@echo off\r\n"
            "setlocal\r\n"
            f"set TARGET_PID={int(process_id or os.getpid())}\r\n"
            ":wait_for_oblivion\r\n"
            'tasklist /FI "PID eq %TARGET_PID%" /NH 2>NUL | find "%TARGET_PID%" >NUL\r\n'
            "if not errorlevel 1 (timeout /t 1 /nobreak >NUL & goto wait_for_oblivion)\r\n"
            'cd /d "%~dp0"\r\n'
            'if exist "_OblivionRuntime.old" rmdir /s /q "_OblivionRuntime.old"\r\n'
            'if exist "_OblivionRuntime" move "_OblivionRuntime" "_OblivionRuntime.old" >NUL\r\n'
            'move "_OblivionRuntime.pending" "_OblivionRuntime" >NUL\r\n'
            'if errorlevel 1 (if exist "_OblivionRuntime.old" move "_OblivionRuntime.old" "_OblivionRuntime" >NUL & exit /b 1)\r\n'
            'if exist "_OblivionRuntime.old" rmdir /s /q "_OblivionRuntime.old"\r\n'
            'del "%~f0" >NUL 2>NUL\r\n',
            encoding="utf-8",
        )
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
        try:
            subprocess.Popen(
                ["cmd.exe", "/c", str(script)],
                cwd=str(self.install_dir),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                creationflags=flags,
            )
            return True
        except OSError:
            return False
