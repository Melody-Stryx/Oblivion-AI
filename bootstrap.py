from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import threading
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox

OWNER = "Melody-Stryx"
REPO = "Oblivion-AI"
ASSET_NAME = "Oblivion-runtime.zip"
RUNTIME_DIR = "_OblivionRuntime"
APP_EXE = "OblivionRuntime.exe"
USER_AGENT = "Oblivion-AI-Bootstrap"
DEFAULT_CHAT_MODEL = "qwen3.5-9b-q4"
MODEL_REPOSITORY = "gguf/Qwen3.5-9B-GGUF"
MODEL_FILES = (
    "qwen3.5-9b-Q4_K_M.gguf",
    "mmproj-qwen3.5-9b-F16.gguf",
)


def stop_legacy_model_server() -> None:
    """Stop only the detached model process previously started by Oblivion's old launcher."""
    local_root = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    legacy_log = local_root / "Oblivion" / "logs" / "ollama-serve.log"
    if not legacy_log.is_file():
        return
    script = (
        "$targets = Get-CimInstance Win32_Process -Filter \"Name='ollama.exe'\" | "
        "Where-Object { $_.CommandLine -match '(?i)\\sserve(?:\\s|$)' }; "
        "foreach ($item in $targets) { "
        "Stop-Process -Id $item.ProcessId -Force -ErrorAction SilentlyContinue }"
    )
    try:
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden",
             "-Command", script],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            check=False,
        )
        if result.returncode == 0:
            retired_log = legacy_log.with_name("ollama-serve.log.retired")
            legacy_log.replace(retired_log)
    except (OSError, subprocess.SubprocessError):
        pass


def ensure_local_model_files(post) -> None:
    """Download model weights only; inference is performed in-process by Oblivion."""
    model_dir = (
        Path(os.environ.get("LOCALAPPDATA") or Path.home())
        / "Oblivion" / "models" / "qwen3.5-9b"
    )
    model_dir.mkdir(parents=True, exist_ok=True)
    missing = [
        filename for filename in MODEL_FILES
        if not (model_dir / filename).is_file()
        or (model_dir / filename).stat().st_size <= 1024 * 1024
    ]
    if not missing:
        return
    estimated = sum(
        6_200_000_000 if filename == MODEL_FILES[0] else 950_000_000
        for filename in missing
    )
    if shutil.disk_usage(model_dir).free < estimated + 512 * 1024 ** 2:
        raise RuntimeError(
            "Oblivion does not have enough free disk space to download the missing local model files."
        )

    for filename in missing:
        destination = model_dir / filename
        temporary = destination.with_suffix(destination.suffix + ".download")
        url = f"https://huggingface.co/{MODEL_REPOSITORY}/resolve/main/{filename}"
        post("status", "Downloading Oblivion's local model…" if filename == MODEL_FILES[0]
             else "Downloading Oblivion's vision projector…")
        request = urllib.request.Request(
            url, headers={"User-Agent": USER_AGENT, "Accept": "application/octet-stream"}
        )
        try:
            with urllib.request.urlopen(request, timeout=180) as response, temporary.open("wb") as output:
                total = int(response.headers.get("Content-Length", "0") or 0)
                copied = 0
                while True:
                    chunk = response.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
                    copied += len(chunk)
                    if total:
                        post("detail", f"{filename}: {copied / 1073741824:.2f} / {total / 1073741824:.2f} GiB")
            if temporary.stat().st_size < 1024 * 1024:
                raise RuntimeError(f"The downloaded model file is unexpectedly small: {filename}")
            os.replace(temporary, destination)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise


def request_json(url: str) -> dict:
    req = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"}
    )
    with urllib.request.urlopen(req, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


def activate_staged_runtime(staging: Path, runtime_dir: Path, old_dir: Path) -> bool:
    """Swap runtimes when possible; defer safely if Windows has the current one locked."""
    if old_dir.exists():
        shutil.rmtree(old_dir, ignore_errors=True)
    if runtime_dir.exists():
        try:
            runtime_dir.rename(old_dir)
        except PermissionError:
            if (runtime_dir / APP_EXE).is_file():
                return False
            raise
    try:
        staging.rename(runtime_dir)
    except Exception:
        if old_dir.exists() and not runtime_dir.exists():
            old_dir.rename(runtime_dir)
        raise
    shutil.rmtree(old_dir, ignore_errors=True)
    return True


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

class Launcher:
    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title("Oblivion")
        self.root.geometry("440x132")
        self.root.resizable(False, False)
        self.root.attributes("-topmost", True)
        self.status = tk.StringVar(value="Checking for Oblivion updates…")
        ttk.Label(self.root, textvariable=self.status, padding=(16, 16, 16, 8)).pack(fill="x")
        self.progress = ttk.Progressbar(self.root, mode="indeterminate")
        self.progress.pack(fill="x", padx=16, pady=(0, 8))
        self.detail = ttk.Label(self.root, text="The launcher will remain responsive.")
        self.detail.pack(padx=16, anchor="w")
        self.progress.start(12)
        self.messages: list[tuple[str, str]] = []
        self.root.after(100, self.start_worker)
        self.root.after(100, self.poll_worker)

    def post(self, kind: str, value: str) -> None:
        self.messages.append((kind, value))

    def poll_worker(self) -> None:
        while self.messages:
            kind, value = self.messages.pop(0)
            if kind == "status":
                self.status.set(value)
            elif kind == "detail":
                self.detail.configure(text=value)
            elif kind == "error":
                self.progress.stop()
                messagebox.showerror("Oblivion could not start", value, parent=self.root)
                self.root.destroy()
                return
            elif kind == "launch":
                self.progress.stop()
                self.root.destroy()
                try:
                    subprocess.Popen(
                        [value],
                        cwd=str(Path(sys.executable).resolve().parent),
                        env=os.environ.copy(),
                        close_fds=True,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                except Exception as exc:
                    messagebox.showerror("Oblivion could not start", str(exc))
                return
        if self.root.winfo_exists():
            self.root.after(100, self.poll_worker)

    def start_worker(self) -> None:
        threading.Thread(target=self.install_and_launch, daemon=True).start()

    def install_and_launch(self) -> None:
        install_dir = Path(sys.executable).resolve().parent
        runtime_dir = install_dir / RUNTIME_DIR
        app_path = runtime_dir / APP_EXE
        marker = runtime_dir / ".release-version"
        try:
            stop_legacy_model_server()
            installed = marker.read_text(encoding="utf-8").strip() if marker.exists() else ""
            try:
                self.post("status", "Checking GitHub for updates…")
                release = request_json(
                    f"https://api.github.com/repos/{OWNER}/{REPO}/releases/latest"
                )
            except Exception:
                if app_path.is_file():
                    self.post("status", "GitHub unavailable. Starting installed version…")
                    release = None
                else:
                    raise

            version = str(release.get("tag_name", "")).strip() if release else installed
            if release and not version:
                raise RuntimeError("GitHub did not return a release version.")

            if release and (installed != version or not app_path.is_file()):
                self.post("status", f"Downloading Oblivion {version}…")
                asset = next(
                    (item for item in release.get("assets", []) if item.get("name") == ASSET_NAME),
                    None,
                )
                if not asset:
                    raise RuntimeError(f"The release is missing {ASSET_NAME}.")

                temp_root = Path(tempfile.mkdtemp(prefix="oblivion-update-", dir=install_dir))
                archive = temp_root / ASSET_NAME
                staging = temp_root / "runtime"
                try:
                    req = urllib.request.Request(
                        asset["browser_download_url"], headers={"User-Agent": USER_AGENT}
                    )
                    with urllib.request.urlopen(req, timeout=60) as response, archive.open("wb") as out:
                        total = int(response.headers.get("Content-Length", "0") or 0)
                        copied = 0
                        while True:
                            chunk = response.read(1024 * 1024)
                            if not chunk:
                                break
                            out.write(chunk)
                            copied += len(chunk)
                            if total:
                                self.post("detail", f"Downloaded {copied / 1048576:.0f} / {total / 1048576:.0f} MB")

                    expected = asset.get("digest")
                    if expected and expected.startswith("sha256:"):
                        if sha256_file(archive).lower() != expected.split(":", 1)[1].lower():
                            raise RuntimeError("The downloaded runtime failed its SHA-256 check.")

                    self.post("status", "Installing Oblivion…")
                    staging.mkdir()
                    with zipfile.ZipFile(archive) as bundle:
                        root = staging.resolve()
                        for info in bundle.infolist():
                            target = (staging / info.filename).resolve()
                            if target != root and root not in target.parents:
                                raise RuntimeError("The update archive contains an unsafe path.")
                        bundle.extractall(staging)

                    staged_app = staging / APP_EXE
                    if not staged_app.is_file():
                        raise RuntimeError("The downloaded package is missing OblivionRuntime.exe.")

                    old_dir = install_dir / (RUNTIME_DIR + ".old")
                    if activate_staged_runtime(staging, runtime_dir, old_dir):
                        (runtime_dir / ".release-version").write_text(version, encoding="utf-8")
                    else:
                        self.post(
                            "detail",
                            "Update deferred: the current runtime is still in use. Close any running Oblivion window and restart to update.",
                        )
                finally:
                    shutil.rmtree(temp_root, ignore_errors=True)

            config_file = install_dir / ".env"
            defaults = {
                "OBLIVION_MODEL_ID": DEFAULT_CHAT_MODEL,
                "OBLIVION_CLOUD_BASE_URL": "",
                "OBLIVION_CLOUD_MODEL": "",
                "OBLIVION_CLOUD_API_KEY": "",
                "OBLIVION_NORMAL_INTERVAL_SECONDS": "2.5",
                "OBLIVION_GAME_INTERVAL_SECONDS": "6",
                "OBLIVION_ANALYSIS_COOLDOWN_SECONDS": "3.5",
                "OBLIVION_MAX_IMAGE_WIDTH": "1024",
            }
            lines = config_file.read_text(encoding="utf-8").splitlines() if config_file.exists() else []
            positions = {}
            for index, line in enumerate(lines):
                key, separator, value = line.partition("=")
                if separator and key.strip() in defaults:
                    positions[key.strip()] = index
                    if not value.strip() and defaults[key.strip()]:
                        lines[index] = f"{key.strip()}={defaults[key.strip()]}"
            for key, value in defaults.items():
                if key not in positions:
                    lines.append(f"{key}={value}")
            config_file.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")

            # Remove obsolete local-server settings without touching other user preferences.
            cleaned_lines = []
            for line in config_file.read_text(encoding="utf-8").splitlines():
                key, separator, _value = line.partition("=")
                if separator and (
                    key.strip().startswith("OBLIVION_OLLAMA_")
                    or key.strip() in {
                        "OBLIVION_CHAT_MODEL", "OBLIVION_MODEL_KEEP_ALIVE",
                        "OBLIVION_VISION_CONTEXT", "OBLIVION_CHAT_TIMEOUT_SECONDS",
                        "OBLIVION_VISION_TIMEOUT_SECONDS",
                    }
                ):
                    continue
                cleaned_lines.append(line)
            config_file.write_text("\n".join(cleaned_lines).rstrip() + "\n", encoding="utf-8")

            ensure_local_model_files(self.post)

            self.post("status", "Starting Oblivion…")
            self.post("launch", str(app_path))
        except (urllib.error.URLError, TimeoutError) as exc:
            self.post("error", f"GitHub could not be reached. Check your internet connection and try again.\n\n{exc}")
        except Exception as exc:
            self.post("error", f"{type(exc).__name__}: {exc}")


def main() -> None:
    if os.name != "nt":
        raise SystemExit("The Oblivion launcher is currently Windows-only.")
    launcher = Launcher()
    launcher.root.mainloop()


if __name__ == "__main__":
    main()
