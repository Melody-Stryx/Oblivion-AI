from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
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


def request_json(url: str) -> dict:
    req = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"}
    )
    with urllib.request.urlopen(req, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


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
        self.root.geometry("420x118")
        self.root.resizable(False, False)
        self.root.attributes("-topmost", True)
        self.status = tk.StringVar(value="Checking for Oblivion updates…")
        ttk.Label(self.root, textvariable=self.status, padding=(16, 16, 16, 8)).pack(fill="x")
        self.progress = ttk.Progressbar(self.root, mode="indeterminate")
        self.progress.pack(fill="x", padx=16, pady=(0, 16))
        self.progress.start(12)
        self.root.update()

    def set_status(self, text: str) -> None:
        self.status.set(text)
        self.root.update_idletasks()

    def run(self) -> None:
        install_dir = Path(sys.executable).resolve().parent
        runtime_dir = install_dir / RUNTIME_DIR
        try:
            app_path = runtime_dir / APP_EXE
            marker = runtime_dir / ".release-version"
            installed = marker.read_text(encoding="utf-8").strip() if marker.exists() else ""
            try:
                release = request_json(
                    f"https://api.github.com/repos/{OWNER}/{REPO}/releases/latest"
                )
            except Exception:
                if app_path.is_file():
                    self.set_status("GitHub is unavailable. Starting the installed version…")
                    release = None
                else:
                    raise

            version = str(release.get("tag_name", "")).strip() if release else installed
            if release and not version:
                raise RuntimeError("GitHub did not return a release version.")

            if release and (installed != version or not app_path.is_file()):
                self.set_status(f"Downloading Oblivion {version}…")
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
                        shutil.copyfileobj(response, out)

                    expected = asset.get("digest")
                    if expected and expected.startswith("sha256:"):
                        if sha256_file(archive).lower() != expected.split(":", 1)[1].lower():
                            raise RuntimeError("The downloaded runtime failed its SHA-256 check.")

                    self.set_status("Installing Oblivion…")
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

                    # Swap only after the new package has been fully downloaded and extracted.
                    old_dir = install_dir / (RUNTIME_DIR + ".old")
                    if old_dir.exists():
                        shutil.rmtree(old_dir, ignore_errors=True)
                    if runtime_dir.exists():
                        runtime_dir.rename(old_dir)
                    try:
                        staging.rename(runtime_dir)
                    except Exception:
                        if old_dir.exists() and not runtime_dir.exists():
                            old_dir.rename(runtime_dir)
                        raise
                    shutil.rmtree(old_dir, ignore_errors=True)
                    marker = runtime_dir / ".release-version"
                    marker.write_text(version, encoding="utf-8")
                finally:
                    shutil.rmtree(temp_root, ignore_errors=True)

            config_file = install_dir / ".env"
            if not config_file.exists():
                config_file.write_text(
                    "OBLIVION_OLLAMA_URL=http://127.0.0.1:11434\\n"
                    "OBLIVION_OLLAMA_MODEL=qwen2.5vl:7b\\n"
                    "OBLIVION_CLOUD_BASE_URL=\\n"
                    "OBLIVION_CLOUD_MODEL=\\n"
                    "OBLIVION_CLOUD_API_KEY=\\n"
                    "OBLIVION_NORMAL_INTERVAL_SECONDS=2.5\\n"
                    "OBLIVION_GAME_INTERVAL_SECONDS=6\\n"
                    "OBLIVION_ANALYSIS_COOLDOWN_SECONDS=3.5\\n"
                    "OBLIVION_MAX_IMAGE_WIDTH=1024\\n",
                    encoding="utf-8",
                )

            self.set_status("Starting Oblivion…")
            self.progress.stop()
            self.root.destroy()
            env = os.environ.copy()
            subprocess.Popen(
                [str(app_path)],
                cwd=str(install_dir),
                env=env,
                close_fds=True,
            )
        except (urllib.error.URLError, TimeoutError) as exc:
            self.progress.stop()
            messagebox.showerror(
                "Oblivion could not update",
                f"GitHub could not be reached. Check your internet connection and try again.\n\n{exc}",
                parent=self.root,
            )
            self.root.destroy()
        except Exception as exc:
            self.progress.stop()
            messagebox.showerror("Oblivion could not start", str(exc), parent=self.root)
            self.root.destroy()


def main() -> None:
    if os.name != "nt":
        raise SystemExit("The Oblivion launcher is currently Windows-only.")
    launcher = Launcher()
    launcher.root.after(100, launcher.run)
    launcher.root.mainloop()


if __name__ == "__main__":
    main()
