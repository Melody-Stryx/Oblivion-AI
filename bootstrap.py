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
import urllib.parse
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
DEFAULT_CHAT_MODEL = "qwen2.5vl:7b"


def request_json(url: str) -> dict:
    req = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"}
    )
    with urllib.request.urlopen(req, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


def select_runtime_release(releases: list[dict]) -> dict | None:
    """Ignore launcher/source releases; only runtime-tagged releases can update the app."""
    for release in releases:
        tag = str(release.get("tag_name", "")).strip()
        assets = release.get("assets", [])
        if tag.startswith("runtime-") and any(
            asset.get("name") == ASSET_NAME and asset.get("browser_download_url")
            for asset in assets
        ):
            return release
    return None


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

OLLAMA_INSTALLER_URL = "https://ollama.com/download/OllamaSetup.exe"
OLLAMA_SIGNER_PATTERN = r"(^|, )O=Ollama Inc\.(,|$)"


def read_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, separator, value = line.partition("=")
            if separator and key.strip():
                values[key.strip()] = value.strip()
    return values


def normalize_ollama_url(value: str) -> str:
    """Reject malformed local endpoint values and fall back to the safe default."""
    candidate = (value or "").strip().strip('"').strip("'")
    try:
        parsed = urllib.parse.urlsplit(candidate)
        # Accessing .port validates that any explicit port is numeric and in range.
        port = parsed.port
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
            or (port is not None and not 1 <= port <= 65535)
            or any(character in candidate for character in "\r\n\t")
        ):
            raise ValueError("Invalid Ollama URL")
        return candidate.rstrip("/")
    except (TypeError, ValueError):
        return "http://127.0.0.1:11434"


def persist_ollama_url(path: Path, url: str) -> None:
    """Repair only the Ollama URL setting, preserving all other user settings."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    replaced = False
    for index, line in enumerate(lines):
        key, separator, _value = line.partition("=")
        if separator and key.strip() == "OBLIVION_OLLAMA_URL":
            lines[index] = f"OBLIVION_OLLAMA_URL={url}"
            replaced = True
            break
    if not replaced:
        lines.append(f"OBLIVION_OLLAMA_URL={url}")
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def ollama_request(base_url: str, endpoint: str, payload: dict | None = None, timeout: int = 20):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
    request = urllib.request.Request(base_url.rstrip("/") + endpoint, data=data, headers=headers)
    return urllib.request.urlopen(request, timeout=timeout)


def ollama_model_installed(base_url: str, model: str) -> bool:
    with ollama_request(base_url, "/api/tags") as response:
        data = json.loads(response.read().decode("utf-8"))
    wanted = model.casefold()
    return any(
        str(item.get("name", item.get("model", ""))).casefold() == wanted
        for item in data.get("models", [])
    )


def verify_ollama_installer(installer: Path) -> None:
    script = (
        "$s=Get-AuthenticodeSignature -LiteralPath '"
        + str(installer).replace("'", "''")
        + "'; if($s.Status -ne 'Valid' -or $s.SignerCertificate.Subject -notmatch '"
        + OLLAMA_SIGNER_PATTERN
        + "'){exit 23}; exit 0"
    )
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True, text=True, timeout=30, check=False
    )
    if result.returncode != 0:
        raise RuntimeError(
            "The Ollama installer failed its Windows code-signature check. "
            "It was not executed. " + result.stderr.strip()
        )


def install_ollama(post) -> Path:
    installer = Path(tempfile.gettempdir()) / "OllamaSetup.exe"
    post("status", "Downloading the official Ollama installer…")
    request = urllib.request.Request(OLLAMA_INSTALLER_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response, installer.open("wb") as output:
        total = int(response.headers.get("Content-Length", "0") or 0)
        copied = 0
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            output.write(chunk)
            copied += len(chunk)
            if total:
                post("detail", f"Ollama installer: {copied / 1048576:.0f} / {total / 1048576:.0f} MB")
    post("status", "Verifying the Ollama installer…")
    verify_ollama_installer(installer)
    post("status", "Installing Ollama for this Windows user…")
    result = subprocess.run(
        [str(installer), "/VERYSILENT", "/NORESTART", "/SUPPRESSMSGBOXES"],
        capture_output=True, text=True, timeout=900, check=False
    )
    if result.returncode != 0:
        raise RuntimeError(f"Ollama installation failed (exit code {result.returncode}). {result.stderr.strip()}")
    candidates = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe",
        Path.home() / "AppData" / "Local" / "Programs" / "Ollama" / "ollama.exe",
    ]
    executable = shutil.which("ollama")
    if executable:
        return Path(executable)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise RuntimeError("Ollama installed, but its command-line executable could not be located.")


def ollama_api_ready(base_url: str, timeout: int = 3) -> bool:
    try:
        with ollama_request(base_url, "/api/tags", timeout=timeout) as response:
            return response.status == 200
    except (OSError, urllib.error.URLError, TimeoutError, ValueError):
        return False


def ollama_service_log_path() -> Path:
    root = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    path = root / "Oblivion" / "logs" / "ollama-serve.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def ensure_ollama_server(base_url: str, post) -> Path | None:
    if ollama_api_ready(base_url):
        return None

    parsed = urllib.parse.urlsplit(base_url)
    if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise RuntimeError(f"The configured Ollama server at {base_url} is unavailable.")

    executable = shutil.which("ollama")
    if not executable:
        candidates = [
            Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "Programs" / "Ollama" / "ollama.exe",
            Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Ollama" / "ollama.exe",
            Path(os.environ.get("ProgramW6432", "C:/Program Files")) / "Ollama" / "ollama.exe",
        ]
        executable = next((str(path) for path in candidates if path.is_file()), None)

    if not executable:
        executable = str(install_ollama(post))
    else:
        executable = str(Path(executable).resolve())

    post("status", "Starting the Ollama service…")
    # The installer may already have launched the tray application and its server.
    # Give that process a moment before starting a second server instance.
    for _ in range(12):
        if ollama_api_ready(base_url):
            return Path(executable)
        time.sleep(1)

    log_path = ollama_service_log_path()
    service_env = os.environ.copy()
    service_env["OLLAMA_HOST"] = parsed.netloc
    flags = (
        getattr(subprocess, "DETACHED_PROCESS", 0)
        | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    )
    try:
        with log_path.open("ab") as log:
            process = subprocess.Popen(
                [executable, "serve"],
                cwd=str(Path(executable).parent),
                env=service_env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                close_fds=True,
                creationflags=flags,
            )
    except OSError as exc:
        raise RuntimeError(f"Windows could not start Ollama ({exc}).") from exc

    for _ in range(120):
        if ollama_api_ready(base_url):
            return Path(executable)
        exit_code = process.poll()
        if exit_code is not None:
            # A tray/service process may have won the race to bind the API port.
            if ollama_api_ready(base_url):
                return Path(executable)
            break
        time.sleep(1)

    try:
        diagnostic = log_path.read_text(encoding="utf-8", errors="replace")[-3000:].strip()
    except OSError:
        diagnostic = ""
    detail = (
        f"Ollama exited with code {process.returncode}." if process.poll() is not None
        else "Ollama remained running but its API did not become available."
    )
    if diagnostic:
        detail += f"\n\nOllama startup log:\n{diagnostic}"
    detail += f"\n\nDiagnostic log: {log_path}"
    raise RuntimeError(f"Oblivion could not connect to its local Ollama service. {detail}")


def pull_ollama_model(base_url: str, model: str, post) -> None:
    if ollama_model_installed(base_url, model):
        post("status", f"AI model {model} is ready.")
        return
    post("status", f"Downloading Oblivion's AI model ({model})…")
    request = urllib.request.Request(
        base_url.rstrip("/") + "/api/pull",
        data=json.dumps({"model": model, "stream": True}).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
    )
    last_detail = "Preparing model download…"
    with urllib.request.urlopen(request, timeout=180) as response:
        for raw_line in response:
            if not raw_line.strip():
                continue
            update = json.loads(raw_line.decode("utf-8"))
            if update.get("error"):
                raise RuntimeError(f"Ollama could not download {model}: {update['error']}")
            status = str(update.get("status", "Downloading model…"))
            total = int(update.get("total", 0) or 0)
            completed = int(update.get("completed", 0) or 0)
            if total:
                percent = min(100, completed * 100 // total)
                last_detail = f"{status}: {percent}% ({completed / 1073741824:.1f} / {total / 1073741824:.1f} GB)"
            else:
                last_detail = status
            post("detail", last_detail[:110])
    if not ollama_model_installed(base_url, model):
        raise RuntimeError(f"Ollama finished downloading, but {model} is not listed as installed.")
    post("status", "Oblivion's AI model is ready.")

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
            installed = marker.read_text(encoding="utf-8").strip() if marker.exists() else ""
            try:
                self.post("status", "Checking GitHub for runtime updates…")
                releases = request_json(
                    f"https://api.github.com/repos/{OWNER}/{REPO}/releases?per_page=100"
                )
                release = select_runtime_release(releases if isinstance(releases, list) else [])
                if release is None and app_path.is_file():
                    self.post("status", "No runtime update is published. Starting installed version…")
                elif release is None:
                    raise RuntimeError("No published Oblivion runtime release was found.")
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
                "OBLIVION_OLLAMA_URL": "http://127.0.0.1:11434",
                "OBLIVION_OLLAMA_MODEL": DEFAULT_CHAT_MODEL,
                "OBLIVION_CHAT_MODEL": DEFAULT_CHAT_MODEL,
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

            settings = read_env_file(config_file)
            configured_ollama_url = settings.get("OBLIVION_OLLAMA_URL", "")
            ollama_url = normalize_ollama_url(configured_ollama_url)
            if ollama_url != configured_ollama_url.strip().rstrip("/"):
                persist_ollama_url(config_file, ollama_url)
                self.post("detail", "Repaired an invalid Ollama address in the configuration.")
            chat_model = settings.get("OBLIVION_CHAT_MODEL") or settings.get("OBLIVION_OLLAMA_MODEL") or DEFAULT_CHAT_MODEL
            ensure_ollama_server(ollama_url, self.post)
            pull_ollama_model(ollama_url, chat_model, self.post)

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
