"""Local GGUF model library and Hugging Face downloader."""

from __future__ import annotations

import re
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


@dataclass(frozen=True, slots=True)
class RemoteGGUF:
    repo_id: str
    filename: str
    size: int | None

    @property
    def display_size(self) -> str:
        if self.size is None:
            return "Size unknown"
        return f"{self.size / (1024 ** 3):.2f} GB"


class ModelManager:
    """Manages local GGUF files and downloads public GGUFs from Hugging Face."""

    def __init__(self, models_dir: Path | None = None) -> None:
        self.models_dir = models_dir or Path(__file__).resolve().parents[2] / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def installed_models(self) -> list[Path]:
        return sorted(
            (
                path for path in self.models_dir.glob("*.gguf")
                if path.is_file() and not self._is_projector(path)
            ),
            key=lambda path: path.name.casefold(),
        )

    @staticmethod
    def _is_projector(path: Path) -> bool:
        name = path.name.casefold()
        return name.startswith("mmproj") or ".mmproj." in name

    def installed_projectors(self) -> list[Path]:
        return sorted(
            (
                path for path in self.models_dir.glob("*.gguf")
                if path.is_file() and self._is_projector(path)
            ),
            key=lambda path: path.name.casefold(),
        )


    def search_catalogue(self, query: str, limit: int = 30) -> list[RemoteGGUF]:
        """Search Hugging Face by ordinary text and return matching GGUF files."""
        from urllib.parse import quote

        query = query.strip()
        if not query:
            raise ValueError("Enter a model name, family, or description to search.")

        # Try the complete phrase first, then broaden to its useful terms.
        searches = [query]
        terms = [term for term in re.findall(r"[A-Za-z0-9.+_-]+", query) if len(term) > 1]
        if len(terms) > 1:
            searches.extend(reversed(terms))
        seen_repos: set[str] = set()
        results: list[RemoteGGUF] = []

        for term in searches:
            url = (
                "https://huggingface.co/api/models?search=" + quote(term)
                + "&filter=gguf&sort=downloads&direction=-1&limit=" + str(limit)
                + "&expand[]=siblings"
            )
            request = urllib.request.Request(
                url, headers={"User-Agent": "Oblivion-AI/0.1", "Accept": "application/json"}
            )
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    payload = json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                raise RuntimeError(f"Hugging Face search failed with HTTP {exc.code}.") from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                raise RuntimeError(f"Could not reach Hugging Face: {exc}") from exc

            for repo in payload if isinstance(payload, list) else []:
                repo_id = repo.get("modelId") or repo.get("id") or ""
                if not repo_id or repo_id in seen_repos:
                    continue
                seen_repos.add(repo_id)
                siblings = repo.get("siblings") or []
                for item in siblings:
                    filename = item.get("rfilename", "")
                    if not filename.lower().endswith(".gguf"):
                        continue
                    size = item.get("size")
                    if size is None:
                        size = (item.get("lfs") or {}).get("size")
                    results.append(RemoteGGUF(
                        repo_id, filename, int(size) if size is not None else None
                    ))

            if results:
                break

        return sorted(
            results,
            key=lambda item: (
                item.size is None, item.size or 0,
                item.repo_id.casefold(), item.filename.casefold()
            ),
        )

    def discover(self, repo_id: str) -> list[RemoteGGUF]:
        repo_id = repo_id.strip().strip("/")
        parts = repo_id.split("/")
        if (
            len(parts) != 2
            or any(not part or part in {".", ".."} or part.strip() != part for part in parts)
            or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", part) for part in parts)
        ):
            raise ValueError("Enter a valid Hugging Face repository ID in owner/repository format.")
        url = f"https://huggingface.co/api/models/{repo_id}"
        request = urllib.request.Request(
            url, headers={"User-Agent": "Oblivion-AI/0.1", "Accept": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 401 or exc.code == 403:
                raise RuntimeError("This repository is private or gated. Only public repositories are supported currently.") from exc
            if exc.code == 404:
                raise RuntimeError("Hugging Face repository not found.") from exc
            raise RuntimeError(f"Hugging Face returned HTTP {exc.code}.") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"Could not reach Hugging Face: {exc}") from exc

        files = []
        for item in payload.get("siblings", []):
            name = item.get("rfilename", "")
            if name.lower().endswith(".gguf"):
                size = item.get("size")
                if size is None:
                    size = (item.get("lfs") or {}).get("size")
                files.append(RemoteGGUF(repo_id, name, int(size) if size is not None else None))
        return sorted(files, key=lambda item: (item.size is None, item.size or 0, item.filename.casefold()))

    def download(
        self,
        model: RemoteGGUF,
        *,
        progress: Callable[[int, int | None], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> Path:
        filename = Path(model.filename)
        if filename.is_absolute() or ".." in filename.parts or filename.suffix.lower() != ".gguf":
            raise ValueError("Invalid GGUF filename.")
        target = self.models_dir / filename.name
        partial = target.with_name(target.name + ".partial")
        target.parent.mkdir(parents=True, exist_ok=True)

        url = f"https://huggingface.co/{model.repo_id}/resolve/main/{model.filename}"
        existing = partial.stat().st_size if partial.exists() else 0
        headers = {"User-Agent": "Oblivion-AI/0.1"}
        if existing:
            headers["Range"] = f"bytes={existing}-"
        request = urllib.request.Request(url, headers=headers)

        try:
            response = urllib.request.urlopen(request, timeout=60)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Model download failed with HTTP {exc.code}.") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Could not start model download: {exc}") from exc

        with response:
            status = getattr(response, "status", response.getcode())
            if existing and status != 206:
                existing = 0
                partial.unlink(missing_ok=True)
            total_header = response.headers.get("Content-Range", "").rsplit("/", 1)
            total = model.size
            if len(total_header) == 2 and total_header[1].isdigit():
                total = int(total_header[1])
            elif total is None and response.headers.get("Content-Length", "").isdigit():
                total = existing + int(response.headers["Content-Length"])
            mode = "ab" if existing else "wb"
            downloaded = existing
            with partial.open(mode) as output:
                while True:
                    if cancelled and cancelled():
                        raise InterruptedError("Download cancelled. The partial file was kept so it can resume later.")
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
                    downloaded += len(chunk)
                    if progress:
                        progress(downloaded, total)
                output.flush()
                os.fsync(output.fileno())

        if total is not None and partial.stat().st_size != total:
            raise RuntimeError(
                f"Download is incomplete ({partial.stat().st_size} of {total} bytes). "
                "Run the download again to resume."
            )
        if target.exists():
            target = self.models_dir / f"{filename.stem}-{model.repo_id.split('/')[-1]}{filename.suffix}"
        partial.replace(target)
        return target
