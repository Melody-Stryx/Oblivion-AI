"""Qt dialog for managing local GGUF models."""

from __future__ import annotations

import shutil
from pathlib import Path
from threading import Event

from PySide6.QtCore import QObject, QThread, Signal, Qt
from PySide6.QtWidgets import (
    QApplication, QDialog, QFileDialog, QHBoxLayout, QLabel, QListWidget,
    QListWidgetItem, QMessageBox, QProgressDialog, QPushButton, QVBoxLayout,
    QLineEdit,
)

from oblivion.model_manager import ModelManager, RemoteGGUF


class ModelLibraryWorker(QObject):
    completed = Signal(object)
    failed = Signal(str)
    progress = Signal(int, object)

    def __init__(self, operation: str, manager: ModelManager, *, repo_id: str = "",
                 model: RemoteGGUF | None = None, source: str = ""):
        super().__init__()
        self.operation = operation
        self.manager = manager
        self.repo_id = repo_id
        self.model = model
        self.source = source
        self.cancel_event = Event()

    def run(self) -> None:
        try:
            if self.operation == "search":
                result = self.manager.search_catalogue(self.repo_id)
            elif self.operation == "discover":
                result = self.manager.discover(self.repo_id)
            elif self.operation == "download" and self.model is not None:
                result = self.manager.download(
                    self.model,
                    progress=lambda done, total: self.progress.emit(done, total),
                    cancelled=self.cancel_event.is_set,
                )
            elif self.operation == "import":
                source = Path(self.source)
                target = self.manager.models_dir / source.name
                if source.resolve() != target.resolve():
                    if target.exists():
                        raise FileExistsError(f"{target.name} is already in the model library.")
                    shutil.copy2(source, target)
                result = target
            else:
                raise ValueError("Unknown model-library operation.")
            self.completed.emit(result)
        except InterruptedError as exc:
            self.completed.emit(exc)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class ModelLibraryDialog(QDialog):
    def __init__(self, manager: ModelManager, selected_path: str = "", parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Local Model Library")
        self.resize(700, 540)
        self.manager = manager
        self.selected_model = ""
        self.selected_projector = ""
        self._worker_thread: QThread | None = None
        self._worker: ModelLibraryWorker | None = None
        self._progress: QProgressDialog | None = None
        layout = QVBoxLayout(self)

        layout.addWidget(QLabel("Installed local models"))
        self.local = QListWidget()
        layout.addWidget(self.local, 1)
        self._refresh_local(selected_path)

        row = QHBoxLayout()
        import_button = QPushButton("Import GGUF…")
        import_button.clicked.connect(self._import)
        use_button = QPushButton("Use selected model")
        use_button.clicked.connect(self._use)
        row.addWidget(import_button)
        row.addStretch(1)
        row.addWidget(use_button)
        layout.addLayout(row)

        layout.addWidget(QLabel(
            "Recommended pair: Qwen3VL-8B-Instruct-Q4_K_M.gguf and "
            "mmproj-Qwen3VL-8B-Instruct-F16.gguf. Download both, select the base model, "
            "then click Use selected model."
        ))
        layout.addWidget(QLabel("Discover downloadable GGUF files"))
        repo_row = QHBoxLayout()
        self.repo = QLineEdit()
        self.repo.setPlaceholderText("Search models: e.g. Qwen 14B, coding, vision, fast chat")
        find_button = QPushButton("Search catalogue")
        find_button.clicked.connect(self._discover)
        repo_row.addWidget(self.repo, 1)
        repo_row.addWidget(find_button)
        layout.addLayout(repo_row)

        self.remote = QListWidget()
        layout.addWidget(self.remote, 1)
        actions = QHBoxLayout()
        download_button = QPushButton("Download selected")
        download_button.clicked.connect(self._download)
        close_button = QPushButton("Close")
        close_button.clicked.connect(self.reject)
        actions.addStretch(1)
        actions.addWidget(download_button)
        actions.addWidget(close_button)
        layout.addLayout(actions)

    def _refresh_local(self, selected: str = "") -> None:
        self.local.clear()
        for path in self.manager.installed_models():
            item = QListWidgetItem(path.name)
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            self.local.addItem(item)
            if selected and Path(selected).resolve() == path.resolve():
                self.local.setCurrentItem(item)

    def _import(self) -> None:
        if self._worker_thread is not None:
            return
        chosen, _ = QFileDialog.getOpenFileName(
            self, "Import a local GGUF", str(Path.home()), "GGUF models (*.gguf)"
        )
        if chosen:
            self._start_worker(
                ModelLibraryWorker("import", self.manager, source=chosen),
                "Importing model…",
            )

    def _use(self) -> None:
        item = self.local.currentItem()
        if item is None:
            if self.selected_projector:
                self.accept()
                return
            QMessageBox.information(self, "Select a model", "Choose an installed model first.")
            return
        self.selected_model = item.data(Qt.ItemDataRole.UserRole)
        self.accept()

    def _start_worker(self, worker: ModelLibraryWorker, label: str) -> None:
        if self._worker_thread is not None:
            return
        self._worker_thread = QThread(self)
        self._worker = worker
        worker.moveToThread(self._worker_thread)
        self._worker_thread.started.connect(worker.run)
        worker.completed.connect(self._worker_completed)
        worker.failed.connect(self._worker_failed)
        worker.progress.connect(self._download_progress)
        worker.completed.connect(self._worker_thread.quit)
        worker.failed.connect(self._worker_thread.quit)
        worker.completed.connect(worker.deleteLater)
        worker.failed.connect(worker.deleteLater)
        self._worker_thread.finished.connect(self._worker_thread.deleteLater)
        self._worker_thread.finished.connect(self._worker_finished)
        self._set_busy(True)
        self._progress = QProgressDialog(label, "Cancel", 0, 100, self)
        self._progress.setWindowTitle("Model library")
        self._progress.setWindowModality(Qt.WindowModality.WindowModal)
        self._progress.setMinimumDuration(0)
        self._progress.setValue(0)
        self._progress.canceled.connect(worker.cancel_event.set)
        self._worker_thread.start()

    def _set_busy(self, busy: bool) -> None:
        for widget in (self.local, self.remote):
            widget.setEnabled(not busy)
        for button in self.findChildren(QPushButton):
            button.setEnabled(not busy)

    def _download_progress(self, done: int, total: object) -> None:
        if self._progress is None:
            return
        if isinstance(total, int) and total > 0:
            self._progress.setRange(0, 100)
            self._progress.setValue(min(100, int(done * 100 / total)))
            self._progress.setLabelText(
                f"Downloading model…\n{done / (1024 ** 3):.2f} / {total / (1024 ** 3):.2f} GB"
            )
        else:
            self._progress.setRange(0, 0)
            self._progress.setLabelText(f"Downloading model…\n{done / (1024 ** 3):.2f} GB")

    def _worker_completed(self, result: object) -> None:
        if isinstance(result, InterruptedError):
            QMessageBox.information(self, "Download paused", str(result))
        elif isinstance(result, list):
            self.remote.clear()
            for model in result:
                item = QListWidgetItem(f"{model.filename}  |  {model.display_size}")
                item.setData(Qt.ItemDataRole.UserRole, model)
                self.remote.addItem(item)
            if not result:
                QMessageBox.information(
                    self, "No GGUF files",
                    "No GGUF files were found in that public repository.",
                )
        elif isinstance(result, Path):
            if self.manager._is_projector(result):
                self.selected_projector = str(result)
                current_item = self.local.currentItem()
                selected_path = (
                    str(current_item.data(Qt.ItemDataRole.UserRole))
                    if current_item is not None else ""
                )
                self._refresh_local(selected_path)
                QMessageBox.information(
                    self, "Image projector ready",
                    f"Installed {result.name}. Select the base vision model as well, "
                    "then choose Use selected model. The projector will be configured in Settings.",
                )
            else:
                self.selected_model = str(result)
                self._refresh_local(self.selected_model)
                QMessageBox.information(self, "Model ready", f"Installed {result.name}")
        self._finish_progress()

    def _worker_failed(self, error: str) -> None:
        QMessageBox.warning(self, "Model library operation failed", error)
        self._finish_progress()

    def _finish_progress(self) -> None:
        if self._progress is not None:
            self._progress.close()
            self._progress = None

    def _worker_finished(self) -> None:
        self._worker_thread = None
        self._worker = None
        self._set_busy(False)

    def _discover(self) -> None:
        if self._worker_thread is not None:
            return
        self.remote.clear()
        self._start_worker(
            ModelLibraryWorker("search", self.manager, repo_id=self.repo.text().strip()),
            "Searching Hugging Face catalogue…",
        )

    def _download(self) -> None:
        if self._worker_thread is not None:
            return
        item = self.remote.currentItem()
        if item is None:
            QMessageBox.information(self, "Select a model", "Choose a GGUF file to download.")
            return
        model: RemoteGGUF = item.data(Qt.ItemDataRole.UserRole)
        self._start_worker(
            ModelLibraryWorker("download", self.manager, model=model),
            f"Preparing {model.filename}…",
        )

    def closeEvent(self, event) -> None:
        if self._worker_thread is not None and self._worker_thread.isRunning():
            if self._worker is not None:
                self._worker.cancel_event.set()
            QMessageBox.information(
                self, "Model operation in progress",
                "The operation is stopping. Close the model library after it finishes.",
            )
            event.ignore()
            return
        super().closeEvent(event)
