"""Qt dialog for managing local GGUF models."""

from __future__ import annotations

import shutil
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication, QDialog, QFileDialog, QHBoxLayout, QLabel, QListWidget,
    QListWidgetItem, QMessageBox, QProgressDialog, QPushButton, QVBoxLayout,
    QLineEdit,
)

from oblivion.model_manager import ModelManager, RemoteGGUF


class ModelLibraryDialog(QDialog):
    def __init__(self, manager: ModelManager, selected_path: str = "", parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Local Model Library")
        self.resize(700, 540)
        self.manager = manager
        self.selected_model = ""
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

        layout.addWidget(QLabel("Discover downloadable GGUF files"))
        repo_row = QHBoxLayout()
        self.repo = QLineEdit("Qwen/Qwen3-14B-GGUF")
        self.repo.setPlaceholderText("Hugging Face repository: owner/name")
        find_button = QPushButton("Find models")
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
        chosen, _ = QFileDialog.getOpenFileName(
            self, "Import a local GGUF", str(Path.home()), "GGUF models (*.gguf)"
        )
        if not chosen:
            return
        source = Path(chosen)
        target = self.manager.models_dir / source.name
        try:
            if source.resolve() != target.resolve():
                if target.exists():
                    raise FileExistsError(f"{target.name} is already in the model library.")
                shutil.copy2(source, target)
            self._refresh_local(str(target))
            self.selected_model = str(target)
        except OSError as exc:
            QMessageBox.critical(self, "Import failed", str(exc))

    def _use(self) -> None:
        item = self.local.currentItem()
        if item is None:
            QMessageBox.information(self, "Select a model", "Choose an installed model first.")
            return
        self.selected_model = item.data(Qt.ItemDataRole.UserRole)
        self.accept()

    def _discover(self) -> None:
        self.remote.clear()
        try:
            models = self.manager.discover(self.repo.text())
        except Exception as exc:
            QMessageBox.warning(self, "Model discovery failed", str(exc))
            return
        for model in models:
            item = QListWidgetItem(f"{model.filename}  |  {model.display_size}")
            item.setData(Qt.ItemDataRole.UserRole, model)
            self.remote.addItem(item)
        if not models:
            QMessageBox.information(self, "No GGUF files", "No GGUF files were found in that public repository.")

    def _download(self) -> None:
        item = self.remote.currentItem()
        if item is None:
            QMessageBox.information(self, "Select a model", "Choose a GGUF file to download.")
            return
        model: RemoteGGUF = item.data(Qt.ItemDataRole.UserRole)
        progress = QProgressDialog("Preparing download…", "Cancel", 0, 100, self)
        progress.setWindowTitle("Downloading model")
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)
        last_percent = [-1]

        def report(done: int, total: int | None) -> None:
            QApplication.processEvents()
            if total:
                progress.setRange(0, 100)
                percent = min(100, int(done * 100 / total))
                if percent != last_percent[0]:
                    progress.setValue(percent)
                    progress.setLabelText(
                        f"{model.filename}\n{done / (1024 ** 3):.2f} / {total / (1024 ** 3):.2f} GB"
                    )
                    last_percent[0] = percent
            else:
                progress.setRange(0, 0)
                progress.setLabelText(f"{model.filename}\n{done / (1024 ** 3):.2f} GB downloaded")

        try:
            path = self.manager.download(
                model, progress=report, cancelled=progress.wasCanceled
            )
            progress.setValue(100)
            self.selected_model = str(path)
            self._refresh_local(self.selected_model)
            QMessageBox.information(self, "Download complete", f"Installed {path.name}")
        except InterruptedError as exc:
            QMessageBox.information(self, "Download paused", str(exc))
        except Exception as exc:
            QMessageBox.critical(self, "Download failed", str(exc))
        finally:
            progress.close()
