from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from PySide6.QtCore import QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QLabel, QMainWindow, QPushButton,
    QTextEdit, QVBoxLayout, QWidget
)

from oblivion.capture import ScreenCapture
from oblivion.providers import ModelRouter, ProviderConfig
from oblivion.resource_manager import ResourceManager


PROMPT = (
    "You are Oblivion, a concise real-time desktop companion. "
    "Describe only useful, clearly visible context. Point out an actionable detail "
    "or potential issue if one is apparent. Do not invent details. If there is nothing "
    "worth interrupting the user for, say so briefly. Keep the response under 100 words."
)


class AnalysisThread(QThread):
    completed = Signal(str, str)
    failed = Signal(str)

    def __init__(self, router: ModelRouter, capture: ScreenCapture, mode: str) -> None:
        super().__init__()
        self.router = router
        self.capture = capture
        self.mode = mode

    def run(self) -> None:
        try:
            frame = self.capture.jpeg()
            actual_mode, result = self.router.analyse(frame, PROMPT, self.mode)
            self.completed.emit(actual_mode, result)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class OblivionWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Oblivion AI")
        self.resize(620, 560)

        self.resources = ResourceManager()
        self.config = ProviderConfig.from_environment()
        self.router = ModelRouter(self.config)
        max_width = int(os.getenv("OBLIVION_MAX_IMAGE_WIDTH", "1024"))
        self.capture = ScreenCapture(max_width=max_width)

        self.normal_interval = float(os.getenv("OBLIVION_NORMAL_INTERVAL_SECONDS", "2.5"))
        self.game_interval = float(os.getenv("OBLIVION_GAME_INTERVAL_SECONDS", "6"))
        self.base_cooldown = float(os.getenv("OBLIVION_ANALYSIS_COOLDOWN_SECONDS", "3.5"))
        self.observing = False
        self.worker: AnalysisThread | None = None
        self.last_analysis = 0.0
        self._close_pending = False

        root = QWidget()
        layout = QVBoxLayout(root)
        self.setCentralWidget(root)

        self.heading = QLabel("OBLIVION")
        self.heading.setStyleSheet("font-size: 24px; font-weight: 700;")
        layout.addWidget(self.heading)

        self.status = QLabel("Idle. Your applications always have priority.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        self.metrics = QLabel("Waiting for system telemetry…")
        self.metrics.setWordWrap(True)
        self.metrics.setStyleSheet("font-family: Consolas, monospace;")
        layout.addWidget(self.metrics)

        self.foreground = QLabel("Foreground application: detecting…")
        self.foreground.setWordWrap(True)
        layout.addWidget(self.foreground)

        self.observe_toggle = QCheckBox(
            "Enable screen observation (screenshots are analysed only when enabled)"
        )
        self.observe_toggle.setChecked(False)
        self.observe_toggle.toggled.connect(self.on_observation_permission_changed)
        layout.addWidget(self.observe_toggle)

        self.start_button = QPushButton("Start observing")
        self.start_button.clicked.connect(self.toggle_observation)
        layout.addWidget(self.start_button)

        self.output = QTextEdit()
        self.output.setReadOnly(True)
        self.output.setPlaceholderText(
            "Oblivion's observations will appear here. No screenshots are saved to disk."
        )
        layout.addWidget(self.output)

        self.footer = QLabel(
            "Screen observation is OFF by default. Pause it before opening sensitive content."
        )
        self.footer.setWordWrap(True)
        self.footer.setStyleSheet("color: #888;")
        layout.addWidget(self.footer)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(1000)
        self.resources.snapshot()

    def on_observation_permission_changed(self, enabled: bool) -> None:
        if not enabled and self.observing:
            self.observing = False
            self.start_button.setText("Start observing")
            self.status.setText("Screen observation disabled. No new captures will be taken.")

    def toggle_observation(self) -> None:
        if not self.observing and not self.observe_toggle.isChecked():
            self.status.setText("Enable the screen-observation checkbox first.")
            return
        self.observing = not self.observing
        self.start_button.setText("Pause observation" if self.observing else "Start observing")
        self.status.setText(
            "Observation enabled. Resource policy is active."
            if self.observing
            else "Paused. No new screen captures or model requests will start."
        )
        if self.observing:
            self.last_analysis = 0.0

    def refresh(self) -> None:
        snapshot = self.resources.snapshot()
        self.metrics.setText(
            f"CPU {snapshot.cpu_percent:4.0f}%   RAM {snapshot.ram_percent:4.0f}% "
            f"({snapshot.ram_available_gb:.1f} GB available)\n"
            f"GPU {self._fmt(snapshot.gpu_util_percent)}   "
            f"VRAM {self._fmt(snapshot.gpu_memory_percent)}"
        )
        title = snapshot.foreground_title[:90]
        self.foreground.setText(
            f"Foreground: {snapshot.foreground_process}"
            + (f" | {title}" if title else "")
            + (" | GAME/FULLSCREEN" if snapshot.game_like else "")
        )

        if not self.observing or (self.worker and self.worker.isRunning()):
            return

        decision = self.resources.decide(
            snapshot,
            cloud_available=self.config.cloud_available,
            normal_interval=self.normal_interval,
            game_interval=self.game_interval,
            base_cooldown=self.base_cooldown,
        )
        if decision.mode == "paused":
            self.status.setText(f"Protective pause: {decision.reason}")
            return
        if decision.mode == "defer":
            self.status.setText(f"Waiting: {decision.reason}")
            return

        mode = decision.mode
        if mode == "local" and not self.config.local_available:
            if self.config.cloud_available:
                mode = "cloud"
            else:
                self.status.setText(
                    "Monitoring is active, but no model is configured. "
                    "Set OBLIVION_OLLAMA_MODEL or configure the optional cloud endpoint."
                )
                return

        now = time.monotonic()
        if now - self.last_analysis < decision.analysis_cooldown:
            self.status.setText(
                f"Ready | {mode.upper()} route | next analysis in "
                f"{max(0, int(decision.analysis_cooldown - (now - self.last_analysis)))}s"
            )
            return

        self.status.setText(f"Analysing with {mode.upper()}: {decision.reason}")
        self.last_analysis = now
        self.worker = AnalysisThread(self.router, self.capture, mode)
        self.worker.completed.connect(self.on_analysis)
        self.worker.failed.connect(self.on_error)
        self.worker.finished.connect(self.on_worker_finished)
        self.worker.start()

    def on_analysis(self, mode: str, result: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self.output.append(f"[{stamp}] [{mode.upper()}]\n{result}\n")
        self.status.setText(f"Ready | Last analysis used {mode.upper()} inference.")

    def on_error(self, message: str) -> None:
        self.output.append(f"[{time.strftime('%H:%M:%S')}] [ERROR] {message}\n")
        self.status.setText("Analysis failed. Monitoring remains available.")

    def on_worker_finished(self) -> None:
        if self.worker:
            self.worker.deleteLater()
            self.worker = None
        if self._close_pending:
            self.close()

    @staticmethod
    def _fmt(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.0f}%"

    def closeEvent(self, event) -> None:
        self.observing = False
        if self.worker and self.worker.isRunning():
            self._close_pending = True
            self.status.setText("Finishing the current request before closing…")
            event.ignore()
            return
        event.accept()


def main() -> None:
    load_dotenv(Path.cwd() / ".env")
    if sys.platform == "win32":
        try:
            import psutil
            psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass
    app = QApplication(sys.argv)
    window = OblivionWindow()
    window.show()
    sys.exit(app.exec())
