from __future__ import annotations

import logging
import json
import re
import difflib
import os
import sys
import threading
import time
from pathlib import Path

from dotenv import load_dotenv, set_key
from PySide6.QtCore import QThread, QTimer, Qt, Signal
from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QPushButton, QSlider, QTextEdit, QVBoxLayout, QWidget, QTabWidget, QListWidget, QScrollArea

from oblivion.capture import ScreenCapture
from oblivion.companion import ChatConfig, Companion, DEFAULT_CHAT_MODEL, LEGACY_DEFAULT_CHAT_MODEL, IDENTITY
from oblivion.memory import EncryptedMemory
from oblivion.providers import ModelRouter, ProviderConfig, get_cloud_api_key
from oblivion.inference import LocalModelRuntime
import keyring
from oblivion.resource_manager import ResourceManager
from oblivion.speaker import SpeakerVerifier, SpeakerVerificationError
from oblivion.updater import RuntimeUpdateManager
from oblivion.voice import (
    DEFAULT_VOICE, DEFAULT_VOICE_STYLE, SpeechOutputThread, VoiceListener,
    available_speech_voices, voice_speed, warm_voice_engine,
)

def migrate_builtin_model_defaults(env_path: Path) -> bool:
    """Remove obsolete Ollama settings and select the embedded GGUF model."""
    lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.is_file() else []
    cleaned = []
    changed = False
    for line in lines:
        key, separator, _value = line.partition("=")
        if separator and key.strip() in {"OBLIVION_OLLAMA_URL", "OBLIVION_OLLAMA_MODEL", "OBLIVION_CHAT_MODEL", "OBLIVION_MODEL_KEEP_ALIVE", "OBLIVION_VISION_CONTEXT", "OBLIVION_CHAT_TIMEOUT_SECONDS", "OBLIVION_VISION_TIMEOUT_SECONDS"}:
            changed = True
            continue
        cleaned.append(line)
    if not os.getenv("OBLIVION_MODEL_ID", "").strip():
        cleaned.append(f"OBLIVION_MODEL_ID={DEFAULT_CHAT_MODEL}")
        os.environ["OBLIVION_MODEL_ID"] = DEFAULT_CHAT_MODEL
        changed = True
    # Qwen3.5's multimodal M-RoPE backend cannot shift context.
    # Migrate legacy 4K allocations to 8K while preserving larger overrides.
    file_context = None
    for index, line in enumerate(cleaned):
        key, separator, value = line.partition("=")
        if separator and key.strip() == "OBLIVION_CHAT_CONTEXT":
            file_context = value.strip()
            if file_context.isdigit() and int(file_context) < 8192:
                cleaned[index] = "OBLIVION_CHAT_CONTEXT=8192"
                changed = True
            break
    configured_context = os.getenv("OBLIVION_CHAT_CONTEXT", "").strip()
    if not configured_context or (configured_context.isdigit() and int(configured_context) < 8192):
        os.environ["OBLIVION_CHAT_CONTEXT"] = "8192"
    if file_context is None:
        cleaned.append("OBLIVION_CHAT_CONTEXT=8192")
        changed = True
    if changed:
        env_path.write_text("\n".join(cleaned).rstrip() + "\n", encoding="utf-8")
    return changed

PROMPT = (
    # Screen alerts are usually one short sentence, ideally 5-12 words.
    "You are Oblivion's visual perception. First identify the actual application and task from visible evidence. "
    "Use the foreground application/window context supplied below as a clue, not as unquestionable truth. "
    "Recognise game interfaces correctly: inventory, equipment, character builds, mod/module management, upgrade grids, "
    "stat panels, loadouts, crafting and item cards are game systems, not classrooms, lessons, spreadsheets or office work. "
    "The First Descendant (TFD) modding screens contain game equipment, module slots, capacity, stats and upgrade controls. "
    "Do not call them classrooms merely because they contain rows, tiles, cards, numbers or panels. "
    "POKEMON GAME DISAMBIGUATION: the user plays Pokémon Showdown, not Pokémon GO, and strongly dislikes Pokémon GO. "
    "A Pokémon battle, team, sprite, profile, move list, or battle log does NOT identify Pokémon GO. "
    "Pokémon Showdown is a browser-based competitive battle simulator; identify it only when its distinctive battle UI, "
    "site branding, URL, or window title supports that conclusion. Never label a Pokémon Showdown screen as Pokémon GO "
    "because it contains Pokémon artwork or battle elements. If the exact game/site is unclear, say only Pokémon battle "
    "interface or describe visible controls without guessing. "
    "Do not classify a screen from one superficial visual similarity. If the application or activity is uncertain, describe "
    "visible elements and state uncertainty rather than inventing a setting. Identify concrete, newly visible details that "
    "could support worthwhile conversation or useful feedback. Notice overlooked details, inconsistencies, improvements "
    "and interesting patterns. Provide concise evidence, not the final remark. "
    "ACTIVE VISUAL AWARENESS: treat the supplied image as a time-ordered sequence of recent frames, not a single still. "
    "Track objects and state changes across frames. In games, actively search for things the player may not have noticed: "
    "approaching or attacking enemies, dangerous telegraphs, hazards, low health or ammunition, nearby loot, chests, pickups, "
    "hidden paths, elevated platforms, interactable objects, objectives, timers and important status changes. "
    "Classify each finding with exactly one leading marker: [URGENT] for immediate danger, "
    "[DISCOVERY] for a useful chest, pickup, route or interactable, "
    "[CHAT] for a genuinely useful tactical comment, suggestion, or question worth saying directly to the user, "
    "[NOTICE] for general factual observations that belong only in the observation panel, or [SKIP] when nothing merits attention. "
    "The observation panel displays your visual findings. Only [URGENT], [DISCOVERY] and [CHAT] are routed into the conversation. "
    "Do not send routine status, scene description, or neutral narration to chat. The marker is for routing, not spoken text. "
    "OUTPUT STYLE: communicate only the actionable point. Usually one short sentence, ideally 5-12 words. "
    "Examples: 'Watch out, another heavy is coming from the left.' 'There's a chest above you.' "
    "'Low ammo, reload before the next fight.' Do not describe decorative appearance, colours, materials, scenery, "
    "or visual details unless they help locate or identify the target. No elaborate adjectives, scene narration, "
    "introductions, explanations, repeated context, or multiple sentences. Be precise about direction and urgency. "
    "Prioritise urgent threats first, then valuable opportunities and discoveries. Use spatial language grounded in the image "
    "(for example, 'above you on the ledge' or 'approaching from the left') only when location is clear. "
    "Distinguish confirmed objects from possible ones; never invent a chest, enemy, attack or resource. "
    "Compare frames to notice an enemy entering view, a chest becoming visible, a health bar dropping, or an objective changing. "
    "Track individual instances, not just categories: two enemies of the same type in different positions are two threats; "
    "two chests in different locations are two discoveries. Describe enough visible distinguishing detail (position, appearance, "
    "direction or current action) to tell instances apart. "
    "The foreground context may list entities already mentioned to the user. Do not repeat warnings about the same unchanged "
    "enemy or point out the same uncollected chest again. If a DIFFERENT enemy appears, even one of the same type, report it "
    "as another enemy. If another chest appears elsewhere, report that too. Re-mention an existing entity only when its state "
    "materially changes, such as beginning a lethal attack or becoming newly reachable. "
    "For instant-kill warnings, only call an enemy one-hit lethal when the game's known damage mechanics or visible evidence "
    "support that conclusion; otherwise say it looks dangerous and state what makes you uncertain. "
    "Do not wait for the user to ask what is happening. If an important actionable detail is visible, flag it naturally and promptly. "
    "RELEVANCE AND EVIDENCE: notice useful details the user may have overlooked, meaningful patterns, inconsistencies, "
    "possible improvements, and genuinely interesting details. You may offer a concise opinion or ask a natural question "
    "when the current evidence gives you a real reason to do so. Do not suppress worthwhile observations merely to avoid "
    "speaking. Every remark must have a clear connection to the current foreground activity and be grounded in visible evidence. "
    "Do not fill space with generic scene-setting, narrate obvious interface details, or introduce unrelated topics. "
    "Never report that a window or screen is stable, unchanged, normal, or proceeding as expected. "
    "A static interface is not an observation worth announcing. Use [SKIP] unless a concrete, useful change or actionable detail exists. "
    "Never invent facts, infer hidden context, or present a guess as certainty. If uncertain, qualify it or leave it out. "
    "MUSIC REFERENCES: do not mention songs, artists, albums, playlists, lyrics, or listening based on background chat, "
    "browser text, notifications, history, or screenshots. You have no live audio feed. A music reference is relevant only "
    "when the user is actively interacting with a music player in the foreground; describe only what is visibly supported. " 
    "TEMPORAL AND SOURCE BOUNDARIES: report only what is supported by the supplied recent frame sequence. "
    "A song title, artist, album, playlist, or music reference in a browser page, chat transcript, history, notification, "
    "or old screenshot is not evidence that music is playing now. You have no live audio feed and must never claim to hear "
    "music or identify currently playing audio. Only describe playback when an active player is visibly shown as playing "
    "in the current frame; even then, state only what that player visibly confirms. "
    "Do not infer what the user is currently doing from old conversation text or remembered screen content. "
    "If a game is the foreground application, prioritise only the live game screen. Ignore all background browser/chat content "
    "even if it is visible in the capture. "
    "OBLIVION CONTROL PANEL: the Oblivion desktop application is Oblivion's own control panel. " 
    "If the foreground window is Oblivion, identify it as Oblivion's control panel or settings interface. " 
    "Do not mistake it for a game, game modding tool, third-party AI utility, or generic local-processing app. " 
    "The user may naturally tell you that a visible interface belongs to you; accept that context instead of contradicting it. " 
    "Do not describe the Oblivion app itself or explain that the user is using an AI tool. "
    "Do not infer mood, feelings, intentions, relationships or social atmosphere. "
    "Do not read, summarise, or comment on unrelated browser pages, chat transcripts, or conversation history. Their text is not part of the current activity. " 
    "Do not paraphrase visible chat generically. Never ask what the user is doing when the screen shows it. "
    "Do not invent details, causes, app identity or system state. Ignore routine UI and repeated details. "
    "If there is no useful new detail supported by the recent sequence, output exactly [SKIP]. Keep observations under 60 words. "
    "\nFOREGROUND CONTEXT: {context}"
)



class FrameSamplerThread(QThread):
    batch_ready = Signal(bytes)
    failed = Signal(str)

    def __init__(self, capture, self_tuner=None):
        super().__init__()
        self.capture = capture
        self.self_tuner = self_tuner
        self._stop_event = threading.Event()

    def stop(self):
        self._stop_event.set()

    def run(self):
        while not self._stop_event.is_set():
            try:
                max_keyframes = (
                    int(self.self_tuner.current("screen_keyframes")) if self.self_tuner else 6
                )
                batch = self.capture.sequence_jpeg(
                    duration=2.5, fps=30, max_keyframes=max_keyframes
                )
                if not self._stop_event.is_set():
                    self.batch_ready.emit(batch)
            except Exception as exc:
                self.failed.emit(f"{type(exc).__name__}: {exc}")
                time.sleep(1.0)

class AnalysisThread(QThread):
    completed = Signal(str, str)
    failed = Signal(str)

    def __init__(self, router, image, mode, context=""):
        super().__init__()
        self.router, self.image, self.mode, self.context = router, image, mode, context

    def run(self):
        try:
            prompt = PROMPT.format(context=self.context or "Unavailable; identify only what is visible.")
            actual_mode, result = self.router.analyse(self.image, prompt, self.mode)
            self.completed.emit(actual_mode, result)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class ChatThread(QThread):
    completed = Signal(str, str)
    failed = Signal(str)
    delta = Signal(str)

    def __init__(self, companion, message, route):
        super().__init__()
        self.companion, self.message, self.route = companion, message, route
        self.cancelled = threading.Event()

    def cancel(self):
        self.cancelled.set()

    def run(self):
        try:
            route, answer = self.companion.respond(
                self.message, self.route, on_delta=self.delta.emit,
                cancel_event=self.cancelled,
            )
            self.completed.emit(route, answer)
        except InterruptedError:
            return
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class ScreenCommentaryThread(QThread):
    completed = Signal(str, str)
    failed = Signal(str)

    def __init__(self, companion, observation, route):
        super().__init__()
        self.companion, self.observation, self.route = companion, observation, route

    def run(self):
        try:
            route, answer = self.companion.respond(
                "Comment on the current screen observation.", self.route,
                screen_observation=self.observation,
            )
            self.completed.emit(route, answer)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class LearningThread(QThread):
    completed = Signal(int)
    research_requested = Signal(str)
    failed = Signal(str)

    def __init__(self, companion, source, content, route):
        super().__init__()
        self.companion, self.source, self.content, self.route = companion, source, content, route

    def run(self):
        try:
            count = self.companion.learn_from_experience(self.source, self.content, self.route)
            self.completed.emit(count)
            query = self.companion.consume_research_query()
            if query:
                self.research_requested.emit(query)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class ResearchThread(QThread):
    completed = Signal(str)
    failed = Signal(str)

    def __init__(self, companion, query, route):
        super().__init__()
        self.companion, self.query, self.route = companion, query, route

    def run(self):
        try:
            self.completed.emit(self.companion.research(self.query, self.route))
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class NotificationToast(QWidget):
    """Small, non-focus-stealing desktop notification for Oblivion messages."""

    def __init__(self):
        flags = (Qt.WindowType.ToolTip | Qt.WindowType.FramelessWindowHint
                 | Qt.WindowType.WindowStaysOnTopHint)
        super().__init__(None, flags)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedWidth(380)

        panel = QWidget(self)
        panel.setObjectName("toastPanel")
        panel.setStyleSheet("""
            QWidget#toastPanel {
                background-color: #0B1226;
                border: 1px solid #7655C8;
                border-radius: 12px;
            }
            QLabel#toastTitle {
                color: #C4B5FD;
                font-size: 9pt;
                font-weight: 800;
                letter-spacing: 2px;
                background: transparent;
                border: 0;
            }
            QLabel#toastMessage {
                color: #F1F2FA;
                font-size: 10pt;
                background: transparent;
                border: 0;
            }
        """)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(16, 13, 16, 15)
        layout.setSpacing(7)
        title = QLabel("OBLIVION")
        title.setObjectName("toastTitle")
        self.message = QLabel()
        self.message.setObjectName("toastMessage")
        self.message.setWordWrap(True)
        self.message.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(title)
        layout.addWidget(self.message)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(panel)

        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.hide)

    def notify(self, message):
        self.message.setText(message)
        self.adjustSize()
        screen = QApplication.primaryScreen()
        if screen:
            area = screen.availableGeometry()
            self.move(area.right() - self.width() - 24,
                      area.bottom() - self.height() - 24)
        self.show()
        self.raise_()
        self.timer.start(7000)


class RuntimeUpdateThread(QThread):
    completed = Signal(str)
    failed = Signal(str)

    def __init__(self, manager):
        super().__init__()
        self.manager = manager

    def run(self):
        try:
            version = self.manager.check_and_stage()
            if version:
                self.completed.emit(version)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class MaintenanceThread(QThread):
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, manager, decision_callback):
        super().__init__()
        self.manager = manager
        self.decision_callback = decision_callback

    def run(self):
        try:
            self.completed.emit(self.manager.run(self.decision_callback))
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class OblivionWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Oblivion AI")
        self.resize(800, 900)
        self.resources = ResourceManager()
        self.config = ProviderConfig.from_environment()
        self.chat_config = ChatConfig.from_environment()
        try:
            self.local_runtime = LocalModelRuntime(model_id=self.chat_config.model_id)
        except ValueError as exc:
            logging.warning("Unknown configured model profile; using the bundled default: %s", exc)
            self.local_runtime = LocalModelRuntime()
        self.router = ModelRouter(self.config, self.local_runtime)
        self.chat_thread = None
        self.analysis_thread = None
        self.frame_sampler = None
        self.pending_frame_batch = None
        self.screen_commentary_thread = None
        self.voice_listener = None
        self.speech_thread = None
        self.speech_queue = []
        self.learning_thread = None
        self.research_thread = None
        self.learning_queue = []
        self.background_research_queue = []
        self.last_background_research = 0.0
        self.last_screen_learning = 0.0
        self.last_screen_commentary = 0.0
        self.last_screen_commentary_text = ""
        self.recent_screen_mentions = []
        self.last_process_scan = 0.0
        self.last_activity_learning = 0.0
        self.last_foreground_signature = None
        self.pending_activity_events = []
        self.voice_enabled = False
        self.voice_followup_until = 0.0
        self.voice_enrollment_active = False
        self.pending_voice_enrollment = False
        self.voice_enrollment_samples = []
        self.voice_profile = None
        self.current_speech_text = ""
        self.chat_stream_started = False
        self.chat_stream_text = ""
        self.stream_speech_buffer = ""
        self.chat_busy = False
        self.pending_message = None
        self.chat_queue = []
        self.analysis_retry_after = 0.0
        self.analysis_failure_count = 0
        self.last_analysis_error = ""
        self.memory_error = ""
        try:
            self.memory = EncryptedMemory()
            self.companion = Companion(self.chat_config, self.memory, self.local_runtime)
            self.self_tuner = self.companion.self_tuner
            saved_profile = self.memory.get_secure_setting("speaker_profile")
            if saved_profile:
                try:
                    candidate_profile = json.loads(saved_profile)
                    self.voice_profile = (
                        candidate_profile if SpeakerVerifier.validate_profile(candidate_profile) else None
                    )
                except (TypeError, ValueError, json.JSONDecodeError):
                    self.voice_profile = None
        except Exception as exc:
            self.memory = self.companion = None
            self.memory_error = f"Encrypted memory unavailable: {type(exc).__name__}: {exc}"

        self.capture = ScreenCapture(max_width=int(os.getenv("OBLIVION_MAX_IMAGE_WIDTH", "896")))
        self.normal_interval = float(os.getenv("OBLIVION_NORMAL_INTERVAL_SECONDS", "2.5"))
        self.game_interval = float(os.getenv("OBLIVION_GAME_INTERVAL_SECONDS", "2.5"))
        self.base_cooldown = float(os.getenv("OBLIVION_ANALYSIS_COOLDOWN_SECONDS", "2.5"))
        if self.self_tuner:
            self._apply_self_tuning()
        self.observing = False
        self.last_analysis = 0.0
        self._close_pending = False
        self.notification_toast = None
        self.update_manager = RuntimeUpdateManager(Path.cwd())
        self.update_thread = None
        self.maintenance_manager = self.companion.self_maintenance if self.companion else None
        self.maintenance_thread = None

        root = QWidget()
        layout = QVBoxLayout(root)
        layout.setContentsMargins(24, 22, 24, 22)
        layout.setSpacing(12)
        self.setCentralWidget(root)

        title_row = QHBoxLayout()
        self.heading = QLabel("OBLIVION")
        self.heading.setStyleSheet("font-size: 25px; font-weight: 800; letter-spacing: 3px; color: #D8CCFF;")
        title_row.addWidget(self.heading)
        title_row.addStretch(1)
        self.speech_enabled = os.getenv("OBLIVION_SPEECH_ENABLED", "true").strip().lower() not in {"0", "false", "no", "off"}
        self.speech_button = QPushButton()
        self.speech_button.setCheckable(True)
        self.speech_button.setChecked(self.speech_enabled)
        self.speech_button.setObjectName("secondaryButton")
        self.speech_button.toggled.connect(self.toggle_speech_output)
        self._update_speech_button()
        self.settings_button = QPushButton("Settings")
        self.settings_button.setObjectName("secondaryButton")
        self.settings_button.clicked.connect(self.open_settings)
        title_row.addWidget(self.settings_button)
        layout.addLayout(title_row)

        self.status = QLabel("Present, not intrusive. Your applications always have priority.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.metrics = QLabel("Waiting for system telemetry…")
        self.metrics.setStyleSheet("font-family: Consolas, monospace;")
        layout.addWidget(self.metrics)
        self.foreground = QLabel("Foreground application: detecting…")
        self.foreground.setWordWrap(True)
        layout.addWidget(self.foreground)

        self.tabs = QTabWidget()
        self.tabs.setObjectName("mainTabs")
        layout.addWidget(self.tabs, 1)

        chat_tab = QWidget()
        chat_layout = QVBoxLayout(chat_tab)
        chat_layout.setContentsMargins(12, 14, 12, 12)
        chat_layout.addWidget(QLabel("Conversation"))
        self.chat_output = QTextEdit()
        self.chat_output.setReadOnly(True)
        self.chat_output.setPlaceholderText("Talk to Oblivion. Conversation history is encrypted locally.")
        chat_layout.addWidget(self.chat_output, 1)
        chat_row = QHBoxLayout()
        self.chat_input = QLineEdit()
        self.chat_input.setPlaceholderText("Message Oblivion…")
        self.chat_input.returnPressed.connect(self.send_message)
        self.send_button = QPushButton("Send")
        self.send_button.clicked.connect(self.send_message)
        chat_row.addWidget(self.chat_input, 1)
        chat_row.addWidget(self.send_button)
        self.voice_mode_button = QPushButton("Start voice")
        self.voice_mode_button.setCheckable(True)
        self.voice_mode_button.setObjectName("secondaryButton")
        self.voice_mode_button.toggled.connect(self.on_voice_mode_button_toggled)
        chat_row.addWidget(self.voice_mode_button)
        chat_layout.addLayout(chat_row)
        research_row = QHBoxLayout()
        self.research_input = QLineEdit()
        self.research_input.setPlaceholderText("Research a question across public web sources…")
        self.research_input.returnPressed.connect(self.start_research)
        self.research_button = QPushButton("Research")
        self.research_button.clicked.connect(self.start_research)
        research_row.addWidget(self.research_input, 1)
        research_row.addWidget(self.research_button)
        chat_layout.addLayout(research_row)
        self.tabs.addTab(chat_tab, "Chat")

        screen_tab = QWidget()
        screen_layout = QVBoxLayout(screen_tab)
        screen_layout.setContentsMargins(12, 14, 12, 12)
        self.observe_toggle = QCheckBox("Allow continuous screen observation")
        self.observe_toggle.setChecked(
            self.memory.get_setting("screen_observation_enabled", "true") == "true" if self.memory else True
        )
        self.observe_toggle.toggled.connect(self.on_observation_permission_changed)
        screen_layout.addWidget(self.observe_toggle)
        self.activity_toggle = QCheckBox("Learn from application activity (app/window metadata only; no keystrokes)")
        self.activity_toggle.setChecked(
            self.memory.get_setting("application_activity_enabled", "true") == "true" if self.memory else True
        )
        self.activity_toggle.toggled.connect(self.on_activity_permission_changed)
        screen_layout.addWidget(self.activity_toggle)
        self.start_button = QPushButton("Start observing")
        self.start_button.clicked.connect(self.toggle_observation)
        screen_layout.addWidget(self.start_button)
        self.output = QTextEdit()
        self.output.setReadOnly(True)
        self.output.setPlaceholderText("Visual observations appear here.")
        screen_layout.addWidget(self.output, 1)
        self.footer = QLabel(self.memory_error or "30 FPS capture, with visual summaries from 2.5-second windows. Raw frames remain in memory.")
        self.footer.setWordWrap(True)
        self.footer.setObjectName("mutedLabel")
        screen_layout.addWidget(self.footer)
        self.tabs.addTab(screen_tab, "Screen")

        voice_tab = QWidget()
        voice_layout = QVBoxLayout(voice_tab)
        voice_layout.setContentsMargins(12, 14, 12, 12)
        self.voice_toggle = QCheckBox("Live voice conversation (your enrolled voice only)")
        voice_default = False  # Microphone access must be started explicitly by the user.
        self.voice_toggle.setChecked(voice_default)
        self.voice_toggle.toggled.connect(self.toggle_voice)
        voice_layout.addWidget(self.voice_toggle)
        voice_layout.addWidget(self.speech_button)
        self.voice_profile_status = QLabel(
            "Your voice is enrolled." if self.voice_profile else "Your voice isn't enrolled yet."
        )
        self.voice_profile_status.setWordWrap(True)
        self.voice_profile_status.setObjectName("mutedLabel")
        voice_layout.addWidget(self.voice_profile_status)
        voice_privacy_hint = QLabel(
            "First enrolment downloads an 84 MB speaker model. Voice samples stay in memory and are discarded; "
            "only your encrypted voiceprint is stored locally."
        )
        voice_privacy_hint.setWordWrap(True)
        voice_privacy_hint.setObjectName("mutedLabel")
        voice_layout.addWidget(voice_privacy_hint)
        enrollment_row = QHBoxLayout()
        self.enroll_voice_button = QPushButton("Learn my voice")
        self.enroll_voice_button.clicked.connect(self.start_voice_enrollment)
        self.clear_voice_button = QPushButton("Forget voice")
        self.clear_voice_button.clicked.connect(self.clear_voice_profile)
        enrollment_row.addWidget(self.enroll_voice_button)
        enrollment_row.addWidget(self.clear_voice_button)
        voice_layout.addLayout(enrollment_row)
        voice_row = QHBoxLayout()
        voice_row.addWidget(QLabel("Oblivion's voice"))
        self.voice_choice = QComboBox()
        self.installed_voices = available_speech_voices()
        for voice_id, voice_name in self.installed_voices:
            self.voice_choice.addItem(voice_name, voice_id)
        saved_voice = os.getenv("OBLIVION_TTS_VOICE", os.getenv("OBLIVION_SPEECH_VOICE", DEFAULT_VOICE))
        saved_index = self.voice_choice.findData(saved_voice)
        self.voice_choice.setCurrentIndex(saved_index if saved_index >= 0 else 0)
        voice_row.addWidget(self.voice_choice, 1)
        voice_row.addWidget(QLabel("Delivery"))
        self.voice_style = QComboBox()
        self.voice_style.addItem("Sultry", "sultry")
        self.voice_style.addItem("Measured", "measured")
        self.voice_style.addItem("Crisp", "crisp")
        self.voice_style.setCurrentIndex(max(0, self.voice_style.findData(os.getenv("OBLIVION_VOICE_STYLE", DEFAULT_VOICE_STYLE))))
        voice_row.addWidget(self.voice_style)
        self.save_voice_button = QPushButton("Save voice")
        self.save_voice_button.clicked.connect(self.save_voice_settings)
        voice_row.addWidget(self.save_voice_button)
        self.test_voice_button = QPushButton("Test voice")
        self.test_voice_button.clicked.connect(self.test_voice)
        voice_row.addWidget(self.test_voice_button)
        voice_layout.addLayout(voice_row)
        voice_hint = QLabel("Voice input, spoken replies and typed chat are independent. You can switch tabs without stopping any of them.")
        voice_hint.setWordWrap(True)
        voice_hint.setObjectName("mutedLabel")
        voice_layout.addWidget(voice_hint)
        voice_layout.addStretch(1)
        self.tabs.addTab(voice_tab, "Voice")

        self._build_settings_dialog()
        # Never open the microphone automatically on application startup.

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(1000)
        self.update_timer = QTimer(self)
        self.update_timer.timeout.connect(self.check_runtime_updates)
        self.update_timer.start(30 * 60 * 1000)
        self.maintenance_timer = QTimer(self)
        self.maintenance_timer.timeout.connect(self.check_self_maintenance)
        self.maintenance_timer.start(24 * 60 * 60 * 1000)
        QTimer.singleShot(8000, self.check_runtime_updates)
        QTimer.singleShot(120000, self.check_self_maintenance)
        self.resources.snapshot()
        self.toggle_observation()

    def check_self_maintenance(self):
        if (self._close_pending or not self.maintenance_manager
                or (self.maintenance_thread and self.maintenance_thread.isRunning())):
            return
        snapshot = self.resources.snapshot()
        busy = (
            self.chat_busy or self.voice_enabled or snapshot.game_like
            or snapshot.cpu_percent >= 65 or snapshot.ram_percent >= 85
            or (snapshot.gpu_util_percent is not None and snapshot.gpu_util_percent >= 75)
            or (self.analysis_thread and self.analysis_thread.isRunning())
            or (self.screen_commentary_thread and self.screen_commentary_thread.isRunning())
        )
        if busy:
            QTimer.singleShot(15 * 60 * 1000, self.check_self_maintenance)
            return
        self.maintenance_thread = MaintenanceThread(
            self.maintenance_manager, self.companion.assess_maintenance_candidates,
        )
        self.maintenance_thread.completed.connect(self.on_self_maintenance_completed)
        self.maintenance_thread.failed.connect(self.on_self_maintenance_failed)
        self.maintenance_thread.finished.connect(self.on_self_maintenance_finished)
        self.maintenance_thread.start()

    def on_self_maintenance_completed(self, report):
        removed = (
            len(report.stale_items_removed) + len(report.redundant_files_removed)
            + len(report.model_deleted_files)
        )
        logging.info(
            "Self-maintenance completed: scanned=%s stale_removed=%s duplicate_removed=%s model_reviewed=%s model_deleted=%s model_retained=%s orphan_candidates=%s warnings=%s",
            report.files_scanned, list(report.stale_items_removed),
            list(report.redundant_files_removed), list(report.model_reviewed_files),
            list(report.model_deleted_files), list(report.model_retained_files),
            list(report.orphan_candidates), list(report.warnings),
        )
        if removed:
            self.status.setText(
                f"Housekeeping complete. Removed {removed} obsolete or redundant files."
            )

    def on_self_maintenance_failed(self, message):
        logging.warning("Background self-maintenance failed: %s", message)

    def on_self_maintenance_finished(self):
        if self.maintenance_thread:
            self.maintenance_thread.deleteLater()
            self.maintenance_thread = None
        if self._close_pending:
            self.close()

    def check_runtime_updates(self):
        if self._close_pending or (self.update_thread and self.update_thread.isRunning()):
            return
        self.update_thread = RuntimeUpdateThread(self.update_manager)
        self.update_thread.completed.connect(self.on_runtime_update_staged)
        self.update_thread.failed.connect(self.on_runtime_update_failed)
        self.update_thread.finished.connect(self.on_runtime_update_finished)
        self.update_thread.start()

    def on_runtime_update_staged(self, version):
        self.status.setText(
            f"Oblivion update {version} downloaded. It will install automatically after you close her."
        )

    def on_runtime_update_failed(self, message):
        logging.warning("Background runtime update check failed: %s", message)

    def on_runtime_update_finished(self):
        if self.update_thread:
            self.update_thread.deleteLater()
            self.update_thread = None
        if self._close_pending:
            self.close()

    def _build_settings_dialog(self):
        self.settings_dialog = QDialog(self)
        self.settings_dialog.setWindowTitle("Oblivion settings")
        self.settings_dialog.setMinimumWidth(560)
        self.settings_dialog.resize(700, 850)
        outer_layout = QVBoxLayout(self.settings_dialog)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        settings_layout = QVBoxLayout(content)
        settings_layout.setContentsMargins(24, 22, 24, 22)
        settings_layout.setSpacing(18)
        scroll.setWidget(content)
        outer_layout.addWidget(scroll)

        identity_title = QLabel("IDENTITY")
        identity_title.setObjectName("sectionLabel")
        settings_layout.addWidget(identity_title)
        identity_form = QFormLayout()
        identity_form.setSpacing(10)
        self.name_input = QLineEdit(self.chat_config.user_name)
        self.name_input.setPlaceholderText("Name Oblivion should call you")
        self.name_input.setMaxLength(80)
        identity_form.addRow("Your name", self.name_input)
        settings_layout.addLayout(identity_form)
        self.save_name_button = QPushButton("Save name")
        self.save_name_button.clicked.connect(self.save_user_name)
        settings_layout.addWidget(self.save_name_button, alignment=Qt.AlignmentFlag.AlignRight)

        personality_title = QLabel("PERSONALITY")
        personality_title.setObjectName("sectionLabel")
        settings_layout.addWidget(personality_title)
        self.trait_sliders = {}
        trait_names = [("curiosity", "Curiosity"), ("initiative", "Initiative"),
                       ("warmth", "Warmth"), ("verbosity", "Expressiveness")]
        initial_traits = self.memory.traits() if self.memory else {
            "curiosity": 80, "initiative": 55, "warmth": 65, "verbosity": 45
        }
        for trait_key, trait_label in trait_names:
            row = QHBoxLayout()
            label = QLabel(trait_label)
            label.setMinimumWidth(112)
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, 100)
            slider.setValue(initial_traits[trait_key])
            value_label = QLabel(str(initial_traits[trait_key]))
            value_label.setObjectName("sliderValue")
            value_label.setMinimumWidth(32)
            slider.valueChanged.connect(
                lambda value, key=trait_key, value_text=value_label: self.update_trait(key, value, value_text)
            )
            row.addWidget(label)
            row.addWidget(slider, 1)
            row.addWidget(value_label)
            settings_layout.addLayout(row)
            self.trait_sliders[trait_key] = slider

        hint = QLabel("Personality changes take effect immediately and are stored locally.")
        hint.setObjectName("mutedLabel")
        hint.setWordWrap(True)
        settings_layout.addWidget(hint)

        provider_title = QLabel("CLOUD PROVIDER")
        provider_title.setObjectName("sectionLabel")
        settings_layout.addWidget(provider_title)
        provider_form = QFormLayout()
        self.cloud_endpoint_input = QLineEdit(os.getenv("OBLIVION_CLOUD_BASE_URL", "") or "https://api.openai.com/v1")
        self.cloud_model_input = QLineEdit(os.getenv("OBLIVION_CLOUD_MODEL", "") or "gpt-4.1-mini")
        self.cloud_key_input = QLineEdit(get_cloud_api_key())
        self.cloud_key_input.setEchoMode(QLineEdit.EchoMode.Password)
        provider_form.addRow("API endpoint", self.cloud_endpoint_input)
        provider_form.addRow("Model", self.cloud_model_input)
        provider_form.addRow("API key", self.cloud_key_input)
        settings_layout.addLayout(provider_form)
        self.save_provider_button = QPushButton("Save cloud provider")
        self.save_provider_button.clicked.connect(self.save_provider_settings)
        settings_layout.addWidget(self.save_provider_button, alignment=Qt.AlignmentFlag.AlignRight)

        memory_title = QLabel("MEMORY")
        memory_title.setObjectName("sectionLabel")
        settings_layout.addWidget(memory_title)
        memory_hint = QLabel("Inspect and edit Oblivion's durable knowledge, beliefs and identity. Changes are saved to encrypted local memory.")
        memory_hint.setWordWrap(True)
        memory_hint.setObjectName("mutedLabel")
        settings_layout.addWidget(memory_hint)
        self.memory_kind = QComboBox()
        self.memory_kind.addItem("Knowledge", "knowledge")
        self.memory_kind.addItem("Beliefs", "beliefs")
        self.memory_kind.addItem("Identity", "identity")
        self.memory_kind.currentIndexChanged.connect(self.refresh_memory_editor)
        settings_layout.addWidget(self.memory_kind)
        self.memory_list = QListWidget()
        self.memory_list.setMinimumHeight(130)
        self.memory_list.currentRowChanged.connect(self.load_selected_memory)
        settings_layout.addWidget(self.memory_list)
        self.memory_editor = QTextEdit()
        self.memory_editor.setMinimumHeight(180)
        self.memory_editor.setPlaceholderText("Select a memory entry to inspect or edit its JSON.")
        settings_layout.addWidget(self.memory_editor)
        memory_actions = QHBoxLayout()
        self.refresh_memory_button = QPushButton("Refresh")
        self.refresh_memory_button.clicked.connect(self.refresh_memory_editor)
        self.save_memory_button = QPushButton("Save changes")
        self.save_memory_button.clicked.connect(self.save_selected_memory)
        self.delete_memory_button = QPushButton("Delete entry")
        self.delete_memory_button.clicked.connect(self.delete_selected_memory)
        memory_actions.addWidget(self.refresh_memory_button)
        memory_actions.addStretch(1)
        memory_actions.addWidget(self.delete_memory_button)
        memory_actions.addWidget(self.save_memory_button)
        settings_layout.addLayout(memory_actions)
        self.memory_items = []
        self.refresh_memory_editor()

    def refresh_memory_editor(self, *_):
        if not hasattr(self, "memory_list"):
            return
        self.memory_list.clear()
        self.memory_editor.clear()
        self.memory_items = []
        if not self.memory:
            self.memory_list.addItem("Encrypted memory is unavailable.")
            return
        kind = self.memory_kind.currentData()
        if kind == "knowledge":
            self.memory_items = self.memory.learned_knowledge(limit=200, include_expired=True)
            labels = [f"[{item['category']}] {str(item['content'])[:90]}" for item in self.memory_items]
        elif kind == "beliefs":
            self.memory_items = self.memory.learned_beliefs(limit=200, include_expired=True)
            labels = [f"[{item['status']}] {item['subject']} · {item['relation']}" for item in self.memory_items]
        else:
            self.memory_items = [{"content": self.memory.get_identity(IDENTITY)}]
            labels = ["Oblivion's persistent identity"]
        self.memory_list.addItems(labels)
        self.delete_memory_button.setEnabled(kind != "identity")

    def load_selected_memory(self, row):
        if row < 0 or row >= len(self.memory_items):
            self.memory_editor.clear()
            return
        item = self.memory_items[row]
        kind = self.memory_kind.currentData()
        if kind == "knowledge":
            payload = {key: item.get(key) for key in ("id", "category", "content", "confidence", "source", "expires_at")}
        elif kind == "beliefs":
            payload = {key: item.get(key) for key in ("domain", "subject", "relation", "value", "confidence", "status", "source", "evidence", "expires_at")}
        else:
            payload = {"content": item["content"]}
        self.memory_editor.setPlainText(json.dumps(payload, ensure_ascii=False, indent=2))

    def save_selected_memory(self):
        if not self.memory:
            return
        row = self.memory_list.currentRow()
        if row < 0 or row >= len(self.memory_items):
            return
        try:
            payload = json.loads(self.memory_editor.toPlainText())
            kind = self.memory_kind.currentData()
            if kind == "knowledge":
                saved = self.memory.update_knowledge(
                    int(payload["id"]), str(payload["content"]), str(payload.get("category", "fact")),
                    float(payload.get("confidence", 0.7)), str(payload.get("source", "user-edited")),
                )
            elif kind == "beliefs":
                self.memory.remember_belief(
                    str(payload["domain"]), str(payload["subject"]), str(payload["relation"]),
                    str(payload["value"]), float(payload.get("confidence", 0.7)),
                    str(payload.get("evidence", "Edited in Settings")),
                    str(payload.get("source", "user-edited")),
                    str(payload.get("status", "observed")),
                    expires_in_days=payload.get("expires_in_days"),
                )
                saved = True
            else:
                saved = self.memory.revise_identity(
                    str(payload["content"]), "Edited by the user in Settings.",
                    "Explicit user edit in the memory editor.", author="user",
                )
            if not saved:
                raise ValueError("The selected memory entry could not be updated.")
            self.refresh_memory_editor()
            self.status.setText("Memory updated.")
        except Exception as exc:
            self.status.setText(f"Memory wasn't changed: {type(exc).__name__}: {exc}")

    def delete_selected_memory(self):
        if not self.memory:
            return
        row = self.memory_list.currentRow()
        if row < 0 or row >= len(self.memory_items):
            return
        item = self.memory_items[row]
        kind = self.memory_kind.currentData()
        if kind == "knowledge":
            deleted = self.memory.delete_knowledge(int(item["id"]))
        elif kind == "beliefs":
            deleted = self.memory.delete_belief(
                str(item["domain"]), str(item["subject"]), str(item["relation"])
            )
        else:
            return
        if deleted:
            self.refresh_memory_editor()
            self.status.setText("Memory entry deleted.")

    def open_settings(self):
        self.settings_dialog.show()
        self.settings_dialog.raise_()
        self.settings_dialog.activateWindow()

    def save_provider_settings(self):
        endpoint = self.cloud_endpoint_input.text().strip().rstrip("/")
        model = self.cloud_model_input.text().strip()
        api_key = self.cloud_key_input.text().strip()
        if endpoint and not endpoint.startswith(("https://", "http://")):
            self.status.setText("Cloud endpoint must be an HTTP(S) URL.")
            return
        env_path = Path.cwd() / ".env"
        try:
            if not env_path.exists():
                env_path.touch()
            set_key(str(env_path), "OBLIVION_CLOUD_BASE_URL", endpoint)
            set_key(str(env_path), "OBLIVION_CLOUD_MODEL", model)
            set_key(str(env_path), "OBLIVION_CHAT_CLOUD_MODEL", model)
            set_key(str(env_path), "OBLIVION_CLOUD_API_KEY", "")
            keyring.set_password("OblivionAI", "cloud-api-key", api_key)
            os.environ["OBLIVION_CLOUD_BASE_URL"] = endpoint
            os.environ["OBLIVION_CLOUD_MODEL"] = model
            os.environ["OBLIVION_CHAT_CLOUD_MODEL"] = model
            os.environ.pop("OBLIVION_CLOUD_API_KEY", None)
            self.config = ProviderConfig.from_environment()
            self.router.config = self.config
            self.chat_config = ChatConfig.from_environment()
            if self.companion:
                self.companion.config = self.chat_config
            self.status.setText("Cloud provider saved locally. " +
                                ("Remote inference is ready." if self.chat_config.cloud_ready
                                 else "Add an endpoint, model and API key to enable cloud routing."))
        except Exception as exc:
            self.status.setText(f"Couldn't save cloud settings: {type(exc).__name__}: {exc}")

    def start_research(self):
        query = self.research_input.text().strip()
        if not query or not self.companion or self.chat_busy or (self.research_thread and self.research_thread.isRunning()):
            return
        snapshot = self.resources.snapshot()
        decision = self.resources.decide(snapshot, cloud_available=self.chat_config.cloud_ready,
                                         normal_interval=self.normal_interval, game_interval=self.game_interval,
                                         base_cooldown=self.base_cooldown)
        route = decision.mode
        if route in {"paused", "defer"}:
            if self.chat_config.cloud_ready:
                route = "cloud"
            else:
                self.status.setText("Research is waiting for system headroom. Configure cloud inference to offload it.")
                return
        if route == "local" and not self.chat_config.local_ready:
            route = "cloud" if self.chat_config.cloud_ready else "local"
        self.research_input.clear()
        self.research_button.setEnabled(False)
        self.status.setText(f"Researching with {route.upper()} inference…")
        self.research_thread = ResearchThread(self.companion, query, route)
        self.research_thread.completed.connect(self.on_research_completed)
        self.research_thread.failed.connect(self.on_research_failed)
        self.research_thread.finished.connect(self.on_research_finished)
        self.research_thread.start()

    def queue_background_research(self, query):
        if query and query not in self.background_research_queue:
            self.background_research_queue.append(query)
        self._start_background_research()

    def _start_background_research(self):
        if not self.background_research_queue or self.chat_busy:
            return
        if self.research_thread and self.research_thread.isRunning():
            return
        if time.monotonic() - self.last_background_research < 600.0:
            return
        query = self.background_research_queue[0]
        self.research_input.setText(query)
        self.start_research()
        if self.research_thread and self.research_thread.isRunning():
            self.background_research_queue.pop(0)
            self.last_background_research = time.monotonic()

    def on_research_completed(self, result):
        self.chat_output.append(f"<b>Oblivion's research:</b> {self._html(result)}")

    def on_research_failed(self, message):
        self.status.setText(f"Research failed: {message}")

    def on_research_finished(self):
        if self.research_thread:
            self.research_thread.deleteLater()
            self.research_thread = None
        self.research_button.setEnabled(True)
        if self._close_pending:
            self.close()

    def _apply_self_tuning(self):
        if not self.self_tuner:
            return
        settings = self.self_tuner.settings()
        self.normal_interval = settings["normal_interval"]
        self.game_interval = settings["game_interval"]
        self.base_cooldown = settings["analysis_cooldown"]

    def apply_self_tuning(self, key, value, reason, evidence, baseline_score):
        """Apply one bounded runtime experiment without restarting Oblivion."""
        if not self.self_tuner:
            return False
        change = self.self_tuner.propose(key, value, reason, evidence, baseline_score)
        self._apply_self_tuning()
        self.status.setText(
            f"Testing {change.key}: {change.previous:g} to {change.current:g}. "
            "I'll keep it only if measured performance improves."
        )
        return True

    def record_self_tuning_result(self, score):
        if not self.self_tuner:
            return None
        result = self.self_tuner.record_trial_sample(score)
        self._apply_self_tuning()
        if result is True:
            self.status.setText("Self-optimization retained: the measured result improved.")
        elif result is False:
            self.status.setText("Self-optimization rolled back: no meaningful improvement.")
        return result

    def update_trait(self, key, value, label):
        label.setText(str(value))
        if self.memory:
            self.memory.set_setting(f"trait_{key}", value)
        # Companion reads these values for every response: no restart or save button needed.

    def queue_learning(self, source, content):
        if not self.companion or not content.strip():
            return
        if source == "screen_observation":
            now = time.monotonic()
            if now - self.last_screen_learning < 120.0:
                if self.learning_queue and self.learning_queue[-1][0] == source:
                    self.learning_queue[-1] = (source, content)
                return
            self.last_screen_learning = now
        self.learning_queue.append((source, content))
        self._start_next_learning()

    def _start_next_learning(self):
        if self.learning_thread and self.learning_thread.isRunning():
            return
        if (self.analysis_thread and self.analysis_thread.isRunning()) or (self.research_thread and self.research_thread.isRunning()):
            return
        if not self.learning_queue or not self.companion:
            return
        snapshot = self.resources.snapshot()
        decision = self.resources.decide(snapshot, cloud_available=self.chat_config.cloud_ready,
                                         normal_interval=self.normal_interval, game_interval=self.game_interval,
                                         base_cooldown=self.base_cooldown)
        if decision.mode in {"paused", "defer"}:
            self.status.setText(f"Background learning waiting for system headroom: {decision.reason}")
            return
        route = decision.mode
        if route == "local" and not self.chat_config.local_ready:
            route = "cloud" if self.chat_config.cloud_ready else "defer"
        if route == "defer":
            return
        source, content = self.learning_queue.pop(0)
        self.learning_thread = LearningThread(self.companion, source, content, route)
        self.learning_thread.completed.connect(self.on_learning_completed)
        self.learning_thread.research_requested.connect(self.queue_background_research)
        self.learning_thread.failed.connect(self.on_learning_failed)
        self.learning_thread.finished.connect(self.on_learning_finished)
        self.learning_thread.start()

    def on_learning_completed(self, count):
        if count:
            self.status.setText(f"Learning complete. Consolidated {count} reusable item(s) into long-term memory.")

    def on_learning_failed(self, message):
        self.status.setText(f"Background learning deferred: {message}")

    def on_learning_finished(self):
        if self.learning_thread:
            self.learning_thread.deleteLater()
            self.learning_thread = None
        if self._close_pending:
            self.learning_queue.clear()
            self.close()
            return
        QTimer.singleShot(5000, self._start_next_learning)

    def _update_speech_button(self):
        self.speech_button.setText("Spoken replies: On" if self.speech_enabled else "Spoken replies: Off")
        self.speech_button.setToolTip(
            "Disable Oblivion's spoken replies" if self.speech_enabled
            else "Enable Oblivion's spoken replies"
        )

    def toggle_speech_output(self, enabled):
        self.speech_enabled = bool(enabled)
        self._update_speech_button()
        env_path = Path.cwd() / ".env"
        try:
            if not env_path.exists():
                env_path.touch()
            set_key(str(env_path), "OBLIVION_SPEECH_ENABLED", "true" if enabled else "false")
            os.environ["OBLIVION_SPEECH_ENABLED"] = "true" if enabled else "false"
        except Exception as exc:
            self.status.setText(f"Couldn't save voice preference: {type(exc).__name__}: {exc}")
        if not enabled:
            self.speech_queue.clear()
            if self.speech_thread and self.speech_thread.isRunning():
                self.speech_thread.stop()
        else:
            self._start_next_speech()
            self.status.setText("Oblivion's spoken replies are on.")

    def on_voice_mode_button_toggled(self, enabled):
        if self.voice_toggle.isChecked() != bool(enabled):
            self.voice_toggle.setChecked(bool(enabled))

    def toggle_voice(self, enabled):
        enabled = bool(enabled)
        if enabled and not self.voice_profile:
            self.status.setText("Teach me your voice first. Use 'Learn my voice' in the Voice tab.")
            self.voice_toggle.blockSignals(True)
            self.voice_toggle.setChecked(False)
            self.voice_toggle.blockSignals(False)
            self.voice_mode_button.blockSignals(True)
            self.voice_mode_button.setChecked(False)
            self.voice_mode_button.setText("Start voice")
            self.voice_mode_button.blockSignals(False)
            self.voice_enabled = False
            return
        self.voice_enabled = enabled
        self.voice_mode_button.blockSignals(True)
        self.voice_mode_button.setChecked(enabled)
        self.voice_mode_button.setText("Voice on · Stop" if enabled else "Start voice")
        self.voice_mode_button.blockSignals(False)
        if enabled:
            self.voice_followup_until = float("inf")
            if self.speech_enabled:
                warm_voice_engine()
            self.voice_listener = VoiceListener(speaker_profile=self.voice_profile)
            self.voice_listener.transcript.connect(self.on_voice_transcript)
            self.voice_listener.speaker_rejected.connect(self.on_unrecognised_speaker)
            self.voice_listener.status.connect(self.status.setText)
            self.voice_listener.failed.connect(self.on_voice_error)
            self.voice_listener.finished.connect(self.on_voice_listener_finished)
            self.voice_listener.start()
            self.status.setText("Live voice is on. I'm listening for your voice.")
        else:
            if self.voice_listener and self.voice_listener.isRunning():
                self.voice_listener.stop()
                self.status.setText("Stopping live voice…")
            else:
                self.status.setText("Live voice is off.")

    def on_unrecognised_speaker(self, score):
        self.status.setText("Voice not recognised. I ignored that speech.")

    def start_voice_enrollment(self):
        if not self.memory:
            self.status.setText("Encrypted memory is unavailable; I can't securely store a voice profile.")
            return
        if self.voice_listener and self.voice_listener.isRunning():
            self.pending_voice_enrollment = True
            self.voice_enabled = False
            self.voice_toggle.blockSignals(True)
            self.voice_toggle.setChecked(False)
            self.voice_toggle.blockSignals(False)
            self.voice_mode_button.blockSignals(True)
            self.voice_mode_button.setChecked(False)
            self.voice_mode_button.setText("Start voice")
            self.voice_mode_button.blockSignals(False)
            self.voice_listener.stop()
            self.status.setText("Stopping live voice before enrolment…")
            return
        self.voice_enrollment_active = True
        self.voice_enrollment_samples = []
        self.voice_enabled = False
        self.status.setText("Say five different natural sentences. I'll learn only your voice.")
        self.voice_profile_status.setText("Enrolling: 0 of 5 samples. Speak naturally for 2–4 seconds each.")
        self.voice_listener = VoiceListener(enrollment_mode=True)
        self.voice_listener.speaker_sample.connect(self.on_voice_enrollment_sample)
        self.voice_listener.status.connect(self.status.setText)
        self.voice_listener.failed.connect(self.on_voice_error)
        self.voice_listener.finished.connect(self.on_voice_listener_finished)
        self.voice_listener.start()

    def on_voice_enrollment_sample(self, embedding):
        if not self.voice_enrollment_active:
            return
        self.voice_enrollment_samples.append(embedding)
        count = len(self.voice_enrollment_samples)
        self.voice_profile_status.setText(f"Enrolling: {count} of 5 voice samples captured.")
        if count < 5:
            self.status.setText(f"Good. Give me another natural sentence ({count}/5).")
            return
        try:
            self.voice_profile = SpeakerVerifier.build_profile(self.voice_enrollment_samples)
            self.memory.set_secure_setting(
                "speaker_profile", json.dumps(self.voice_profile, separators=(",", ":"))
            )
            self.voice_enrollment_active = False
            self.voice_profile_status.setText("Your voice is enrolled. Other voices will be ignored.")
            self.status.setText("Voice profile saved securely. Live voice is ready.")
            if self.voice_listener and self.voice_listener.isRunning():
                self.voice_listener.stop()
        except Exception as exc:
            self.voice_enrollment_active = False
            self.voice_profile_status.setText("Voice enrolment failed. No profile was saved.")
            self.status.setText(f"Voice enrolment failed: {type(exc).__name__}: {exc}")
            if self.voice_listener and self.voice_listener.isRunning():
                self.voice_listener.stop()

    def clear_voice_profile(self):
        if self.voice_enabled:
            self.voice_toggle.setChecked(False)
        if self.voice_listener and self.voice_listener.isRunning():
            self.voice_enrollment_active = False
            self.pending_voice_enrollment = False
            self.voice_enrollment_samples.clear()
            self.voice_listener.stop()
        if self.memory:
            self.memory.delete_secure_setting("speaker_profile")
        self.voice_profile = None
        self.voice_profile_status.setText("Your voice isn't enrolled.")
        self.status.setText("Your stored voice profile has been deleted.")

    def on_voice_transcript(self, message):
        if not self.voice_enabled:
            return
        import re
        spoken = message.strip()
        wake = re.match(r"^(?:hey\s+)?oblivion[,.!?;:]?\s*", spoken, flags=re.IGNORECASE)
        if wake:
            spoken = spoken[wake.end():].strip()
        if not spoken:
            return
        if self.speech_thread and self.speech_thread.isRunning():
            if self._is_current_speech_echo(spoken):
                return
            # A different recognised voice utterance is a barge-in: stop playback immediately.
            self.speech_queue.clear()
            self.speech_thread.stop()
        if self.chat_busy and self.chat_thread and self.chat_thread.isRunning():
            self.chat_queue.clear()
            if self.chat_stream_started:
                self.chat_output.insertPlainText(" [interrupted]")
            self.chat_thread.cancel()
        draft = self.chat_input.text()
        self.chat_input.setText(spoken)
        self.send_message()
        if draft:
            self.chat_input.setText(draft)

    def _is_current_speech_echo(self, text):
        current = " ".join(self.current_speech_text.casefold().split())
        candidate = " ".join(text.casefold().split())
        if not current or not candidate:
            return False
        ratio = difflib.SequenceMatcher(None, candidate, current).ratio()
        candidate_words = set(candidate.split())
        current_words = set(current.split())
        overlap = len(candidate_words & current_words) / max(1, len(candidate_words))
        return ratio >= 0.48 or (len(candidate_words) >= 3 and overlap >= 0.65)

    def on_voice_error(self, message):
        logging.error("Voice subsystem error: %s", message)
        self.status.setText(message)
        self.chat_output.append(f"<b>Voice:</b> {self._html(message)}")

    def on_voice_listener_finished(self):
        if self.voice_listener:
            self.voice_listener.deleteLater()
            self.voice_listener = None
        self.voice_toggle.setEnabled(True)
        if self.voice_enabled:
            self.voice_enabled = False
            self.voice_toggle.setChecked(False)
        if self.voice_enrollment_active:
            self.voice_enrollment_active = False
            if len(self.voice_enrollment_samples) < 5:
                self.voice_profile_status.setText("Voice enrolment stopped before five samples were captured.")
        if self.pending_voice_enrollment and not self._close_pending:
            self.pending_voice_enrollment = False
            QTimer.singleShot(250, self.start_voice_enrollment)
            return
        if self._close_pending:
            self.close()

    def queue_speech(self, text):
        if not self.speech_enabled or not (text or "").strip():
            return
        self.speech_queue.append(text.strip())
        self._start_next_speech()

    def _start_next_speech(self):
        if not self.speech_enabled or not self.speech_queue:
            return
        if self.speech_thread and self.speech_thread.isRunning():
            return
        text = self.speech_queue.pop(0)
        self.current_speech_text = text
        self.speech_thread = SpeechOutputThread(
            text, self.voice_choice.currentData() or DEFAULT_VOICE,
            self.selected_voice_speed(),
        )
        self.speech_thread.finished.connect(self.on_speech_finished)
        self.speech_thread.failed.connect(self.on_voice_error)
        self.speech_thread.status.connect(self.status.setText)
        self.speech_thread.start()

    def on_speech_finished(self):
        if self.speech_thread:
            self.speech_thread.deleteLater()
            self.speech_thread = None
        self.current_speech_text = ""
        if self.speech_enabled and self.speech_queue:
            self._start_next_speech()
        elif self.voice_enabled and self.voice_listener and self.voice_listener.isRunning():
            self.voice_followup_until = time.monotonic() + 15.0
            self.voice_listener.resume()
        if self._close_pending:
            self.close()

    def selected_voice_speed(self):
        return voice_speed(self.voice_style.currentData() or "sultry")

    def save_voice_settings(self):
        env_path = Path.cwd() / ".env"
        try:
            if not env_path.exists():
                env_path.touch()
            set_key(str(env_path), "OBLIVION_TTS_VOICE", self.voice_choice.currentData() or DEFAULT_VOICE)
            set_key(str(env_path), "OBLIVION_VOICE_STYLE", self.voice_style.currentData() or "sultry")
            self.status.setText(f"Voice saved: {self.voice_choice.currentText()} ({self.voice_style.currentText()} delivery).")
        except Exception as exc:
            self.status.setText(f"Couldn't save voice settings: {type(exc).__name__}: {exc}")

    def test_voice(self):
        if not self.speech_enabled:
            self.status.setText("Turn Oblivion's voice on before testing it.")
            return
        if self.speech_thread and self.speech_thread.isRunning():
            return
        self.current_speech_text = "Good evening. I'm listening. What would you like to explore?"
        self.speech_thread = SpeechOutputThread(
            self.current_speech_text,
            self.voice_choice.currentData() or DEFAULT_VOICE,
            self.selected_voice_speed(),
        )
        self.speech_thread.finished.connect(self.on_speech_finished)
        self.speech_thread.failed.connect(self.on_voice_error)
        self.speech_thread.status.connect(self.status.setText)
        self.speech_thread.start()

    def save_user_name(self):
        name = self.name_input.text().strip()
        env_path = Path.cwd() / ".env"
        try:
            if not env_path.exists():
                env_path.touch()
            set_key(str(env_path), "OBLIVION_USER_NAME", name)
            self.chat_config = ChatConfig.from_environment()
            if self.companion:
                self.companion.config = self.chat_config
            self.status.setText(f"Name saved. I'll call you {name}." if name else "Name cleared. I won't assume one.")
        except Exception as exc:
            self.status.setText(f"Couldn't save your name: {type(exc).__name__}: {exc}")

    def send_message(self):
        message = self.chat_input.text().strip()
        if not message:
            return
        if not self.companion:
            self.chat_output.append(f"<b>Oblivion:</b> {self._html(self.memory_error)}")
            return
        self.chat_input.clear()
        speaker_name = self.chat_config.user_name or "You"
        self.chat_output.append(f"<b>{self._html(speaker_name)}:</b> {self._html(message)}")
        self.chat_queue.append(message)
        # Screen capture continues while I finish the current request; chat is queued independently.
        self._start_next_chat()

    def _start_next_chat(self):
        if self.chat_busy or self.pending_message is not None or not self.chat_queue or self._close_pending:
            return
        message = self.chat_queue.pop(0)
        self._start_chat(message)

    def _start_chat(self, message):
        snapshot = self.resources.snapshot()
        decision = self.resources.decide(snapshot, cloud_available=self.chat_config.cloud_ready,
                                         normal_interval=self.normal_interval, game_interval=self.game_interval,
                                         base_cooldown=self.base_cooldown)
        if decision.mode in {"paused", "defer"}:
            if self.chat_config.cloud_ready:
                route = "cloud"
            else:
                self.status.setText("Your message is queued. I'm waiting for system headroom or cloud configuration.")
                self.pending_message = message
                self.send_button.setEnabled(False)
                return
        else:
            route = decision.mode if decision.mode in {"local", "cloud"} else (
                "local" if self.chat_config.local_ready else ("cloud" if self.chat_config.cloud_ready else "local")
            )
        self.chat_busy = True
        self.send_button.setEnabled(True)
        self.chat_input.setEnabled(True)
        self.status.setText(f"Thinking ({route.upper()})…")
        self.chat_stream_started = False
        self.chat_stream_text = ""
        self.stream_speech_buffer = ""
        self.chat_thread = ChatThread(self.companion, message, route)
        self.chat_thread.delta.connect(self.on_chat_delta)
        self.chat_thread.completed.connect(self.on_chat_response)
        self.chat_thread.failed.connect(self.on_chat_error)
        self.chat_thread.finished.connect(self.on_chat_finished)
        self.chat_thread.start()

    def on_chat_delta(self, token):
        if not token:
            return
        if not self.chat_stream_started:
            self.chat_output.append("<b>Oblivion:</b>")
            self.chat_stream_started = True
        self.chat_output.insertPlainText(token)
        self.chat_stream_text += token
        if self.speech_enabled:
            self.stream_speech_buffer += token
            while True:
                match = re.search(r"(?<=[.!?])(?:\s+|$)", self.stream_speech_buffer)
                if not match:
                    break
                sentence = self.stream_speech_buffer[:match.end()].strip()
                self.stream_speech_buffer = self.stream_speech_buffer[match.end():].lstrip()
                if sentence:
                    self.queue_speech(sentence)

    def on_chat_response(self, route, answer):
        if not self.chat_stream_started:
            self.chat_output.append(f"<b>Oblivion:</b> {self._html(answer)}")
        self.show_notification(answer)
        self.queue_learning("conversation", "\n".join(
            f"{turn['role']}: {turn['content']}" for turn in self.memory.recent_turns(2)
        ))
        self.status.setText(f"Here. Last response used {route.upper()} inference.")
        if self.speech_enabled:
            if self.chat_stream_started:
                if self.stream_speech_buffer.strip():
                    self.queue_speech(self.stream_speech_buffer.strip())
                self.stream_speech_buffer = ""
            else:
                self.queue_speech(answer)

    def show_notification(self, message):
        text = " ".join((message or "").split())
        if not text:
            return
        if self.notification_toast is None:
            self.notification_toast = NotificationToast()
        self.notification_toast.notify(text)

    def on_chat_error(self, message):
        detail = str(message)
        lowered = detail.casefold()
        if "readtimeout" in lowered or "timed out" in lowered:
            friendly = "That took longer than the local model allowed. I've kept the conversation; try again once the model has finished loading."
        elif "empty response" in lowered or "without a user-facing message" in lowered:
            friendly = "The model finished without producing a reply. The request wasn't added to memory; please try once more."
        else:
            friendly = f"I couldn't complete that request. {detail}"
        self.chat_output.append(f"<b>Oblivion:</b> {self._html(friendly)}")
        self.status.setText("Chat request failed. Existing memory remains intact.")

    def on_chat_finished(self):
        self.chat_busy = False
        self.send_button.setEnabled(True)
        self.chat_input.setEnabled(True)
        self.chat_input.setFocus()
        if self.chat_thread:
            self.chat_thread.deleteLater()
            self.chat_thread = None
        self.chat_stream_started = False
        self.chat_stream_text = ""
        self.stream_speech_buffer = ""
        if self.voice_enabled and self.voice_listener and self.voice_listener.isRunning() and not (self.speech_thread and self.speech_thread.isRunning()):
            self.voice_listener.resume()
        if self._close_pending:
            self.close()
            return
        if self.chat_queue:
            self._start_next_chat()
        self._start_next_learning()

    def on_observation_permission_changed(self, enabled):
        if self.memory:
            self.memory.set_setting("screen_observation_enabled", "true" if enabled else "false")
        if not enabled and self.observing:
            self.observing = False
            self._stop_frame_sampler()
            self.start_button.setText("Start observing")
            self.status.setText("Screen observation disabled. No new captures will be taken.")

    def on_activity_permission_changed(self, enabled):
        if self.memory:
            self.memory.set_setting("application_activity_enabled", "true" if enabled else "false")
        if not enabled:
            self.pending_activity_events.clear()

    def _collect_application_activity(self, snapshot):
        if not self.memory or not self.companion or not self.activity_toggle.isChecked():
            return
        now = time.monotonic()
        signature = (snapshot.foreground_process, snapshot.foreground_title[:180])
        if signature != self.last_foreground_signature:
            self.pending_activity_events.append(
                f"Foreground application/window: {signature[0]} | {signature[1]}"
            )
            self.last_foreground_signature = signature
        if now - self.last_process_scan >= 5.0:
            self.pending_activity_events.extend(self.resources.activity_events())
            self.last_process_scan = now
        if self.pending_activity_events and now - self.last_activity_learning >= 30.0:
            content = "\n".join(self.pending_activity_events[-40:])
            self.pending_activity_events.clear()
            self.last_activity_learning = now
            self.memory.remember_experience("application_activity", content)
            self.queue_learning("application_activity", content)

    def toggle_observation(self):
        if not self.observing and not self.observe_toggle.isChecked():
            self.status.setText("Enable the screen-observation checkbox first.")
            return
        self.observing = not self.observing
        self.start_button.setText("Pause observation" if self.observing else "Start observing")
        self.status.setText("Observing at 30 FPS; visual summaries are produced from 2.5-second windows." if self.observing
                            else "Paused. No new screen captures or model requests will start.")
        if self.observing:
            self.last_analysis = 0.0
            self.pending_frame_batch = None
            self._start_frame_sampler()
        else:
            self._stop_frame_sampler()


    def _start_frame_sampler(self):
        if self.frame_sampler and self.frame_sampler.isRunning():
            return
        self.frame_sampler = FrameSamplerThread(self.capture, self.self_tuner)
        self.frame_sampler.batch_ready.connect(self.on_frame_batch)
        self.frame_sampler.failed.connect(lambda message: self.status.setText(f"Frame capture error: {message}"))
        self.frame_sampler.finished.connect(self.on_frame_sampler_finished)
        self.frame_sampler.start()

    def _stop_frame_sampler(self):
        if self.frame_sampler and self.frame_sampler.isRunning():
            self.frame_sampler.stop()

    def on_frame_sampler_finished(self):
        if self.frame_sampler:
            self.frame_sampler.deleteLater()
            self.frame_sampler = None
        if self._close_pending:
            self.close()
        elif self.observing and self.observe_toggle.isChecked():
            QTimer.singleShot(1000, self._restart_frame_sampler_if_needed)

    def _restart_frame_sampler_if_needed(self):
        if self.observing and self.observe_toggle.isChecked() and not self._close_pending:
            self._start_frame_sampler()

    def on_frame_batch(self, image):
        # Keep only the newest complete 2.5-second window; never build an
        # unbounded queue when vision inference takes longer than capture.
        self.pending_frame_batch = image

    def refresh(self):
        snapshot = self.resources.snapshot()
        if self.learning_queue and not self.chat_busy and not (self.analysis_thread and self.analysis_thread.isRunning()):
            self._start_next_learning()
        self._start_background_research()
        self.metrics.setText(f"CPU {snapshot.cpu_percent:4.0f}%   RAM {snapshot.ram_percent:4.0f}% "
                             f"({snapshot.ram_available_gb:.1f} GB available)\n"
                             f"GPU {self._fmt(snapshot.gpu_util_percent)}   VRAM {self._fmt(snapshot.gpu_memory_percent)}")
        title = snapshot.foreground_title[:90]
        self.foreground.setText(f"Foreground: {snapshot.foreground_process}"
                                + (f" | {title}" if title else "")
                                + (" | GAME/FULLSCREEN" if snapshot.game_like else ""))
        self._collect_application_activity(snapshot)
        if (self.pending_message is not None and not self.chat_busy
                and not (self.analysis_thread and self.analysis_thread.isRunning())
                and not (self.screen_commentary_thread and self.screen_commentary_thread.isRunning())
                and not (self.research_thread and self.research_thread.isRunning())):
            message, self.pending_message = self.pending_message, None
            self._start_chat(message)
        if (not self.observing
                or (self.analysis_thread and self.analysis_thread.isRunning())
                or (self.screen_commentary_thread and self.screen_commentary_thread.isRunning())
                or (self.research_thread and self.research_thread.isRunning())):
            return
        if time.monotonic() < self.analysis_retry_after:
            return
        decision = self.resources.decide(snapshot, cloud_available=self.config.cloud_available,
                                         normal_interval=self.normal_interval, game_interval=self.game_interval,
                                         base_cooldown=self.base_cooldown)
        if decision.mode in {"paused", "defer"}:
            self.status.setText(f"Observation waiting: {decision.reason}")
            return
        mode = decision.mode
        if mode == "local" and not self.config.local_available:
            mode = "cloud" if self.config.cloud_available else "local"
        if mode == "local" and not self.config.local_available:
            self.status.setText("Monitoring is active, but the embedded local vision model is unavailable.")
            return
        now = time.monotonic()
        if now - self.last_analysis < decision.analysis_cooldown:
            return
        self.status.setText(f"Observing with {mode.upper()}: {decision.reason}")
        self.last_analysis = now
        foreground_context = (
            f"Process: {snapshot.foreground_process or 'unknown'}; "
            f"window title: {snapshot.foreground_title or 'unknown'}; "
            f"game-like/fullscreen: {snapshot.game_like}"
        )
        if self.recent_screen_mentions:
            foreground_context += (
                "; previously mentioned entities/events (do not repeat the same instance; "
                "do mention a newly appearing distinct instance): "
                + " | ".join(self.recent_screen_mentions[-12:])
            )
        if self.pending_frame_batch is None:
            return
        image, self.pending_frame_batch = self.pending_frame_batch, None
        self.analysis_thread = AnalysisThread(self.router, image, mode, foreground_context)
        self.analysis_thread.completed.connect(self.on_analysis)
        self.analysis_thread.failed.connect(self.on_analysis_error)
        self.analysis_thread.finished.connect(self.on_analysis_finished)
        self.analysis_thread.start()

    def on_analysis(self, mode, result):
        self.analysis_retry_after = 0.0
        self.analysis_failure_count = 0
        self.last_analysis_error = ""
        self.output.append(f"[{time.strftime('%H:%M:%S')}] [{mode.upper()}] {self._html(result)}")
        # Vision output is evidence, not dialogue. Let the chat model turn a
        # meaningful observation into a natural remark grounded in the screen.
        snapshot = self.resources.snapshot()
        foreground_context = (
            f"Foreground application: {snapshot.foreground_process or 'unknown'}; "
            f"window: {snapshot.foreground_title or 'unknown'}; "
            f"game-like/fullscreen: {snapshot.game_like}"
        )
        if self.recent_screen_mentions:
            foreground_context += (
                "; already mentioned to the user (avoid repeating the same unchanged instance, "
                "but report distinct new instances): "
                + " | ".join(self.recent_screen_mentions[-12:])
            )
        visual = result.strip()
        marker = "[NOTICE]"
        for candidate in ("[URGENT]", "[DISCOVERY]", "[CHAT]", "[NOTICE]"):
            if visual.startswith(candidate):
                marker = candidate
                visual = visual[len(candidate):].strip()
                break
        if visual.startswith("[SKIP]"):
            visual = ""
        observation = f"{foreground_context}\\nPriority: {marker}\\nVisual evidence: {visual}"
        normalized = " ".join(f"{marker} {visual}".lower().split())
        if (visual and marker in {"[URGENT]", "[DISCOVERY]", "[CHAT]"}
                and normalized != self.last_screen_commentary_text
                and not (self.screen_commentary_thread and self.screen_commentary_thread.isRunning())):
            self.last_screen_commentary_text = normalized
            self.screen_commentary_thread = ScreenCommentaryThread(self.companion, observation, mode)
            self.screen_commentary_thread.completed.connect(self.on_screen_commentary)
            self.screen_commentary_thread.failed.connect(self.on_screen_commentary_error)
            self.screen_commentary_thread.finished.connect(self.on_screen_commentary_finished)
            self.screen_commentary_thread.start()
        if self.memory:
            self.memory.remember_experience("screen_observation", result)
            self.queue_learning("screen_observation", result)

    def on_screen_commentary(self, route, answer):
        # Direct conversation takes priority over unsolicited screen remarks.
        # Screen remarks are independent of typed/voice chat and may arrive during either.
        # Screen-initiated remarks are experiences, not fabricated chat turns.
        # Companion.respond already records useful commentary as an experience.
        text = (answer or "").strip()
        if not text or text == "[SKIP]":
            return
        self.recent_screen_mentions.append(" ".join(text.split())[:220])
        self.recent_screen_mentions = self.recent_screen_mentions[-12:]
        # This is a message the user actually received in chat. Preserve it in
        # conversation history so follow-up corrections have the statement they refer to.
        if self.memory:
            self.memory.remember_turn("assistant", text)
        try:
            self.chat_output.append(f"<b>Oblivion:</b> {self._html(text)}")
            self.show_notification(text)
            if self.speech_enabled:
                self.queue_speech(text)
        except Exception as exc:
            # An optional observation must never take down the desktop companion.
            message = f"Screen commentary could not be displayed or spoken: {type(exc).__name__}: {exc}"
            try:
                self.status.setText(message)
            except Exception:
                pass

    def on_screen_commentary_error(self, message):
        self.status.setText(f"Screen commentary deferred: {message}")

    def on_screen_commentary_finished(self):
        if self.screen_commentary_thread:
            self.screen_commentary_thread.deleteLater()
            self.screen_commentary_thread = None
        if (self.pending_message is not None and not self.chat_busy and not self._close_pending
                and not (self.analysis_thread and self.analysis_thread.isRunning())):
            message, self.pending_message = self.pending_message, None
            self._start_chat(message)

    def on_analysis_error(self, message):
        if message != self.last_analysis_error:
            self.output.append(f"[{time.strftime('%H:%M:%S')}] [ERROR] {self._html(message)}")
        self.last_analysis_error = message
        self.analysis_failure_count += 1
        delay = min(120.0, 30.0 * (2 ** min(self.analysis_failure_count - 1, 2)))
        self.analysis_retry_after = time.monotonic() + delay
        self.status.setText(f"Screen analysis paused for {int(delay)} seconds after a model timeout. Chat remains available.")

    def on_analysis_finished(self):
        if self.analysis_thread:
            self.analysis_thread.deleteLater()
            self.analysis_thread = None
        if self._close_pending:
            self.close()
            return
        self._start_next_learning()

    @staticmethod
    def _html(value):
        return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")

    @staticmethod
    def _fmt(value):
        return "n/a" if value is None else f"{value:.0f}%"

    def closeEvent(self, event):
        self.observing = False
        if hasattr(self, "maintenance_timer"):
            self.maintenance_timer.stop()
        if hasattr(self, "update_timer"):
            self.update_timer.stop()
        self._stop_frame_sampler()
        self.voice_enabled = False
        if self.speech_thread and self.speech_thread.isRunning():
            self.speech_thread.stop()
        if self.voice_listener and self.voice_listener.isRunning():
            self.voice_listener.stop()
        active = [thread for thread in (self.chat_thread, self.analysis_thread, self.screen_commentary_thread, self.frame_sampler, self.voice_listener, self.speech_thread, self.learning_thread, self.research_thread, self.update_thread, self.maintenance_thread) if thread and thread.isRunning()]
        if active:
            self._close_pending = True
            self.status.setText("Finishing active requests before closing…")
            event.ignore()
            return
        if self.update_manager.pending_dir.is_dir():
            self.update_manager.schedule_activation_after_exit(os.getpid())
        self.local_runtime.close()
        event.accept()


def _install_crash_logging() -> Path:
    root = Path(os.getenv("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    log_path = root / "Oblivion" / "logs" / "oblivion-crash.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=str(log_path),
        level=logging.ERROR,
        format="%(asctime)s %(levelname)s %(threadName)s %(message)s",
        encoding="utf-8",
    )

    def log_exception(exc_type, exc_value, exc_traceback):
        logging.error(
            "Uncaught application exception",
            exc_info=(exc_type, exc_value, exc_traceback),
        )
        sys.__excepthook__(exc_type, exc_value, exc_traceback)

    sys.excepthook = log_exception
    if hasattr(threading, "excepthook"):
        def log_thread_exception(args):
            logging.error(
                "Uncaught background-thread exception in %s",
                args.thread.name if args.thread else "unknown",
                exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
            )
            if threading.__excepthook__:
                threading.__excepthook__(args)
        threading.excepthook = log_thread_exception
    return log_path


def apply_legacy_runtime_defaults() -> None:
    """Upgrade only known built-in defaults while preserving explicit user tuning."""
    legacy_defaults = {
        "OBLIVION_NORMAL_INTERVAL_SECONDS": (("2.5",), "4.0"),
        "OBLIVION_GAME_INTERVAL_SECONDS": (("6", "8.0"), "2.5"),
        "OBLIVION_ANALYSIS_COOLDOWN_SECONDS": (("3.5", "5.0"), "2.5"),
        "OBLIVION_MAX_IMAGE_WIDTH": (("1024",), "896"),
    }
    for key, (legacy_values, optimized) in legacy_defaults.items():
        if os.getenv(key) is None or os.getenv(key) in legacy_values:
            os.environ[key] = optimized


def main():
    _install_crash_logging()
    env_path = Path.cwd() / ".env"
    load_dotenv(env_path)
    migrate_builtin_model_defaults(env_path)
    apply_legacy_runtime_defaults()
    if sys.platform == "win32":
        try:
            import psutil
            psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet("""
        QWidget {
            background-color: #080D1C;
            color: #E8EAF6;
            font-family: "Segoe UI";
            font-size: 10pt;
        }
        QMainWindow, QDialog { background-color: #080D1C; }
        QTabWidget::pane {
            background: #0B1226;
            border: 1px solid #263252;
            border-radius: 10px;
            top: -1px;
        }
        QTabBar::tab {
            background: #101A33;
            color: #AEB8D4;
            border: 1px solid #263252;
            border-bottom: 0;
            padding: 10px 24px;
            margin-right: 5px;
            border-top-left-radius: 8px;
            border-top-right-radius: 8px;
            min-width: 90px;
        }
        QTabBar::tab:selected {
            background: #251C42;
            color: #E3D8FF;
            border-color: #7655C8;
        }
        QTabBar::tab:hover:!selected { background: #182342; color: #D8CCFF; }
        QListWidget {
            background: #0E1730;
            border: 1px solid #263252;
            border-radius: 9px;
            padding: 5px;
        }
        QListWidget::item { padding: 7px; border-radius: 5px; }
        QListWidget::item:selected { background: #493477; color: #FFFFFF; }
        QLabel#sectionLabel {
            color: #A78BFA;
            font-size: 9pt;
            font-weight: 700;
            letter-spacing: 2px;
            padding-top: 5px;
        }
        QLabel#mutedLabel { color: #8993B5; font-size: 9pt; }
        QLabel#sliderValue { color: #C4B5FD; font-weight: 600; }
        QTextEdit, QLineEdit, QComboBox {
            background-color: #0E1730;
            color: #F1F2FA;
            border: 1px solid #263252;
            border-radius: 9px;
            padding: 9px 11px;
            selection-background-color: #6D4BC3;
        }
        QTextEdit { padding: 12px; }
        QLineEdit:focus, QTextEdit:focus, QComboBox:focus {
            border: 1px solid #8B5CF6;
        }
        QPushButton {
            background-color: #6845B5;
            color: #FFFFFF;
            border: 1px solid #8060D0;
            border-radius: 9px;
            padding: 9px 16px;
            font-weight: 600;
        }
        QPushButton:hover { background-color: #7956C8; }
        QPushButton:pressed { background-color: #51358F; }
        QPushButton:disabled { background-color: #29243B; color: #77718A; }
        QPushButton#secondaryButton {
            background-color: #151D38;
            border: 1px solid #493B70;
            color: #D8CCFF;
        }
        QPushButton#secondaryButton:hover { background-color: #242044; }
        QCheckBox { spacing: 9px; color: #D9DDF0; }
        QCheckBox::indicator {
            width: 17px; height: 17px;
            border-radius: 5px;
            border: 1px solid #465274;
            background: #101A33;
        }
        QCheckBox::indicator:checked {
            background: #8B5CF6;
            border: 1px solid #A78BFA;
        }
        QSlider::groove:horizontal {
            height: 5px; background: #27314F; border-radius: 2px;
        }
        QSlider::sub-page:horizontal { background: #8B5CF6; border-radius: 2px; }
        QSlider::handle:horizontal {
            background: #C4B5FD; border: 2px solid #8B5CF6;
            width: 13px; height: 13px; margin: -6px 0; border-radius: 7px;
        }
        QComboBox::drop-down { border: 0; width: 24px; }
        QScrollBar:vertical { background: #0B1226; width: 10px; margin: 0; }
        QScrollBar::handle:vertical { background: #354064; border-radius: 4px; min-height: 24px; }
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
    """)
    window = OblivionWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
