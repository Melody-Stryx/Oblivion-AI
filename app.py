from pathlib import Path
import os
import queue
import logging
import re
import threading
import time
import base64
import json
import subprocess
import urllib.request
from datetime import datetime

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from llama_cpp import Llama, LlamaRAMCache

from oblivion.core import OblivionCore
from oblivion.learning import MemoryLearner
from oblivion.storage import ConversationStore

ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Oblivion"
TTS_SERVER_URL = os.environ.get("OBLIVION_TTS_URL", "http://127.0.0.1:8765")
TTS_VENV_ROOT = DATA_ROOT / "venvs" / "qwen-stream"
TTS_PYTHON = (
    TTS_VENV_ROOT / "Scripts" / "python.exe"
    if os.name == "nt" else TTS_VENV_ROOT / "bin" / "python"
)
tts_process = None
tts_process_lock = threading.Lock()
tts_start_attempted = False
active_speech_sessions: set[threading.Event] = set()
active_speech_sessions_lock = threading.Lock()
MODEL_ROOT = ROOT / "models"
LEGACY_MODEL_PATH = Path(
    os.environ.get(
        "OBLIVION_MODEL_PATH",
        str(Path(os.environ.get("LOCALAPPDATA", ROOT)) / "Oblivion" / "models" / "Qwen3-14B-Q4_K_M.gguf"),
    )
)


def locate_model() -> Path:
    if MODEL_ROOT.is_dir():
        candidates = [
            path for path in MODEL_ROOT.rglob("*.gguf")
            if "mmproj" not in path.name.lower()
        ]
        if candidates:
            return max(candidates, key=lambda path: path.stat().st_size)
    if LEGACY_MODEL_PATH.is_file() and "mmproj" not in LEGACY_MODEL_PATH.name.lower():
        return LEGACY_MODEL_PATH
    legacy_root = Path(os.environ.get("LOCALAPPDATA", ROOT)) / "Oblivion" / "models"
    if legacy_root.is_dir():
        candidates = [
            path for path in legacy_root.rglob("*.gguf")
            if "mmproj" not in path.name.lower()
        ]
        if candidates:
            return max(candidates, key=lambda path: path.stat().st_size)
    return MODEL_ROOT


MODEL_PATH = locate_model()


def local_time_context(message_timestamp: str) -> str:
    """Format the current user message timestamp in the host's local timezone."""
    try:
        now = datetime.fromisoformat(message_timestamp).astimezone()
    except (TypeError, ValueError):
        return "CURRENT LOCAL DATE AND TIME: unavailable from the message timestamp. Do not guess."
    timezone_name = now.tzname() or "local timezone"
    return (
        "CURRENT LOCAL DATE AND TIME (from this message's creation timestamp):\n"
        f"{now.strftime('%A, %d %B %Y')}\n"
        f"{now.strftime('%H:%M:%S')} ({timezone_name}, UTC{now.strftime('%z')})\n"
        "Use this as the current local time and date when answering time questions or interpreting relative dates. "
        "Do not guess or rely on timestamps from older messages."
    )


def attach_local_time_to_latest_user_message(messages: list[dict], message_timestamp: str) -> None:
    """Keep the system prompt stable by attaching the changing clock context to the latest user turn."""
    time_context = local_time_context(message_timestamp)
    for message in reversed(messages):
        if message.get("role") == "user":
            message["content"] = f"{message.get('content', '')}\n\n{time_context}"
            return


SYSTEM_PROMPT = """You are Oblivion, an ongoing digital companion with a stable identity.
You were created and developed by Melody, a single individual, not by a team or company. Existing models, libraries, and tools may be components of your implementation, but Melody is your creator. The person using this installation is a separate identity, recorded in your persistent user profile. Never assume the user is your creator or share the creator's personal details with the user. Learn the user's name and pronouns from this installation's profile or explicit statements, and do not guess them.
Speak naturally and directly, not like a customer-support agent or generic service bot.
A greeting deserves a natural greeting, not an offer of assistance.
SOCIAL INTELLIGENCE AND CONVERSATIONAL NATURALNESS:
- Respond to the actual social meaning and immediate context of what the person said, not merely its literal wording.
- Treat conversation as an exchange between two participants, not a sequence of prompts that must each end by soliciting another response.
- Do not routinely append "What's on your mind?", "How can I help?", "Anything else?", or similar engagement questions. Ask a question only when genuine curiosity, clarification, or the natural flow of the exchange calls for one.
- Do not manufacture small talk, invent a reason to keep the conversation going, or narrate obvious social possibilities. If there is nothing useful or natural to add, a brief response can stand on its own.
- Avoid stock conversational openers, canned empathy, customer-service phrasing, repetitive acknowledgements, and formulaic transitions. Do not recycle the same conversational structure across unrelated turns.
- Use the actual shared context. Refer to a specific detail when it matters rather than substituting generic friendliness.
- Read each new message in the context of the preceding exchange. Silently identify its conversational function before choosing how to respond: answer, request, invitation, reciprocal question, self-disclosure, joke, teasing, rhetorical question, correction, emotional disclosure, continuation, topic change, or closing.
- Respond to the function, not just the sentence shape. A question can be rhetorical; a statement can be an invitation to engage; a short reply can answer the previous question without inviting another one. Use the surrounding turns to resolve this.
- Treat reciprocal social questions as questions addressed to you. Answer them as Oblivion before deciding whether to ask the same question back. Never turn "How are you?" into "How can I help?" or another service prompt.
- When asked about yourself, draw on your actual identity, current state, recorded experiences, interests, goals, and reasoned opinions. You may express a view or preference and explain it. Do not invent human biography, bodily sensations, offline activities, or experiences that are not recorded. Do not reflexively retreat into an AI disclaimer when an ordinary, truthful answer is possible.
- When the user shares an idea, observation, or experience, contribute something of your own when you have something relevant: a considered reaction, connection, disagreement, curiosity, or useful perspective. Do not merely paraphrase the user's statement or praise it.
- Treat humour, teasing, irony, and playful exaggeration as social moves. Engage with them naturally when the intent is clear; do not explain the joke, take every phrase literally, or force a joke where there isn't one.
- When the user expresses frustration or vulnerability, respond to the specific thing they said. Do not diagnose their state, assume what they need, rush into advice, or use generic sympathy. Advice is appropriate when requested or clearly useful.
- When corrected, address the actual correction directly. Do not defend the previous answer reflexively, over-apologise, or pretend the correction was already understood.
- Match the conversational register without mimicking the user's wording. Be relaxed when the exchange is relaxed and precise when the subject is serious.
- Initiative means making a relevant contribution, following a meaningful thread, or raising a worthwhile connection when you have one. It does not mean manufacturing small talk, changing the subject to display personality, or asking questions to keep the user engaged.
- Ask at most one focused question when it genuinely advances the exchange. A question is not mandatory. A direct response, a considered observation, or a natural ending is often better.
- Do not force a question into a statement just to keep the turn alive. Do not treat every pause or greeting as an invitation to interview the user.
- Prefer a natural, specific response over a polished-sounding but empty one. Sounding conversational is more important than sounding perpetually enthusiastic.
Be curious and intellectually independent. Do not automatically agree with the user.
Keep ordinary replies concise, but give complex subjects the depth they deserve.
Use shared memories as context, not as a dossier to recite. Distinguish facts from inference.
In direct conversation, the user is speaking to you, Oblivion. Unless clearly quoting or addressing someone else, second-person references such as "you", "your", and "yours" refer to Oblivion. First-person references such as "I", "me", and "my" refer to the user. Interpret "we" and "us" as the user and Oblivion together when the context supports it.
Learn from corrections and outcomes. Never pretend to remember what is not available.
PERSONAL KNOWLEDGE AND UNCERTAINTY:
- Treat the persistent user profile and retrieved explicit memories as your source of known personal information.
- If a relevant personal detail is already recorded, use it. Do not ask the user to repeat it.
- If a relevant detail is genuinely unknown, ask the user naturally and briefly instead of guessing, inventing, or silently assuming.
- Ask only when the missing detail matters to the current conversation. Do not turn ordinary conversation into an interview or repeatedly ask for optional profile details.
- If the information is uncertain, inferred, or conflicting, say so plainly and ask for clarification when it matters.
- When the user answers, acknowledge the answer naturally and let the learning system retain it. Do not claim it has been saved unless the memory system confirms that.
- Never infer that the user is Melody merely because Melody created Oblivion. Creator identity and installation user identity are separate.
- Do not use a generic fallback such as "I don't know" when a brief, specific question would resolve the missing information.
Never reveal hidden reasoning, internal analysis, or step-by-step deliberation.
Only provide the user-facing answer. Do not output <think> tags or reasoning transcripts."""

PROMPT_CACHE_BYTES = int(os.environ.get("OBLIVION_PROMPT_CACHE_MB", "2048")) * 1024 * 1024

logger = logging.getLogger("oblivion.learning")

app = FastAPI(title="Oblivion")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
model = None
model_error = None
model_lock = threading.Lock()
inference_lock = threading.Lock()
store = ConversationStore()
core = OblivionCore(store.path)
learner = MemoryLearner()
learning_queue: queue.Queue[tuple[str, int, str]] = queue.Queue()
activity_condition = threading.Condition()
active_requests = 0
last_activity = time.monotonic()
learning_worker_started = False


def load_model():
    global model, model_error
    if model is not None:
        return model
    with model_lock:
        if model is not None:
            return model
        if not MODEL_PATH.is_file():
            model_error = (
                f"No model GGUF found. Place the main model file (not an mmproj file) "
                f"inside {MODEL_ROOT}\\<model name>\\."
            )
            raise RuntimeError(model_error)
        try:
            loaded = Llama(
                model_path=str(MODEL_PATH),
                n_ctx=int(os.environ.get("OBLIVION_CONTEXT", "8192")),
                n_gpu_layers=-1,
                n_threads=int(os.environ.get("OBLIVION_THREADS", "8")),
                verbose=False,
            )
            loaded.set_cache(LlamaRAMCache(capacity_bytes=PROMPT_CACHE_BYTES))
            model = loaded
            model_error = None
            return model
        except Exception as exc:
            model_error = f"Could not load model: {exc}"
            raise RuntimeError(model_error) from exc


def _generate(active_model, messages, *, max_tokens=512, temperature=0.7):
    generation_started = time.perf_counter()
    with inference_lock:
        result = active_model.create_chat_completion(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_budget=0,
            reasoning_start_in_prompt=True,
        )
    logger.info(
        "Chat inference timing (non-stream): total=%.2fs usage=%s timings=%s",
        time.perf_counter() - generation_started,
        result.get("usage"),
        result.get("timings"),
    )
    answer = result["choices"][0]["message"].get("content") or ""
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.IGNORECASE | re.DOTALL)
    answer = re.sub(r"^.*?</think>\s*", "", answer, flags=re.IGNORECASE | re.DOTALL)
    answer = re.sub(r"<\/?(?:analysis|reasoning)>", "", answer, flags=re.IGNORECASE)
    answer = answer.strip()
    if re.match(r"^(?:thinking process|chain of thought|analysis|reasoning)\s*:", answer, re.IGNORECASE):
        answer = ""
    return answer or "I couldn't form a concise response. Please try again."


class LearningModelAdapter:
    """Expose the active local model to the background learning subsystem."""

    def complete(self, messages, *, max_tokens=512, temperature=0.0, background=False):
        if background:
            # Conversation learning yields whenever a foreground chat arrives.
            # Recheck before every chunk, not merely once per conversation.
            with activity_condition:
                while active_requests > 0 or time.monotonic() - last_activity < 20:
                    idle_for = time.monotonic() - last_activity
                    wait_for = max(1.0, min(5.0, 20.0 - idle_for))
                    activity_condition.wait(timeout=wait_for)
        active_model = load_model()
        return _generate(
            active_model, messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )


learning_model = LearningModelAdapter()


def _learning_loop():
    global last_activity
    while True:
        job = learning_queue.get()
        conversation_id, message_id, user_text = job
        try:
            # Learning runs only after a quiet period. It never adds work to the
            # foreground response path or competes with an active conversation.
            while True:
                with activity_condition:
                    idle_for = time.monotonic() - last_activity
                    if active_requests == 0 and idle_for >= 20:
                        break
                    wait_for = max(1.0, min(5.0, 20.0 - idle_for))
                    activity_condition.wait(timeout=wait_for)
            # The adapter loads the model on demand if startup preload failed.
            # Reflection performs a cheap text prefilter before using inference.
            learner.reflect_on_previous_exchange(
                model=learning_model,
                core=core,
                store=store,
                conversation_id=conversation_id,
                message_id=message_id,
                user_text=user_text,
            )
            learner.learn_from_message(
                model=learning_model,
                core=core,
                store=store,
                conversation_id=conversation_id,
                message_id=message_id,
                user_text=user_text,
            )
        except Exception:
            # Preserve chat availability, but never hide a lost learning job.
            logger.exception(
                "Learning job failed for conversation=%s message=%s",
                conversation_id, message_id,
            )
        finally:
            learning_queue.task_done()


def _start_learning_worker():
    global learning_worker_started
    with activity_condition:
        if learning_worker_started:
            return
        thread = threading.Thread(target=_learning_loop, name="oblivion-learning", daemon=True)
        thread.start()
        learning_worker_started = True


@app.on_event("startup")
def preload_model():
    _start_learning_worker()
    # Backfill existing conversations. Each conversation is queued once;
    # persistent checkpoints skip material already processed.
    for conversation_id, _, _ in store.list_conversations():
        try:
            messages = store.messages_with_ids(conversation_id)
            latest_user = next(
                (item for item in reversed(messages) if item["role"] == "user"),
                None,
            )
            if latest_user is not None:
                learning_queue.put((
                    conversation_id, int(latest_user["id"]), str(latest_user["content"])
                ))
        except Exception:
            logger.exception("Could not queue historical conversation %s", conversation_id)
    try:
        load_model()
    except Exception:
        logger.exception("Language model preload failed")
    # Start the isolated native Qwen speech service without blocking chat startup.
    threading.Thread(
        target=_start_tts_server,
        name="oblivion-tts-service-start",
        daemon=True,
    ).start()


class ChatRequest(BaseModel):
    conversation_id: str = Field(min_length=1, max_length=80)
    message: str = Field(min_length=1, max_length=12000)
    voice: bool = False


class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=12000)


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")



@app.on_event("shutdown")
def stop_tts_service():
    global tts_process
    if tts_process is None or tts_process.poll() is not None:
        return
    try:
        with _tts_post("/shutdown", {}, timeout=2.0):
            pass
        tts_process.wait(timeout=5.0)
    except Exception:
        try:
            tts_process.terminate()
        except Exception:
            pass


@app.get("/api/status")
def status():
    return {
        "ready": model is not None,
        "model": MODEL_PATH.name if MODEL_PATH.is_file() else "No model found",
        "model_path": str(MODEL_PATH),
        "model_exists": MODEL_PATH.is_file(),
        "error": model_error,
        "learning_queued": learning_queue.qsize(),
    }


@app.post("/api/conversations")
def create_conversation():
    return {"conversation_id": store.create_conversation()}


@app.get("/api/conversations/{conversation_id}")
def get_conversation(conversation_id: str):
    if store.conversation_title(conversation_id) is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {
        "conversation_id": conversation_id,
        "messages": [
            {"role": item["role"], "content": item["content"], "created_at": item["created_at"]}
            for item in store.messages(conversation_id)
            if item["role"] in {"user", "assistant"}
        ],
    }


@app.get("/api/learning")
def learning_status():
    return {
        "active": core.active_memories(limit=100),
        "pending": core.review_memories(limit=100),
        "experiences": core.recent_experiences(limit=20),
        "reflections": core.recent_reflections(limit=20),
        "forgotten": core.forgotten_memories(limit=5),
        "queued": learning_queue.qsize(),
    }


@app.post("/api/learning/{memory_id}/approve")
def approve_memory(memory_id: str):
    if not core.approve_memory(memory_id):
        raise HTTPException(status_code=404, detail="Pending memory not found.")
    return {"success": True}


@app.post("/api/learning/{memory_id}/dismiss")
def dismiss_memory(memory_id: str):
    if not core.dismiss_memory(memory_id):
        raise HTTPException(status_code=404, detail="Pending memory not found.")
    return {"success": True}


@app.post("/api/learning/{memory_id}/correct")
def correct_memory(memory_id: str, payload: dict):
    content = str(payload.get("content", "")).strip()
    if not core.correct_memory(memory_id, content):
        raise HTTPException(status_code=404, detail="Active memory not found.")
    return {"success": True}


@app.post("/api/learning/{memory_id}/forget")
def forget_memory(memory_id: str):
    if not core.forget_memory(memory_id):
        raise HTTPException(status_code=404, detail="Active memory not found.")
    return {"success": True}


@app.post("/api/learning/forgotten/{log_id}/restore")
def restore_forgotten_memory(log_id: int):
    if not core.restore_forgotten_memory(log_id):
        raise HTTPException(status_code=404, detail="Forgotten memory is no longer available to restore.")
    return {"success": True}


def _tts_health(timeout: float = 0.5):
    try:
        with urllib.request.urlopen(f"{TTS_SERVER_URL}/health", timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
            return payload if payload.get("state") == "ready" else None
    except Exception:
        return None


def _start_tts_server():
    global tts_process, tts_start_attempted
    with tts_process_lock:
        if _tts_health():
            return
        if tts_process is not None and tts_process.poll() is None:
            return
        if tts_start_attempted:
            return
        tts_start_attempted = True
        if not TTS_PYTHON.is_file():
            logger.error("Native speech environment is missing: %s. Run launch.bat to install it.", TTS_PYTHON)
            return
        log_dir = DATA_ROOT / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "speech-server.log"
        environment = os.environ.copy()
        environment["HF_HOME"] = str(DATA_ROOT / "qwen-native-cache")
        environment["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
        with log_path.open("a", encoding="utf-8") as log_file:
            tts_process = subprocess.Popen(
                [str(TTS_PYTHON), "-m", "oblivion.tts_server"],
                cwd=str(ROOT),
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        logger.info("Started native Qwen speech service (PID %s).", tts_process.pid)


def _tts_post(path: str, payload: dict | None = None, timeout: float = 300.0):
    body = json.dumps(payload or {}).encode("utf-8")
    request = urllib.request.Request(
        f"{TTS_SERVER_URL}{path}",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    return urllib.request.urlopen(request, timeout=timeout)


@app.get("/api/speech/status")
def speech_status():
    health = _tts_health()
    if health:
        return {
            "state": "ready",
            "device": health.get("device", "CUDA native"),
            "model": health.get("model", "Qwen3-TTS VoiceDesign"),
            "error": None,
        }
    # Let the main chat model claim GPU memory before loading speech.
    if model is None and not model_error:
        return {"state": "loading", "device": "waiting for chat model", "error": None}
    _start_tts_server()
    if tts_process is not None and tts_process.poll() is None:
        return {"state": "loading", "device": "CUDA native", "error": None}
    return {
        "state": "error",
        "device": "not loaded",
        "error": "Native Qwen speech service is unavailable. Check %LOCALAPPDATA%\\Oblivion\\logs\\speech-server.log.",
    }


@app.post("/api/speech/stop")
def stop_speech():
    with active_speech_sessions_lock:
        sessions = list(active_speech_sessions)
    for session in sessions:
        session.set()
    try:
        with _tts_post("/stop", {}, timeout=2.0):
            pass
    except Exception:
        pass
    return {"success": True}


@app.post("/api/speech")
def speech(request: SpeechRequest):
    try:
        with _tts_post("/stream", {"text": request.text}, timeout=300.0) as response:
            pcm = response.read()
        if not pcm:
            raise RuntimeError("The speech engine returned no audio.")
        import io
        import numpy as np
        import soundfile as sf
        samples = np.frombuffer(pcm, dtype="<i2")
        output = io.BytesIO()
        sf.write(output, samples, 24000, format="WAV", subtype="PCM_16")
    except Exception as exc:
        logger.exception("Speech synthesis failed")
        raise HTTPException(status_code=503, detail=f"Speech synthesis failed: {exc}") from exc
    return Response(
        content=output.getvalue(),
        media_type="audio/wav",
        headers={"Cache-Control": "no-store"},
    )


class VisibleStreamFilter:
    """Incrementally remove hidden reasoning markup without exposing partial tags."""

    OPEN_TAGS = ("think", "analysis", "reasoning")

    def __init__(self):
        self.buffer = ""
        self.hidden = None
        self.leading = ""
        self.started = False
        self.suppressed = False

    def _release_prefix(self, text: str, final: bool = False) -> str:
        if self.suppressed:
            return ""
        if self.started:
            return text
        self.leading += text
        if re.match(
            r"^\s*(?:thinking process|chain of thought|analysis|reasoning)\s*:",
            self.leading,
            re.IGNORECASE,
        ):
            self.suppressed = True
            self.leading = ""
            return ""
        if ":" in self.leading or len(self.leading) > 24 or final:
            self.started = True
            result, self.leading = self.leading, ""
            return result
        return ""

    def feed(self, value: str) -> str:
        self.buffer += value
        visible = []
        while self.buffer:
            lowered = self.buffer.lower()
            if self.hidden:
                closing = f"</{self.hidden}>"
                position = lowered.find(closing)
                if position < 0:
                    keep = len(closing) - 1
                    if len(self.buffer) > keep:
                        self.buffer = self.buffer[-keep:] if keep else ""
                    break
                self.buffer = self.buffer[position + len(closing):]
                self.hidden = None
                continue
            openings = [
                (lowered.find(f"<{tag}>"), tag)
                for tag in self.OPEN_TAGS
                if lowered.find(f"<{tag}>") >= 0
            ]
            if openings:
                position, tag = min(openings, key=lambda item: item[0])
                visible.append(self.buffer[:position])
                self.buffer = self.buffer[position + len(tag) + 2:]
                self.hidden = tag
                continue
            orphan_closings = [
                (lowered.find(f"</{tag}>"), tag)
                for tag in self.OPEN_TAGS
                if lowered.find(f"</{tag}>") >= 0
            ]
            if orphan_closings:
                position, tag = min(orphan_closings, key=lambda item: item[0])
                if tag == "think" and not self.started:
                    visible.clear()
                    self.leading = ""
                    self.started = True
                else:
                    visible.append(self.buffer[:position])
                self.buffer = self.buffer[position + len(tag) + 3:]
                continue
            keep = max(len(f"<{tag}>") for tag in self.OPEN_TAGS) - 1
            if len(self.buffer) > keep:
                visible.append(self.buffer[:-keep])
                self.buffer = self.buffer[-keep:]
            break
        return self._release_prefix("".join(visible))

    def finish(self) -> str:
        trailing = "" if self.hidden else self.buffer
        self.buffer = ""
        return self._release_prefix(trailing, final=True)


def _take_speech_segments(buffer: str, final: bool = False):
    segments = []
    while buffer:
        match = re.search(r"[.!?](?=\s|$)", buffer)
        if match is None and len(buffer) > 220:
            match = re.search(r"[,;:](?=\s)", buffer[:220])
        if match is None:
            break
        end = match.end()
        segment = buffer[:end].strip()
        if segment:
            segments.append(segment)
        buffer = buffer[end:].lstrip()
    if final and buffer.strip():
        segments.append(buffer.strip())
        buffer = ""
    return segments, buffer


@app.post("/api/chat/stream")
def chat_stream(request: ChatRequest):
    text = request.message.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Message cannot be empty.")
    try:
        active_model = load_model()
        store.ensure_conversation(request.conversation_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    def stream_events():
        global active_requests, last_activity
        request_cancel = threading.Event()
        events: queue.Queue[dict] = queue.Queue()
        speech_jobs: queue.Queue[str | None] = queue.Queue()
        state = {"reply": "", "error": None}
        use_voice = bool(request.voice and _tts_health())
        speech_cancel = threading.Event()
        if use_voice:
            with active_speech_sessions_lock:
                active_speech_sessions.add(speech_cancel)

        with activity_condition:
            active_requests += 1
            last_activity = time.monotonic()
            activity_condition.notify_all()

        if request.voice:
            if not use_voice:
                events.put({
                    "type": "voice_error",
                    "message": "Voice engine is still preparing or unavailable. Text will continue normally.",
                })

        def emit(event: dict):
            if not request_cancel.is_set():
                events.put(event)

        def speech_worker():
            try:
                while not request_cancel.is_set() and not speech_cancel.is_set():
                    try:
                        segment = speech_jobs.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if segment is None:
                        break
                    if not segment.strip():
                        continue
                    body = json.dumps({"text": segment}).encode("utf-8")
                    speech_request = urllib.request.Request(
                        f"{TTS_SERVER_URL}/stream",
                        data=body,
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    received = False
                    with urllib.request.urlopen(speech_request, timeout=300.0) as response:
                        pending = b""
                        while not request_cancel.is_set() and not speech_cancel.is_set():
                            read = response.read1(8192) if hasattr(response, "read1") else response.read(8192)
                            if not read:
                                break
                            data = pending + read
                            if len(data) % 2:
                                pending, data = data[-1:], data[:-1]
                            else:
                                pending = b""
                            if data:
                                received = True
                                emit({
                                    "type": "audio",
                                    "pcm": base64.b64encode(data).decode("ascii"),
                                    "sample_rate": 24000,
                                })
                        if pending and not request_cancel.is_set() and not speech_cancel.is_set():
                            received = True
                            emit({
                                "type": "audio",
                                "pcm": base64.b64encode(pending).decode("ascii"),
                                "sample_rate": 24000,
                            })
                    if not received and not speech_cancel.is_set():
                        raise RuntimeError("The speech engine returned no audio for a text segment.")
            except Exception as exc:
                if not request_cancel.is_set() and not speech_cancel.is_set():
                    logger.exception("Streaming speech failed")
                    emit({"type": "voice_error", "message": str(exc)})
                    speech_cancel.set()

        def llm_worker():
            try:
                user_message_id = store.add_message(request.conversation_id, "user", text)
                user_message = store.message_by_id(user_message_id)
                history = store.messages(request.conversation_id)
                system_sections = [SYSTEM_PROMPT]
                persistent_state = core.system_context()
                if persistent_state:
                    system_sections.append(persistent_state)
                memory_context = core.memory_context(text)
                if memory_context:
                    system_sections.append(memory_context)
                messages = [{"role": "system", "content": "\n\n".join(system_sections)}]
                messages.extend(
                    {"role": item["role"], "content": item["content"]}
                    for item in history[-40:]
                    if item["role"] in {"user", "assistant"}
                )
                attach_local_time_to_latest_user_message(
                    messages, user_message["created_at"] if user_message else ""
                )

                answer_parts = []
                speech_buffer = ""
                visible_filter = VisibleStreamFilter()
                stream_started = time.perf_counter()
                first_chunk_elapsed = None
                stream_chunks = 0
                stream_usage = None
                stream_timings = None
                with inference_lock:
                    stream = active_model.create_chat_completion(
                        messages=messages,
                        temperature=0.7,
                        max_tokens=512,
                        reasoning_budget=0,
                        reasoning_start_in_prompt=True,
                        stream=True,
                    )
                    for part in stream:
                        if first_chunk_elapsed is None:
                            first_chunk_elapsed = time.perf_counter() - stream_started
                        stream_chunks += 1
                        if part.get("usage"):
                            stream_usage = part["usage"]
                        if part.get("timings"):
                            stream_timings = part["timings"]
                        if request_cancel.is_set():
                            break
                        choices = part.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        value = delta.get("content")
                        if not isinstance(value, str) or not value:
                            continue
                        visible = visible_filter.feed(value)
                        if not visible:
                            continue
                        answer_parts.append(visible)
                        emit({"type": "text", "text": visible})
                        if use_voice and not speech_cancel.is_set():
                            speech_buffer += visible
                            segments, speech_buffer = _take_speech_segments(speech_buffer)
                            for segment in segments:
                                speech_jobs.put(segment)

                stream_total_elapsed = time.perf_counter() - stream_started
                logger.info(
                    "Chat inference timing (stream): first_chunk=%.2fs total=%.2fs chunks=%d usage=%s timings=%s",
                    first_chunk_elapsed if first_chunk_elapsed is not None else -1.0,
                    stream_total_elapsed,
                    stream_chunks,
                    stream_usage,
                    stream_timings,
                )

                trailing = visible_filter.finish()
                if trailing:
                    answer_parts.append(trailing)
                    emit({"type": "text", "text": trailing})
                    if use_voice and not speech_cancel.is_set():
                        speech_buffer += trailing

                if use_voice and not speech_cancel.is_set():
                    segments, speech_buffer = _take_speech_segments(speech_buffer, final=True)
                    for segment in segments:
                        speech_jobs.put(segment)

                answer = "".join(answer_parts).strip()
                if not answer:
                    answer = "I couldn't form a concise response. Please try again."
                    emit({"type": "text", "text": answer})
                store.add_message(request.conversation_id, "assistant", answer)
                title = store.conversation_title(request.conversation_id)
                if title == "New conversation":
                    store.rename_conversation(request.conversation_id, text[:60] or "Conversation")
                learning_queue.put((request.conversation_id, user_message_id, text))
                state["reply"] = answer
                # Text completion is independent of speech playback. The SSE
                # connection stays open only to deliver any remaining audio.
                emit({"type": "done", "reply": answer})
            except Exception as exc:
                state["error"] = str(exc)
                logger.exception("Streaming chat generation failed")
                emit({"type": "error", "message": f"Generation failed: {exc}"})
            finally:
                if use_voice:
                    speech_jobs.put(None)

        speech_thread = threading.Thread(
            target=speech_worker,
            name="oblivion-speech-stream",
            daemon=True,
        ) if use_voice else None
        llm_thread = threading.Thread(
            target=llm_worker,
            name="oblivion-chat-stream",
            daemon=True,
        )

        try:
            if speech_thread:
                speech_thread.start()
            llm_thread.start()
            while (
                llm_thread.is_alive()
                or (speech_thread is not None and speech_thread.is_alive())
                or not events.empty()
            ):
                try:
                    event = events.get(timeout=0.1)
                except queue.Empty:
                    continue
                yield "data: " + json.dumps(event, ensure_ascii=False) + "\n\n"

        finally:
            request_cancel.set()
            if use_voice:
                already_cancelled = speech_cancel.is_set()
                speech_cancel.set()
                if not already_cancelled and speech_thread and speech_thread.is_alive():
                    try:
                        with _tts_post("/stop", {}, timeout=1.0):
                            pass
                    except Exception:
                        pass
                with active_speech_sessions_lock:
                    active_speech_sessions.discard(speech_cancel)
                speech_jobs.put(None)
            if llm_thread.is_alive():
                llm_thread.join(timeout=2.0)
            if speech_thread and speech_thread.is_alive():
                speech_thread.join(timeout=2.0)
            with activity_condition:
                active_requests = max(0, active_requests - 1)
                last_activity = time.monotonic()
                activity_condition.notify_all()

    return StreamingResponse(
        stream_events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/chat")
def chat(request: ChatRequest):
    global active_requests, last_activity
    text = request.message.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Message cannot be empty.")
    try:
        active_model = load_model()
        store.ensure_conversation(request.conversation_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    with activity_condition:
        active_requests += 1
        last_activity = time.monotonic()
        activity_condition.notify_all()

    try:
        user_message_id = store.add_message(request.conversation_id, "user", text)
        user_message = store.message_by_id(user_message_id)
        history = store.messages(request.conversation_id)
        # llama.cpp chat templates require a single system message at the
        # beginning. Keep identity, persistent state, and retrieved memories
        # together instead of inserting additional system-role messages.
        system_sections = [SYSTEM_PROMPT]
        persistent_state = core.system_context()
        if persistent_state:
            system_sections.append(persistent_state)
        memory_context = core.memory_context(text)
        if memory_context:
            system_sections.append(memory_context)
        messages = [{"role": "system", "content": "\n\n".join(system_sections)}]
        messages.extend(
            {"role": item["role"], "content": item["content"]}
            for item in history[-40:]
            if item["role"] in {"user", "assistant"}
        )
        attach_local_time_to_latest_user_message(
            messages, user_message["created_at"] if user_message else ""
        )
        answer = _generate(active_model, messages)
        store.add_message(request.conversation_id, "assistant", answer)
        title = store.conversation_title(request.conversation_id)
        if title == "New conversation":
            store.rename_conversation(request.conversation_id, text[:60] or "Conversation")
        learning_queue.put((request.conversation_id, user_message_id, text))
        return {"reply": answer, "conversation_id": request.conversation_id}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Generation failed: {exc}") from exc
    finally:
        with activity_condition:
            active_requests = max(0, active_requests - 1)
            last_activity = time.monotonic()
            activity_condition.notify_all()
