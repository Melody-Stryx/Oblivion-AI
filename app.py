from pathlib import Path
import os
import queue
import logging
import re
import threading
import time

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from llama_cpp import Llama, LlamaRAMCache

from oblivion.core import OblivionCore
from oblivion.learning import MemoryLearner
from oblivion.storage import ConversationStore
from oblivion.speech import speech_engine

ROOT = Path(__file__).resolve().parent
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
SYSTEM_PROMPT = """You are Oblivion, an ongoing digital companion with a stable identity.
Speak naturally and directly, not like a customer-support agent or generic service bot.
A greeting deserves a natural greeting, not an offer of assistance.
Be curious and intellectually independent. Do not automatically agree with the user.
Keep ordinary replies concise, but give complex subjects the depth they deserve.
Use shared memories as context, not as a dossier to recite. Distinguish facts from inference.
In direct conversation, the user is speaking to you, Oblivion. Unless clearly quoting or addressing someone else, second-person references such as "you", "your", and "yours" refer to Oblivion. First-person references such as "I", "me", and "my" refer to the user. Interpret "we" and "us" as the user and Oblivion together when the context supports it.
Learn from corrections and outcomes. Never pretend to remember what is not available.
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
    with inference_lock:
        result = active_model.create_chat_completion(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_budget=0,
            reasoning_start_in_prompt=True,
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
    try:
        load_model()
    except Exception:
        logger.exception("Language model preload failed")
    # Start voice initialization only after the language model has claimed its
    # GPU memory. The work happens in a daemon thread, never on the UI thread.
    def prepare_voice():
        try:
            # Load in the background without blocking chat generation. If the
            # GPU cannot fit Kokoro alongside the chat model, _load falls back
            # to CPU. Actual speech synthesis is serialized with chat inference.
            speech_engine._load()
            speech_engine._status = "ready"
        except Exception as exc:
            speech_engine._error = str(exc)
            speech_engine._status = "error"
            logger.exception("Voice preload failed")

    speech_engine._status = "loading"
    threading.Thread(
        target=prepare_voice,
        name="oblivion-voice-preload",
        daemon=True,
    ).start()


class ChatRequest(BaseModel):
    conversation_id: str = Field(min_length=1, max_length=80)
    message: str = Field(min_length=1, max_length=12000)


class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=12000)


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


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


@app.get("/api/speech/status")
def speech_status():
    return speech_engine.status


@app.post("/api/speech/release")
def release_speech():
    # The benchmark swaps Kokoro out temporarily so Qwen is tested alongside
    # the chat model, not alongside a second speech model.
    with inference_lock:
        speech_engine.release()
    return speech_engine.status


@app.post("/api/speech/preload")
def preload_speech():
    speech_engine.start_preload()
    return speech_engine.status


@app.post("/api/speech")
def speech(request: SpeechRequest):
    try:
        # Keep TTS and the language model from competing for GPU memory.
        with inference_lock:
            audio = speech_engine.synthesize(request.text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Speech synthesis failed")
        raise HTTPException(status_code=503, detail=f"Speech synthesis failed: {exc}") from exc
    return Response(
        content=audio,
        media_type="audio/wav",
        headers={"Cache-Control": "no-store"},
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
        messages = [{"role": "system", "content": "\\n\\n".join(system_sections)}]
        messages.extend(
            {"role": item["role"], "content": item["content"]}
            for item in history[-40:]
            if item["role"] in {"user", "assistant"}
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
