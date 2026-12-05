from pathlib import Path
import os
import re
import threading

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from llama_cpp import Llama, LlamaRAMCache

ROOT = Path(__file__).resolve().parent
MODEL_ROOT = ROOT / "models"
LEGACY_MODEL_PATH = Path(
    os.environ.get(
        "OBLIVION_MODEL_PATH",
        str(Path(os.environ.get("LOCALAPPDATA", ROOT)) / "Oblivion" / "models" / "Qwen3-14B-Q4_K_M.gguf"),
    )
)


def locate_model() -> Path:
    # Prefer project models and never mistake a vision projector for the model.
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

SYSTEM_PROMPT = """You are a conversational assistant.
Answer the user's message directly and naturally.
Keep ordinary replies brief, usually one or two sentences.
Never print internal reasoning, hidden analysis, chain-of-thought, or a step-by-step plan.
Do not use headings such as "Thinking Process", "Analysis", or "Final Selection".
Do not narrate how you decide what to say. Only provide the user-facing answer.
Use more detail only when the user asks for it or the task genuinely requires it."""

# Keep reusable prompt/KV states in system RAM so each turn can reuse the
# unchanged conversation prefix instead of evaluating the entire history again.
PROMPT_CACHE_BYTES = int(os.environ.get("OBLIVION_PROMPT_CACHE_MB", "2048")) * 1024 * 1024

app = FastAPI(title="Local Chatbot")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
model = None
model_error = None
model_lock = threading.Lock()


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


@app.on_event("startup")
def preload_model():
    # Load weights into RAM/VRAM before showing the chat window.
    try:
        load_model()
    except Exception:
        # Keep the UI available so the user can see the model-loading error.
        pass


class ChatRequest(BaseModel):
    messages: list[dict[str, str]] = Field(min_length=1)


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
    }


@app.post("/api/chat")
def chat(request: ChatRequest):
    try:
        active_model = load_model()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for item in request.messages[-40:]:
        role = item.get("role")
        content = item.get("content", "")
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            messages.append({"role": role, "content": content})

    try:
        result = active_model.create_chat_completion(
            messages=messages,
            temperature=0.7,
            max_tokens=512,
            reasoning_budget=0,
            # Qwen 3.5's chat template opens the <think> block in the prompt.
            # Tell the budget controller that the block is already open so a
            # zero-token budget closes it before visible reasoning is generated.
            reasoning_start_in_prompt=True,
        )
        answer = result["choices"][0]["message"].get("content") or ""

        # Hide reasoning blocks if a model/template still emits them.
        answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.IGNORECASE | re.DOTALL)
        answer = re.sub(r"^.*?</think>\\s*", "", answer, flags=re.IGNORECASE | re.DOTALL)
        answer = re.sub(r"<\\/?(?:analysis|reasoning)>", "", answer, flags=re.IGNORECASE)
        answer = answer.strip()

        # Some instruct models can imitate a reasoning transcript as ordinary
        # prose rather than using special reasoning tokens. Never show that as
        # the answer; fail closed instead of exposing an internal monologue.
        if re.match(r"^(?:thinking process|chain of thought|analysis|reasoning)\\s*:", answer, re.IGNORECASE):
            answer = ""

        if not answer:
            answer = "I couldn't form a concise response. Please try again."
        return {"reply": answer}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Generation failed: {exc}") from exc
