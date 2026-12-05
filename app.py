from pathlib import Path
import os
import re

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
Do not write out your reasoning, analysis, plans, drafts, alternatives, or internal deliberation.
Do not narrate how you decide what to say. Only provide the answer.
Use more detail only when the user asks for it or the task genuinely requires it."""

# Keep reusable prompt/KV states in system RAM so each turn can reuse the
# unchanged conversation prefix instead of evaluating the entire history again.
PROMPT_CACHE_BYTES = int(os.environ.get("OBLIVION_PROMPT_CACHE_MB", "2048")) * 1024 * 1024

app = FastAPI(title="Local Chatbot")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
model = None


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
    }


@app.post("/api/chat")
def chat(request: ChatRequest):
    global model

    if model is None:
        if not MODEL_PATH.is_file():
            raise HTTPException(
                status_code=503,
                detail=f"No model GGUF found. Place the main model file (not an mmproj file) inside {MODEL_ROOT}\\<model name>\\.",
            )
        try:
            model = Llama(
                model_path=str(MODEL_PATH),
                n_ctx=int(os.environ.get("OBLIVION_CONTEXT", "8192")),
                n_gpu_layers=-1,
                n_threads=int(os.environ.get("OBLIVION_THREADS", "8")),
                verbose=False,
            )
            model.set_cache(LlamaRAMCache(capacity_bytes=PROMPT_CACHE_BYTES))
        except Exception as exc:
            model = None
            raise HTTPException(status_code=500, detail=f"Could not load model: {exc}") from exc

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for item in request.messages[-40:]:
        role = item.get("role")
        content = item.get("content", "")
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            messages.append({"role": role, "content": content})

    try:
        result = model.create_chat_completion(
            messages=messages,
            temperature=0.7,
            max_tokens=512,
            reasoning_budget=0,
        )
        answer = result["choices"][0]["message"]["content"] or ""

        # Hide any reasoning blocks emitted by models that ignore the disabled-thinking setting.
        answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.IGNORECASE | re.DOTALL)
        answer = re.sub(r"^.*?</think>\\s*", "", answer, flags=re.IGNORECASE | re.DOTALL)
        answer = re.sub(r"<\\/?(?:analysis|reasoning)>", "", answer, flags=re.IGNORECASE)
        answer = answer.strip()
        if not answer:
            answer = "I couldn't form a concise response. Please try again."
        return {"reply": answer}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Generation failed: {exc}") from exc
