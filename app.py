from pathlib import Path
import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from llama_cpp import Llama

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = Path(
    os.environ.get(
        "OBLIVION_MODEL_PATH",
        str(Path(os.environ.get("LOCALAPPDATA", ROOT)) / "Oblivion" / "models" / "Qwen3-14B-Q4_K_M.gguf"),
    )
)


def locate_model() -> Path:
    if DEFAULT_MODEL_PATH.is_file():
        return DEFAULT_MODEL_PATH

    # Check the project and the existing Oblivion data directory before giving up.
    search_roots = [
        ROOT / "models",
        Path(os.environ.get("LOCALAPPDATA", ROOT)) / "Oblivion",
    ]
    for directory in search_roots:
        if directory.is_dir():
            matches = sorted(directory.rglob("*.gguf"))
            if matches:
                return matches[0]
    return DEFAULT_MODEL_PATH


MODEL_PATH = locate_model()

SYSTEM_PROMPT = "You are a helpful local chatbot. Answer clearly and directly."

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
        "model": MODEL_PATH.name,
        "model_exists": MODEL_PATH.is_file(),
    }


@app.post("/api/chat")
def chat(request: ChatRequest):
    global model

    if model is None:
        if not MODEL_PATH.is_file():
            raise HTTPException(
                status_code=503,
                detail=f"Model file not found: {MODEL_PATH}. Set OBLIVION_MODEL_PATH to your GGUF model file.",
            )
        try:
            model = Llama(
                model_path=str(MODEL_PATH),
                n_ctx=int(os.environ.get("OBLIVION_CONTEXT", "8192")),
                n_gpu_layers=-1,
                n_threads=int(os.environ.get("OBLIVION_THREADS", "8")),
                verbose=False,
            )
        except Exception as exc:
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
            max_tokens=1024,
        )
        answer = result["choices"][0]["message"]["content"] or ""
        return {"reply": answer.strip()}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Generation failed: {exc}") from exc
