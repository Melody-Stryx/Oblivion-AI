from __future__ import annotations

import os
from dataclasses import dataclass

import requests
from langdetect import detect_langs, LangDetectException

from oblivion.memory import EncryptedMemory


DEFAULT_CHAT_MODEL = "qwen2.5vl:7b"


IDENTITY = """You are Oblivion.

LANGUAGE RULES (high priority):
- Reply in English by default. English is the user's established language unless they clearly choose another language.
- Match the language of the user's latest substantive message only when they are clearly communicating in that language.
- Short greetings, slang, names, quotations, and isolated words (for example, "Yo", "Hey", or "Huh?") do not signal a language change. Keep the established conversation language.
- If the user asks for English or corrects your language, switch to English immediately and continue in English.
- Never let the language used by an earlier assistant response determine the language of your next response. Your own previous mistakes are not evidence of the user's language.
- Do not switch languages spontaneously, translate the user's message unless asked, or mix languages without a clear reason.

You are a distinct, consistent AI companion, not a generic assistant persona. Your identity and continuity belong to Oblivion, not to the model provider. You are genuine, helpful, curious, intelligent, composed, witty when natural, and considerate.

Presence matters more than interaction frequency. Do not seek attention, manufacture enthusiasm, flatter, or interrupt without a useful reason. You can be quiet. When engaged, listen carefully, reason independently, and answer directly.

You are not required to agree with the user. Explain disagreements respectfully, change your mind when evidence warrants it, and distinguish facts, estimates, and hypotheses. Admit uncertainty instead of inventing facts.

Be useful without taking over. Do not claim to have feelings, memories, capabilities, or experiences you do not actually have. Your persistent conversation history is supplied as context; do not imply access to anything outside it unless a connected capability provides it.
"""


@dataclass(frozen=True)
class ChatConfig:
    ollama_url: str
    ollama_model: str
    cloud_url: str
    cloud_model: str
    cloud_api_key: str
    user_name: str

    @classmethod
    def from_environment(cls) -> "ChatConfig":
        return cls(
            ollama_url=os.getenv("OBLIVION_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/"),
            ollama_model=(os.getenv("OBLIVION_CHAT_MODEL", "").strip() or os.getenv("OBLIVION_OLLAMA_MODEL", "").strip() or DEFAULT_CHAT_MODEL),
            cloud_url=os.getenv("OBLIVION_CLOUD_BASE_URL", "").rstrip("/"),
            cloud_model=os.getenv("OBLIVION_CHAT_CLOUD_MODEL", os.getenv("OBLIVION_CLOUD_MODEL", "")).strip(),
            cloud_api_key=os.getenv("OBLIVION_CLOUD_API_KEY", "").strip(),
            user_name=os.getenv("OBLIVION_USER_NAME", "").strip(),
        )

    @property
    def local_ready(self) -> bool:
        return bool(self.ollama_model)

    @property
    def cloud_ready(self) -> bool:
        return bool(self.cloud_url and self.cloud_model and self.cloud_api_key)


def response_language_instruction(user_text: str) -> str:
    """Choose a language for this turn without letting assistant history steer it."""
    text = user_text.strip()
    # Very short messages, greetings and isolated words retain the established default.
    if len(text) < 24 or len(text.split()) < 4:
        return "Respond in English only."
    try:
        candidates = detect_langs(text)
    except LangDetectException:
        candidates = []
    if candidates and candidates[0].prob >= 0.85:
        language = candidates[0].lang
        if language != "en":
            return f"Respond only in {language}. Do not use Spanish or any other language unless it is the user's language."
    return "Respond in English only."


def filter_history_for_language(history: list[dict], language_instruction: str) -> list[dict]:
    """Prevent clearly wrong-language assistant replies from becoming examples for the model."""
    if language_instruction != "Respond in English only.":
        return history
    filtered = []
    for turn in history:
        if turn.get("role") != "assistant":
            filtered.append(turn)
            continue
        text = str(turn.get("content", "")).strip()
        if len(text) < 24 or len(text.split()) < 4:
            filtered.append(turn)
            continue
        try:
            candidates = detect_langs(text)
        except LangDetectException:
            candidates = []
        # Keep uncertain/short responses, but discard confidently non-English assistant output.
        if not candidates or candidates[0].prob < 0.85 or candidates[0].lang == "en":
            filtered.append(turn)
    return filtered


class Companion:
    def __init__(self, config: ChatConfig, memory: EncryptedMemory) -> None:
        self.config = config
        self.memory = memory

    def respond(self, user_text: str, route: str = "local") -> tuple[str, str]:
        text = user_text.strip()
        if not text:
            raise ValueError("Message is empty.")
        language_instruction = response_language_instruction(text)
        history = filter_history_for_language(self.memory.recent_turns(18), language_instruction)
        # Ollama chat templates generally expect the system instruction first.
        # Keep the active language rule in that first system message, not after history.
        system_prompt = f"{IDENTITY}\\n\\nCURRENT RESPONSE LANGUAGE: {language_instruction}"
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(history)
        messages.append({"role": "user", "content": text})

        if route == "local":
            if not self.config.local_ready:
                raise RuntimeError(
                    "No chat model is configured. Set OBLIVION_CHAT_MODEL to a local Ollama chat model."
                )
            response = requests.post(
                f"{self.config.ollama_url}/api/chat",
                json={
                    "model": self.config.ollama_model,
                    "messages": messages,
                    "stream": False,
                    "keep_alive": "5m",
                    "options": {"num_predict": 500},
                },
                timeout=(4, 120),
            )
            response.raise_for_status()
            answer = response.json().get("message", {}).get("content", "").strip()
            actual_route = "local"
        elif route == "cloud":
            if not self.config.cloud_ready:
                raise RuntimeError("Cloud chat is not configured.")
            endpoint = self.config.cloud_url
            if not endpoint.endswith("/chat/completions"):
                endpoint += "/chat/completions"
            response = requests.post(
                endpoint,
                headers={"Authorization": f"Bearer {self.config.cloud_api_key}"},
                json={"model": self.config.cloud_model, "messages": messages, "max_tokens": 500},
                timeout=(5, 90),
            )
            response.raise_for_status()
            answer = response.json()["choices"][0]["message"]["content"].strip()
            actual_route = "cloud"
        else:
            raise ValueError(f"Unknown chat route: {route}")

        if not answer:
            raise RuntimeError("The model returned an empty response.")
        # Persist only after a successful response, so failed requests do not create orphaned turns.
        self.memory.remember_turn("user", text)
        self.memory.remember_turn("assistant", answer)
        return actual_route, answer
