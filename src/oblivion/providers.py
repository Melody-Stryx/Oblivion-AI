"""Optional cloud provider adapters; local inference remains the default."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from threading import Event
from typing import Any


@dataclass(frozen=True, slots=True)
class Provider:
    id: str
    name: str
    kind: str
    base_url: str | None = None
    key_url: str = ""
    sdk: str = "openai"


PROVIDERS: tuple[Provider, ...] = (
    Provider("openai", "OpenAI / ChatGPT", "cloud", "https://api.openai.com/v1", "https://platform.openai.com/api-keys"),
    Provider("deepseek", "DeepSeek", "cloud", "https://api.deepseek.com", "https://platform.deepseek.com/api_keys"),
    Provider("anthropic", "Anthropic / Claude", "cloud", None, "https://console.anthropic.com/settings/keys", "anthropic"),
    Provider("xai", "xAI / Grok", "cloud", "https://api.x.ai/v1", "https://console.x.ai/"),
    Provider("google", "Google / Gemini", "cloud", "https://generativelanguage.googleapis.com/v1beta/openai/", "https://aistudio.google.com/apikey"),
    Provider("mistral", "Mistral", "cloud", "https://api.mistral.ai/v1", "https://console.mistral.ai/api-keys/"),
    Provider("openrouter", "OpenRouter", "cloud", "https://openrouter.ai/api/v1", "https://openrouter.ai/keys"),
)

_PROVIDER_BY_ID = {provider.id: provider for provider in PROVIDERS}
_SERVICE_PREFIX = "Oblivion"


def get_provider(provider_id: str) -> Provider:
    try:
        return _PROVIDER_BY_ID[provider_id]
    except KeyError as exc:
        raise ValueError(f"Unknown cloud provider: {provider_id}") from exc


def save_api_key(provider_id: str, api_key: str) -> None:
    """Store a provider key in the OS credential vault via keyring."""
    get_provider(provider_id)
    value = api_key.strip()
    if not value:
        raise ValueError("API key cannot be empty.")
    try:
        import keyring
    except ImportError as exc:
        raise RuntimeError("Secure credential storage is unavailable. Install the keyring dependency.") from exc
    keyring.set_password(_SERVICE_PREFIX, provider_id, value)


def get_api_key(provider_id: str) -> str | None:
    get_provider(provider_id)
    try:
        import keyring
    except ImportError as exc:
        raise RuntimeError("Secure credential storage is unavailable. Install the keyring dependency.") from exc
    return keyring.get_password(_SERVICE_PREFIX, provider_id)


def delete_api_key(provider_id: str) -> None:
    get_provider(provider_id)
    try:
        import keyring
        keyring.delete_password(_SERVICE_PREFIX, provider_id)
    except ImportError as exc:
        raise RuntimeError("Secure credential storage is unavailable.") from exc
    except Exception as exc:
        # A missing credential is already the desired state.
        if type(exc).__name__ not in {"PasswordDeleteError"}:
            raise


class CloudModel:
    """Streaming chat adapter for supported hosted providers."""

    def __init__(self, provider_id: str, model_id: str, api_key: str | None = None) -> None:
        self.provider = get_provider(provider_id)
        self.model_id = model_id.strip()
        if not self.model_id:
            raise ValueError("Choose a cloud model.")
        self.api_key = api_key or get_api_key(provider_id)
        if not self.api_key:
            raise RuntimeError(f"No API key is configured for {self.provider.name}.")
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            if self.provider.sdk == "anthropic":
                try:
                    from anthropic import Anthropic
                except ImportError as exc:
                    raise RuntimeError("Install the Anthropic SDK to use Claude.") from exc
                self._client = Anthropic(api_key=self.api_key)
            else:
                try:
                    from openai import OpenAI
                except ImportError as exc:
                    raise RuntimeError("Install the OpenAI SDK to use this cloud provider.") from exc
                self._client = OpenAI(api_key=self.api_key, base_url=self.provider.base_url)
        return self._client

    def list_models(self) -> list[str]:
        client = self._get_client()
        if self.provider.sdk == "anthropic":
            page = client.models.list(limit=100)
            return sorted(item.id for item in page.data)
        page = client.models.list()
        return sorted(item.id for item in page.data)

    def stream(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        cancel: Event | None = None,
    ) -> Iterator[str]:
        client = self._get_client()
        if self.provider.sdk == "anthropic":
            system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
            conversation = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
            with client.messages.stream(
                model=self.model_id, max_tokens=max(1, int(max_tokens)),
                temperature=max(0.0, min(1.0, float(temperature))),
                system=system or "You are Oblivion. Be accurate and concise.",
                messages=conversation,
            ) as response:
                for text in response.text_stream:
                    if cancel and cancel.is_set():
                        break
                    if text:
                        yield text
            return

        response = client.chat.completions.create(
            model=self.model_id,
            messages=list(messages),
            max_tokens=max(1, int(max_tokens)),
            temperature=max(0.0, min(2.0, float(temperature))),
            stream=True,
        )
        try:
            for chunk in response:
                if cancel and cancel.is_set():
                    break
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        finally:
            close = getattr(response, "close", None)
            if callable(close):
                close()
