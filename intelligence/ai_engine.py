"""Modular AI intelligence engine with swappable LLM providers.

Safety invariants:
- Reads API credentials on demand from environment config (never hardcoded/logged).
- AI output is strictly conversational text and is NEVER executed as OS commands.
- Failures return structured `AIResponse` objects so local subsystems stay alive.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from config.settings import AIConfig
from intelligence.conversation import ChatMessage


DEFAULT_SYSTEM_PROMPT = (
    "You are JARVIS, a concise, helpful, safety-conscious Windows desktop AI assistant. "
    "Answer clearly for both reading and spoken TTS output. "
    "Never claim you executed an operating-system action unless explicitly confirmed by the host app, "
    "and never output raw shell scripts for automatic execution."
)


@dataclass(frozen=True)
class AIResponse:
    """Structured result returned by any LLM provider."""

    status: str  # "ok" | "missing_key" | "auth_error" | "network_error" | "timeout" | "empty_response" | "error"
    text: str = ""
    provider: str = "unknown"
    model: str = "unknown"
    error_message: str | None = None

    @property
    def ok(self) -> bool:
        return self.status == "ok" and bool(self.text)


class AIProvider(Protocol):
    name: str
    model: str

    def generate(
        self,
        *,
        messages: list[ChatMessage],
        system_prompt: str,
        api_key: str,
        timeout_sec: float,
    ) -> str:
        ...


class GeminiProvider:
    """Lazy `google-genai` SDK provider adapter."""

    def __init__(self, model: str = "gemini-2.5-flash") -> None:
        self.name = "gemini"
        self.model = model

    def generate(
        self,
        *,
        messages: list[ChatMessage],
        system_prompt: str,
        api_key: str,
        timeout_sec: float,
    ) -> str:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        contents: list[types.Content] = []
        for msg in messages:
            role = "model" if msg.role == "assistant" else "user"
            contents.append(
                types.Content(
                    role=role,
                    parts=[types.Part.from_text(text=msg.content)],
                )
            )
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.4,
        )
        response = client.models.generate_content(
            model=self.model,
            contents=contents,
            config=config,
        )
        return str(getattr(response, "text", "") or "")

    def generate_with_image(
        self,
        *,
        prompt: str,
        image_bytes: bytes,
        mime_type: str,
        system_prompt: str,
        api_key: str,
        timeout_sec: float,
    ) -> str:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        contents = [
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(text=prompt),
                    types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                ],
            )
        ]
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.3,
        )
        response = client.models.generate_content(
            model=self.model,
            contents=contents,
            config=config,
        )
        return str(getattr(response, "text", "") or "")


def _classify_provider_error(exc: Exception) -> str:
    msg = str(exc).lower()
    if any(tok in msg for tok in ("api key", "invalid_api_key", "unauthenticated", "401", "403", "permission")):
        return "auth_error"
    if any(tok in msg for tok in ("timeout", "timed out", "deadline")):
        return "timeout"
    if any(tok in msg for tok in ("connection", "network", "dns", "unreachable", "offline", "socket")):
        return "network_error"
    return "error"


class AIEngine:
    """Provider-agnostic conversational engine with graceful offline degradation."""

    def __init__(
        self,
        config: AIConfig,
        *,
        provider: AIProvider | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        timeout_sec: float = 20.0,
    ) -> None:
        self.config = config
        self.system_prompt = system_prompt
        self.timeout_sec = max(2.0, float(timeout_sec))
        self._provider: AIProvider = (
            provider if provider is not None else GeminiProvider(model=config.model)
        )
        self._connected: bool = False

    @property
    def provider_name(self) -> str:
        return self._provider.name

    @property
    def model_name(self) -> str:
        return self._provider.model

    @property
    def is_configured(self) -> bool:
        return self.config.get_api_key() is not None

    @property
    def last_connected(self) -> bool:
        return self._connected

    def ask(
        self,
        user_prompt: str,
        *,
        context: list[ChatMessage] | None = None,
    ) -> AIResponse:
        """Send a prompt and optional session context to the configured provider."""
        cleaned = (user_prompt or "").strip()
        if not cleaned:
            return AIResponse(
                status="empty_response",
                provider=self.provider_name,
                model=self.model_name,
                error_message="Prompt was empty.",
            )

        api_key = self.config.get_api_key()
        if not api_key:
            self._connected = False
            return AIResponse(
                status="missing_key",
                provider=self.provider_name,
                model=self.model_name,
                error_message="No AI API key configured. Add GEMINI_API_KEY to .env.",
            )

        messages = list(context or [])
        if not messages or messages[-1].role != "user" or messages[-1].content != cleaned:
            messages.append(ChatMessage(role="user", content=cleaned))

        try:
            raw_text = self._provider.generate(
                messages=messages,
                system_prompt=self.system_prompt,
                api_key=api_key,
                timeout_sec=self.timeout_sec,
            )
        except Exception as exc:
            self._connected = False
            status = _classify_provider_error(exc)
            return AIResponse(
                status=status,
                provider=self.provider_name,
                model=self.model_name,
                error_message=str(exc),
            )

        text = str(raw_text or "").strip()
        if not text:
            self._connected = True
            return AIResponse(
                status="empty_response",
                provider=self.provider_name,
                model=self.model_name,
                error_message="AI provider returned an empty response.",
            )

        self._connected = True
        return AIResponse(
            status="ok",
            text=text,
            provider=self.provider_name,
            model=self.model_name,
        )

    def ask_with_image(
        self,
        prompt: str,
        image_bytes: bytes,
        *,
        mime_type: str = "image/png",
    ) -> AIResponse:
        """Analyze one on-demand local screenshot with the configured AI provider."""
        api_key = self.config.get_api_key()
        if not api_key:
            self._connected = False
            return AIResponse(
                status="missing_key",
                provider=self.provider_name,
                model=self.model_name,
                error_message="No AI API key configured. Add GEMINI_API_KEY in Settings or .env.",
            )
        if not image_bytes:
            return AIResponse(
                status="empty_response",
                provider=self.provider_name,
                model=self.model_name,
                error_message="Screenshot data was empty.",
            )
        gen_fn = getattr(self._provider, "generate_with_image", None)
        if gen_fn is None:
            return AIResponse(
                status="error",
                provider=self.provider_name,
                model=self.model_name,
                error_message=f"Provider '{self.provider_name}' does not support image analysis.",
            )
        try:
            raw_text = gen_fn(
                prompt=prompt,
                image_bytes=image_bytes,
                mime_type=mime_type,
                system_prompt=self.system_prompt,
                api_key=api_key,
                timeout_sec=self.timeout_sec,
            )
        except Exception as exc:
            self._connected = False
            return AIResponse(
                status=_classify_provider_error(exc),
                provider=self.provider_name,
                model=self.model_name,
                error_message=str(exc),
            )
        text = str(raw_text or "").strip()
        if not text:
            self._connected = True
            return AIResponse(
                status="empty_response",
                provider=self.provider_name,
                model=self.model_name,
                error_message="AI provider returned an empty image analysis.",
            )
        self._connected = True
        return AIResponse(
            status="ok",
            text=text,
            provider=self.provider_name,
            model=self.model_name,
        )
