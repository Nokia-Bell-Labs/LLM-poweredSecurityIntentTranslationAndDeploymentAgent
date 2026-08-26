"""
Async LLM HTTP clients: Ollama (local) and factory for IntentProcessingModule.

Uses httpx.AsyncClient exclusively. Never use requests — it blocks the event loop.
"""

from __future__ import annotations

import os
from typing import Any

from django.core.exceptions import ImproperlyConfigured

from llm.base import BaseHTTPLLMClient, LLMClient
from llm.gemini_client import GeminiStudioClient


class OllamaClient(BaseHTTPLLMClient):
    def __init__(self, base_url: str, model: str) -> None:
        super().__init__()
        self.base_url = base_url.rstrip("/")
        self.model = model

    def _build_request(
        self, messages: list[dict[str, Any]], expect_json: bool
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": 0.1,
                "top_p": 0.9,
            },
        }
        if expect_json:
            body["format"] = "json"
        return {"url": f"{self.base_url}/api/chat", "json": body}

    def _extract_text(self, data: dict[str, Any]) -> str:
        return data.get("message", {}).get("content", "")

    def _timeout_message(self, wall_s: float) -> str:
        return (
            f"Ollama HTTP timeout after {wall_s}s "
            f"(check {self.base_url} is reachable)."
        )


_client: LLMClient | None = None


def _env_google_ai_api_key() -> str:
    return (
        os.environ.get("GOOGLE_AI_API_KEY", "").strip()
        or os.environ.get("GEMINI_API_KEY", "").strip()
    )


def _credential(explicit: str | None, env_default: str) -> str:
    if explicit is not None:
        return explicit.strip()
    return env_default.strip()


def build_client(
    provider: str,
    model: str | None = None,
    *,
    google_ai_api_key: str | None = None,
    openai_api_key: str | None = None,
    anthropic_api_key: str | None = None,
    ollama_base_url: str | None = None,
) -> LLMClient:
    """Create an LLM client for the given provider.

    Credentials and defaults are read from os.environ unless explicit overrides
    are passed (Django get_client() passes settings values).
    """
    provider = provider.strip().lower()
    if provider == "gemini":
        key = _credential(google_ai_api_key, _env_google_ai_api_key())
        if not key:
            raise ValueError(
                "LLM_PROVIDER=gemini requires GOOGLE_AI_API_KEY (or GEMINI_API_KEY) "
                "in the environment."
            )
        resolved_model = (model or os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite")).strip()
        return GeminiStudioClient(api_key=key, model=resolved_model)
    if provider == "openai":
        key = _credential(openai_api_key, os.environ.get("OPENAI_API_KEY", ""))
        if not key:
            raise ValueError("LLM_PROVIDER=openai requires OPENAI_API_KEY in the environment.")
        from llm.openai_client import OpenAIClient

        resolved_model = (model or os.environ.get("OPENAI_MODEL", "gpt-4o")).strip()
        return OpenAIClient(api_key=key, model=resolved_model)
    if provider == "anthropic":
        key = _credential(anthropic_api_key, os.environ.get("ANTHROPIC_API_KEY", ""))
        if not key:
            raise ValueError(
                "LLM_PROVIDER=anthropic requires ANTHROPIC_API_KEY in the environment."
            )
        from llm.anthropic_client import AnthropicClient

        resolved_model = (
            model or os.environ.get("ANTHROPIC_MODEL", "claude-3-5-sonnet-20240620")
        ).strip()
        return AnthropicClient(api_key=key, model=resolved_model)
    if provider == "ollama":
        base_url = _credential(
            ollama_base_url,
            os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
        ).rstrip("/")
        resolved_model = (model or os.environ.get("OLLAMA_MODEL", "gemma4:latest")).strip()
        return OllamaClient(base_url=base_url, model=resolved_model)
    raise ValueError(f"Unknown LLM_PROVIDER: {provider!r}")


def get_client() -> LLMClient:
    global _client
    if _client is None:
        from django.conf import settings

        provider = settings.LLM_PROVIDER
        model_by_provider = {
            "gemini": settings.GEMINI_MODEL,
            "openai": settings.OPENAI_MODEL,
            "anthropic": settings.ANTHROPIC_MODEL,
            "ollama": settings.OLLAMA_MODEL,
        }
        try:
            _client = build_client(
                provider,
                model=model_by_provider.get(provider),
                google_ai_api_key=settings.GOOGLE_AI_API_KEY,
                openai_api_key=settings.OPENAI_API_KEY,
                anthropic_api_key=settings.ANTHROPIC_API_KEY,
                ollama_base_url=settings.OLLAMA_BASE_URL,
            )
        except ValueError as exc:
            raise ImproperlyConfigured(str(exc)) from exc
    return _client
