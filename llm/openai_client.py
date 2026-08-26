"""OpenAI Chat Completions API async client."""

from __future__ import annotations

import json
from typing import Any

from helpers.exceptions import LLMAPIError
from llm.base import BaseHTTPLLMClient


class OpenAIClient(BaseHTTPLLMClient):
    OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"

    def __init__(self, api_key: str, model: str) -> None:
        super().__init__()
        self.api_key = api_key.strip()
        self.model = model.strip()

    def _build_request(
        self, messages: list[dict[str, Any]], expect_json: bool
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.1,
            "top_p": 0.9,
        }
        if expect_json:
            body["response_format"] = {"type": "json_object"}
        return {
            "url": self.OPENAI_CHAT_URL,
            "json": body,
            "headers": {"Authorization": f"Bearer {self.api_key}"},
        }

    def _extract_text(self, data: dict[str, Any]) -> str:
        try:
            return str(data["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMAPIError(502, json.dumps(data)[:800]) from exc

    def _timeout_message(self, wall_s: float) -> str:
        return (
            f"OpenAI HTTP timeout after {wall_s}s "
            "(check outbound HTTPS to api.openai.com, proxy, or firewall)."
        )
