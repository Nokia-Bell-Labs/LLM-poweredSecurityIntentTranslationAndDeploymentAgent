"""Anthropic Messages API async client."""

from __future__ import annotations

import json
import os
from typing import Any

from helpers.exceptions import LLMAPIError
from llm.base import BaseHTTPLLMClient

DEFAULT_ANTHROPIC_MAX_TOKENS = 8192


def _anthropic_max_tokens() -> int:
    raw = os.environ.get("ANTHROPIC_MAX_TOKENS", str(DEFAULT_ANTHROPIC_MAX_TOKENS)).strip()
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_ANTHROPIC_MAX_TOKENS
    return max(1, min(value, 200_000))


def _message_text(content: Any) -> str:
    return content if isinstance(content, str) else str(content)


def messages_to_anthropic_body(
    messages: list[dict[str, Any]], *, expect_json: bool
) -> dict[str, Any]:
    """Map OpenAI-style chat messages to Anthropic Messages API JSON body."""
    system_chunks: list[str] = []
    raw_messages: list[dict[str, str]] = []

    for m in messages:
        role = m.get("role")
        text = _message_text(m.get("content", ""))
        if role == "system":
            system_chunks.append(text)
        elif role in ("user", "assistant"):
            raw_messages.append({"role": role, "content": text})
        else:
            raw_messages.append({"role": "user", "content": text})

    consolidated: list[dict[str, str]] = []
    for msg in raw_messages:
        if consolidated and consolidated[-1]["role"] == msg["role"]:
            consolidated[-1]["content"] = f"{consolidated[-1]['content']}\n\n{msg['content']}"
        else:
            consolidated.append(dict(msg))

    if consolidated and consolidated[0]["role"] == "assistant":
        consolidated.insert(0, {"role": "user", "content": "Continue."})

    body: dict[str, Any] = {
        "model": "",
        "max_tokens": _anthropic_max_tokens(),
        "messages": consolidated,
        "temperature": 0.1,
        "top_p": 0.9,
    }
    if system_chunks:
        body["system"] = "\n\n".join(system_chunks)
    if expect_json:
        body["system"] = (
            f"{body['system']}\n\nRespond with only a JSON object."
            if body.get("system")
            else "Respond with only a JSON object."
        )
    return body


class AnthropicClient(BaseHTTPLLMClient):
    ANTHROPIC_MESSAGES_URL = "https://api.anthropic.com/v1/messages"

    def __init__(self, api_key: str, model: str) -> None:
        super().__init__()
        self.api_key = api_key.strip()
        self.model = model.strip()

    def _build_request(
        self, messages: list[dict[str, Any]], expect_json: bool
    ) -> dict[str, Any]:
        body = messages_to_anthropic_body(messages, expect_json=expect_json)
        body["model"] = self.model
        return {
            "url": self.ANTHROPIC_MESSAGES_URL,
            "json": body,
            "headers": {
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
        }

    def _extract_text(self, data: dict[str, Any]) -> str:
        try:
            return str(data["content"][0]["text"])
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMAPIError(502, json.dumps(data)[:800]) from exc

    def _timeout_message(self, wall_s: float) -> str:
        return (
            f"Anthropic HTTP timeout after {wall_s}s "
            "(check outbound HTTPS to api.anthropic.com, proxy, or firewall)."
        )
