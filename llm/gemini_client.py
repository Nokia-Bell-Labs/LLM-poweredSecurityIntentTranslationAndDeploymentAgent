"""
Google AI Studio (Generative Language API) async client.

Uses httpx only — same stack as OllamaClient. API key from AI Studio, not Vertex.
"""

from __future__ import annotations

import json
from typing import Any

from helpers.exceptions import LLMAPIError
from llm.base import BaseHTTPLLMClient

GEMINI_API_ROOT = "https://generativelanguage.googleapis.com/v1beta"


def messages_to_gemini_body(
    messages: list[dict[str, Any]], *, expect_json: bool
) -> dict[str, Any]:
    """Map OpenAI-style chat messages to Gemini generateContent JSON body."""
    system_chunks: list[str] = []
    contents: list[dict[str, Any]] = []

    for m in messages:
        role = m.get("role")
        content = m.get("content", "")
        text = content if isinstance(content, str) else str(content)
        if role == "system":
            system_chunks.append(text)
        elif role == "user":
            contents.append({"role": "user", "parts": [{"text": text}]})
        elif role == "assistant":
            contents.append({"role": "model", "parts": [{"text": text}]})
        else:
            contents.append({"role": "user", "parts": [{"text": text}]})

    body: dict[str, Any] = {
        "contents": contents,
        "generationConfig": {
            "temperature": 0.1,
            "topP": 0.9,
        },
    }
    if system_chunks:
        body["systemInstruction"] = {
            "parts": [{"text": "\n\n".join(system_chunks)}],
        }
    if expect_json:
        body["generationConfig"]["responseMimeType"] = "application/json"
    return body


def extract_gemini_text(data: dict[str, Any]) -> str:
    candidates = data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise LLMAPIError(502, json.dumps(data)[:800])
    first = candidates[0]
    if not isinstance(first, dict):
        raise LLMAPIError(502, "Invalid candidates[0] shape")
    content = first.get("content")
    if not isinstance(content, dict):
        raise LLMAPIError(502, "Missing content in candidate")
    parts = content.get("parts")
    if not isinstance(parts, list):
        return ""
    texts: list[str] = []
    for p in parts:
        if isinstance(p, dict) and "text" in p:
            texts.append(str(p["text"]))
    return "".join(texts)


class GeminiStudioClient(BaseHTTPLLMClient):
    def __init__(self, api_key: str, model: str) -> None:
        super().__init__()
        self.api_key = api_key.strip()
        self.model = model.strip()

    def _url(self, action: str) -> str:
        return f"{GEMINI_API_ROOT}/{action}"

    def _build_request(
        self, messages: list[dict[str, Any]], expect_json: bool
    ) -> dict[str, Any]:
        body = messages_to_gemini_body(messages, expect_json=expect_json)
        return {
            "url": self._url(f"models/{self.model}:generateContent"),
            "json": body,
            "headers": {"x-goog-api-key": self.api_key},
        }

    def _extract_text(self, data: dict[str, Any]) -> str:
        return extract_gemini_text(data)

    def _timeout_message(self, wall_s: float) -> str:
        return (
            f"Gemini HTTP timeout after {wall_s}s "
            "(check outbound HTTPS to generativelanguage.googleapis.com, proxy, or firewall)."
        )
