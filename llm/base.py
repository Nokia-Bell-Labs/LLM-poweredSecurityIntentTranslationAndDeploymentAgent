"""Shared LLM client typing, base HTTP client, and retry helpers for all backends."""

from __future__ import annotations

import abc
import json
import logging
import os
from typing import Any, Protocol, runtime_checkable

import httpx

from helpers.exceptions import LLMAPIError, LLMJSONError
from llm.debug_ndjson import dbg

logger = logging.getLogger(__name__)


def post_wall_timeout_s() -> float:
    """Max wall-clock seconds for one LLM HTTP POST (asyncio layer; see LLM_POST_WALL_TIMEOUT)."""
    raw = os.environ.get("LLM_POST_WALL_TIMEOUT", "120").strip()
    try:
        v = float(raw)
    except ValueError:
        return 120.0
    return max(5.0, min(v, 600.0))


def truncate_json_payload_for_log(payload: Any, *, max_chars: int = 8000) -> str:
    """Serialize payload for debug logging; cap length so terminals stay readable."""
    text = json.dumps(payload, ensure_ascii=False, default=str)
    if len(text) <= max_chars:
        return text
    return f"{text[: max_chars - 15]}…[truncated]"


def truncate_text_for_log(text: str, *, max_chars: int = 8000) -> str:
    """Trim long LLM response text for terminal logging."""
    if len(text) <= max_chars:
        return text
    return f"{text[: max_chars - 15]}…[truncated]"


def enforce_response_size(text: str) -> str:
    default = os.environ.get("MAX_LLM_RESPONSE_BYTES", "262144")
    maximum = 262144
    try:
        from django.conf import settings as django_settings
        from django.core.exceptions import ImproperlyConfigured

        if django_settings.configured:
            maximum = int(django_settings.MAX_LLM_RESPONSE_BYTES)
        else:
            maximum = int(default)
    except (ValueError, TypeError, ImproperlyConfigured):
        maximum = 262144
    maximum = max(4096, min(maximum, 1048576))
    if len(text.encode("utf-8")) > maximum:
        raise LLMAPIError(502, "LLM response exceeded the configured size limit")
    return text


RETRY_JSON_USER_MESSAGE: dict[str, str] = {
    "role": "user",
    "content": (
        "Your previous response was not valid JSON. Respond with only a JSON object. "
        "No text before or after the JSON object. No markdown."
    ),
}


@runtime_checkable
class LLMClient(Protocol):
    """Async chat used by IntentProcessingModule."""

    async def chat(
        self,
        messages: list[dict[str, Any]],
        expect_json: bool = False,
        max_retries: int = 3,
    ) -> str: ...

    async def close(self) -> None: ...


class BaseHTTPLLMClient(abc.ABC):
    """Shared httpx-based LLM client with retry, timeout, logging, and JSON validation."""

    model: str

    def __init__(self) -> None:
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=20.0, read=120.0, write=60.0, pool=10.0)
        )

    @abc.abstractmethod
    def _build_request(
        self, messages: list[dict[str, Any]], expect_json: bool
    ) -> dict[str, Any]:
        """Return kwargs for httpx post: at minimum url + json; optionally headers."""

    @abc.abstractmethod
    def _extract_text(self, data: dict[str, Any]) -> str: ...

    def _timeout_message(self, wall_s: float) -> str:
        return f"{self.__class__.__name__} HTTP timeout after {wall_s}s."

    def _dbg_location(self) -> str:
        return f"{self.__module__.replace('.', '/')}.py:{self.__class__.__name__}.chat"

    async def chat(
        self,
        messages: list[dict[str, Any]],
        expect_json: bool = False,
        max_retries: int = 3,
    ) -> str:
        working_messages = list(messages)
        last_raw = ""
        dbg_loc = self._dbg_location()

        for attempt in range(max_retries + 1):
            dbg(
                "E",
                dbg_loc,
                "chat_attempt_start",
                {
                    "attempt": attempt,
                    "expect_json": expect_json,
                    "msg_count": len(working_messages),
                },
            )
            req_kwargs = self._build_request(working_messages, expect_json)
            log_payload = req_kwargs.get("json", req_kwargs)
            logger.info(
                "%s request model=%s expect_json=%s attempt=%s/%s body=%s",
                self.__class__.__name__,
                self.model,
                expect_json,
                attempt,
                max_retries,
                truncate_json_payload_for_log(log_payload),
            )
            try:
                wall_s = post_wall_timeout_s()
                dbg(
                    "A",
                    dbg_loc,
                    "before_httpx_post",
                    {"attempt": attempt, "wall_s": wall_s, "timeout_mode": "httpx_per_request"},
                )
                response = await self._client.post(
                    **req_kwargs,
                    timeout=httpx.Timeout(wall_s),
                )
            except httpx.TimeoutException as exc:
                dbg(
                    "A",
                    dbg_loc,
                    "httpx_timeout",
                    {"attempt": attempt, "wall_s": wall_s, "detail": str(exc)[:200]},
                )
                raise LLMAPIError(408, self._timeout_message(wall_s)) from None
            except httpx.RequestError as exc:
                dbg(
                    "A",
                    dbg_loc,
                    "httpx_request_error",
                    {
                        "attempt": attempt,
                        "exc_type": type(exc).__name__,
                        "msg": str(exc)[:300],
                    },
                )
                raise

            dbg(
                "A",
                dbg_loc,
                "http_response",
                {"attempt": attempt, "status_code": response.status_code},
            )
            if response.status_code != 200:
                dbg(
                    "A",
                    dbg_loc,
                    "http_non_200",
                    {
                        "attempt": attempt,
                        "status_code": response.status_code,
                        "body_preview": (response.text or "")[:300],
                    },
                )
                raise LLMAPIError(response.status_code, response.text)

            data = response.json()
            content = enforce_response_size(self._extract_text(data))
            last_raw = content
            dbg(
                "B",
                dbg_loc,
                "extracted_content",
                {
                    "attempt": attempt,
                    "content_len": len(content),
                    "content_empty": len(content) == 0,
                },
            )
            logger.info(
                "%s response model=%s attempt=%s/%s chars=%s text=%s",
                self.__class__.__name__,
                self.model,
                attempt,
                max_retries,
                len(content),
                truncate_text_for_log(content),
            )

            if not expect_json:
                return content

            try:
                json.loads(content)
            except json.JSONDecodeError:
                if attempt >= max_retries:
                    raise LLMJSONError(last_raw)
                working_messages = list(working_messages) + [RETRY_JSON_USER_MESSAGE]
                continue

            return content

        raise LLMJSONError(last_raw)

    async def close(self) -> None:
        await self._client.aclose()
