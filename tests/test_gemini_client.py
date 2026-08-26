"""Tests for Gemini message mapping, response parsing, and get_client() factory."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from django.core.exceptions import ImproperlyConfigured
from django.test import override_settings

from llm.client import OllamaClient, get_client
from llm.gemini_client import (
    GeminiStudioClient,
    extract_gemini_text,
    messages_to_gemini_body,
)
from helpers.exceptions import LLMAPIError


@pytest.fixture(autouse=True)
def _reset_llm_client_singleton():
    import llm.client as cm

    prev = cm._client
    cm._client = None
    yield
    cm._client = prev


def test_messages_to_gemini_system_and_user():
    body = messages_to_gemini_body(
        [
            {"role": "system", "content": "You are an expert."},
            {"role": "user", "content": "Hello"},
        ],
        expect_json=False,
    )
    assert body["systemInstruction"]["parts"][0]["text"] == "You are an expert."
    assert body["contents"] == [{"role": "user", "parts": [{"text": "Hello"}]}]
    assert "responseMimeType" not in body["generationConfig"]


def test_messages_assistant_maps_to_model():
    body = messages_to_gemini_body(
        [
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": "A"},
        ],
        expect_json=False,
    )
    assert body["contents"][0]["role"] == "user"
    assert body["contents"][1]["role"] == "model"
    assert body["contents"][1]["parts"][0]["text"] == "A"


def test_expect_json_sets_response_mime():
    body = messages_to_gemini_body(
        [{"role": "user", "content": "x"}],
        expect_json=True,
    )
    assert body["generationConfig"]["responseMimeType"] == "application/json"


def test_unknown_role_treated_as_user():
    body = messages_to_gemini_body(
        [{"role": "tool", "content": "z"}],
        expect_json=False,
    )
    assert body["contents"][0]["role"] == "user"


def test_extract_gemini_text_joins_parts():
    text = extract_gemini_text(
        {
            "candidates": [
                {
                    "content": {
                        "parts": [{"text": '{"ok":'}, {"text": "true}"}],
                    },
                },
            ],
        },
    )
    assert json.loads(text) == {"ok": True}


def test_extract_gemini_text_empty_candidates_raises():
    with pytest.raises(LLMAPIError):
        extract_gemini_text({"candidates": []})


@pytest.mark.django_db
def test_get_client_returns_ollama_when_provider_ollama():
    with override_settings(LLM_PROVIDER="ollama"):
        c = get_client()
    assert isinstance(c, OllamaClient)


@pytest.mark.django_db
def test_get_client_gemini_requires_key():
    with override_settings(LLM_PROVIDER="gemini", GOOGLE_AI_API_KEY=""):
        with pytest.raises(ImproperlyConfigured, match="GOOGLE_AI_API_KEY"):
            get_client()


@pytest.mark.django_db
def test_get_client_gemini_with_key():
    with override_settings(
        LLM_PROVIDER="gemini",
        GOOGLE_AI_API_KEY="test-key",
        GEMINI_MODEL="gemini-3.1-flash-lite",
    ):
        c = get_client()
    assert isinstance(c, GeminiStudioClient)
    assert c.model == "gemini-3.1-flash-lite"


@pytest.mark.asyncio
async def test_gemini_client_chat_json_success():
    client = GeminiStudioClient(api_key="k", model="gemini-3.1-flash-lite")
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "candidates": [
            {"content": {"parts": [{"text": '{"result": 42}'}]}},
        ],
    }
    with patch.object(
        client._client,
        "post",
        new_callable=AsyncMock,
        return_value=mock_response,
    ) as mock_post:
        out = await client.chat(
            [{"role": "user", "content": "return json"}],
            expect_json=True,
        )
    assert json.loads(out) == {"result": 42}
    call = mock_post.await_args
    assert "key=" not in call.kwargs["url"]
    assert call.kwargs["headers"] == {"x-goog-api-key": "k"}
    await client.close()


def test_gemini_url_excludes_api_key():
    client = GeminiStudioClient(api_key="secret-key", model="gemini-3.1-flash-lite")
    assert "secret-key" not in client._url("models/test:generateContent")
    assert "key=" not in client._url("models/test:generateContent")
