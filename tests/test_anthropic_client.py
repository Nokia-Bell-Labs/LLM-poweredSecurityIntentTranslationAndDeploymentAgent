"""Tests for Anthropic message mapping, response parsing, and get_client() factory."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from django.core.exceptions import ImproperlyConfigured
from django.test import override_settings

from helpers.exceptions import LLMAPIError
from llm.anthropic_client import AnthropicClient, messages_to_anthropic_body
from llm.base import RETRY_JSON_USER_MESSAGE
from llm.client import get_client


@pytest.fixture(autouse=True)
def _reset_llm_client_singleton():
    import llm.client as cm

    prev = cm._client
    cm._client = None
    yield
    cm._client = prev


def test_messages_to_anthropic_system_extraction():
    body = messages_to_anthropic_body(
        [
            {"role": "system", "content": "You are an expert."},
            {"role": "user", "content": "Hello"},
        ],
        expect_json=False,
    )
    assert body["system"] == "You are an expert."
    assert body["messages"] == [{"role": "user", "content": "Hello"}]
    assert body["max_tokens"] > 0


def test_messages_consolidate_adjacent_user_messages():
    body = messages_to_anthropic_body(
        [
            {"role": "user", "content": "First"},
            {"role": "user", "content": "Second"},
        ],
        expect_json=False,
    )
    assert body["messages"] == [{"role": "user", "content": "First\n\nSecond"}]


def test_messages_consolidate_retry_json_user_message():
    body = messages_to_anthropic_body(
        [
            {"role": "user", "content": "Give JSON"},
            RETRY_JSON_USER_MESSAGE,
        ],
        expect_json=False,
    )
    assert len(body["messages"]) == 1
    assert body["messages"][0]["role"] == "user"
    assert "Give JSON" in body["messages"][0]["content"]
    assert "valid JSON" in body["messages"][0]["content"]


def test_messages_prepends_user_when_starting_with_assistant():
    body = messages_to_anthropic_body(
        [{"role": "assistant", "content": "Prior answer"}],
        expect_json=False,
    )
    assert body["messages"][0] == {"role": "user", "content": "Continue."}
    assert body["messages"][1] == {"role": "assistant", "content": "Prior answer"}


def test_expect_json_adds_system_instruction():
    body = messages_to_anthropic_body(
        [{"role": "user", "content": "x"}],
        expect_json=True,
    )
    assert body["system"] == "Respond with only a JSON object."


def test_expect_json_appends_to_existing_system():
    body = messages_to_anthropic_body(
        [
            {"role": "system", "content": "Base prompt"},
            {"role": "user", "content": "x"},
        ],
        expect_json=True,
    )
    assert body["system"].startswith("Base prompt")
    assert "JSON object" in body["system"]


def test_extract_text_happy_path():
    client = AnthropicClient(api_key="k", model="claude-3-5-sonnet-20240620")
    text = client._extract_text({"content": [{"text": '{"ok": true}'}]})
    assert json.loads(text) == {"ok": True}


def test_extract_text_malformed_raises():
    client = AnthropicClient(api_key="k", model="claude-3-5-sonnet-20240620")
    with pytest.raises(LLMAPIError):
        client._extract_text({"content": []})


def test_build_request_headers_and_model():
    client = AnthropicClient(api_key="secret", model="claude-3-5-sonnet-20240620")
    req = client._build_request([{"role": "user", "content": "hi"}], expect_json=False)
    assert req["url"] == AnthropicClient.ANTHROPIC_MESSAGES_URL
    assert req["headers"]["x-api-key"] == "secret"
    assert req["headers"]["anthropic-version"] == "2023-06-01"
    assert req["json"]["model"] == "claude-3-5-sonnet-20240620"


@pytest.mark.django_db
def test_get_client_anthropic_requires_key():
    with override_settings(LLM_PROVIDER="anthropic", ANTHROPIC_API_KEY=""):
        with pytest.raises(ImproperlyConfigured, match="ANTHROPIC_API_KEY"):
            get_client()


@pytest.mark.django_db
def test_get_client_anthropic_with_key():
    with override_settings(
        LLM_PROVIDER="anthropic",
        ANTHROPIC_API_KEY="test-key",
        ANTHROPIC_MODEL="claude-3-5-sonnet-20240620",
    ):
        c = get_client()
    assert isinstance(c, AnthropicClient)
    assert c.model == "claude-3-5-sonnet-20240620"


@pytest.mark.asyncio
async def test_anthropic_client_chat_json_success():
    client = AnthropicClient(api_key="k", model="claude-3-5-sonnet-20240620")
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "content": [{"text": '{"result": 42}'}],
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
    assert "secret" not in str(call.kwargs.get("headers", {}))
    assert call.kwargs["headers"]["x-api-key"] == "k"
    await client.close()
