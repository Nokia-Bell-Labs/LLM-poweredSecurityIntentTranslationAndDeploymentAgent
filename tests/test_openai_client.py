"""Tests for OpenAI client request mapping, response parsing, and get_client() factory."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from django.core.exceptions import ImproperlyConfigured
from django.test import override_settings

from helpers.exceptions import LLMAPIError
from llm.client import get_client
from llm.openai_client import OpenAIClient


@pytest.fixture(autouse=True)
def _reset_llm_client_singleton():
    import llm.client as cm

    prev = cm._client
    cm._client = None
    yield
    cm._client = prev


def test_build_request_includes_auth_header():
    client = OpenAIClient(api_key="test-key", model="gpt-4o")
    req = client._build_request([{"role": "user", "content": "hi"}], expect_json=False)
    assert req["url"] == OpenAIClient.OPENAI_CHAT_URL
    assert req["headers"] == {"Authorization": "Bearer test-key"}
    assert req["json"]["model"] == "gpt-4o"
    assert req["json"]["messages"] == [{"role": "user", "content": "hi"}]
    assert "response_format" not in req["json"]


def test_build_request_json_mode():
    client = OpenAIClient(api_key="k", model="gpt-4o")
    req = client._build_request([{"role": "user", "content": "json"}], expect_json=True)
    assert req["json"]["response_format"] == {"type": "json_object"}


def test_extract_text_happy_path():
    client = OpenAIClient(api_key="k", model="gpt-4o")
    text = client._extract_text(
        {"choices": [{"message": {"content": '{"ok": true}'}}]}
    )
    assert json.loads(text) == {"ok": True}


def test_extract_text_malformed_raises():
    client = OpenAIClient(api_key="k", model="gpt-4o")
    with pytest.raises(LLMAPIError):
        client._extract_text({"choices": []})


@pytest.mark.django_db
def test_get_client_openai_requires_key():
    with override_settings(LLM_PROVIDER="openai", OPENAI_API_KEY=""):
        with pytest.raises(ImproperlyConfigured, match="OPENAI_API_KEY"):
            get_client()


@pytest.mark.django_db
def test_get_client_openai_with_key():
    with override_settings(
        LLM_PROVIDER="openai",
        OPENAI_API_KEY="test-key",
        OPENAI_MODEL="gpt-4o",
    ):
        c = get_client()
    assert isinstance(c, OpenAIClient)
    assert c.model == "gpt-4o"


@pytest.mark.asyncio
async def test_openai_client_chat_json_success():
    client = OpenAIClient(api_key="k", model="gpt-4o")
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "choices": [{"message": {"content": '{"result": 42}'}}],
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
    assert "Bearer" not in call.kwargs["url"]
    assert call.kwargs["headers"] == {"Authorization": "Bearer k"}
    await client.close()
