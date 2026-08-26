"""Tests for build_client() factory without Django settings."""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from llm.client import OllamaClient, build_client
from llm.gemini_client import GeminiStudioClient
from llm.openai_client import OpenAIClient
from llm.anthropic_client import AnthropicClient


def test_build_client_gemini_requires_key():
    with patch.dict(os.environ, {"GOOGLE_AI_API_KEY": "", "GEMINI_API_KEY": ""}, clear=False):
        with pytest.raises(ValueError, match="GOOGLE_AI_API_KEY"):
            build_client("gemini")


def test_build_client_gemini_with_key():
    with patch.dict(
        os.environ,
        {"GOOGLE_AI_API_KEY": "test-key", "GEMINI_MODEL": "gemini-3.1-flash-lite"},
        clear=False,
    ):
        client = build_client("gemini")
    assert isinstance(client, GeminiStudioClient)
    assert client.model == "gemini-3.1-flash-lite"


def test_build_client_gemini_model_override():
    with patch.dict(os.environ, {"GOOGLE_AI_API_KEY": "test-key"}, clear=False):
        client = build_client("gemini", model="custom-gemini")
    assert client.model == "custom-gemini"


def test_build_client_openai_requires_key():
    with patch.dict(os.environ, {"OPENAI_API_KEY": ""}, clear=False):
        with pytest.raises(ValueError, match="OPENAI_API_KEY"):
            build_client("openai")


def test_build_client_openai_with_key():
    with patch.dict(
        os.environ,
        {"OPENAI_API_KEY": "sk-test", "OPENAI_MODEL": "gpt-4o"},
        clear=False,
    ):
        client = build_client("openai")
    assert isinstance(client, OpenAIClient)
    assert client.model == "gpt-4o"


def test_build_client_anthropic_requires_key():
    with patch.dict(os.environ, {"ANTHROPIC_API_KEY": ""}, clear=False):
        with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
            build_client("anthropic")


def test_build_client_anthropic_with_key():
    with patch.dict(
        os.environ,
        {
            "ANTHROPIC_API_KEY": "sk-ant-test",
            "ANTHROPIC_MODEL": "claude-3-5-sonnet-20240620",
        },
        clear=False,
    ):
        client = build_client("anthropic")
    assert isinstance(client, AnthropicClient)
    assert client.model == "claude-3-5-sonnet-20240620"


def test_build_client_ollama():
    with patch.dict(
        os.environ,
        {"OLLAMA_BASE_URL": "http://localhost:11434", "OLLAMA_MODEL": "gemma4:latest"},
        clear=False,
    ):
        client = build_client("ollama")
    assert isinstance(client, OllamaClient)
    assert client.model == "gemma4:latest"
    assert client.base_url == "http://localhost:11434"


def test_build_client_unknown_provider():
    with pytest.raises(ValueError, match="Unknown LLM_PROVIDER"):
        build_client("unknown")
