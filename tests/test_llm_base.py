"""Tests for shared LLM base utilities."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest
from django.test import override_settings

from helpers.exceptions import LLMAPIError
from llm.base import enforce_response_size


def test_enforce_response_size_within_limit():
    assert enforce_response_size("hello") == "hello"


def test_enforce_response_size_raises_when_exceeds_django_setting():
    with override_settings(MAX_LLM_RESPONSE_BYTES=4096):
        with pytest.raises(LLMAPIError, match="size limit"):
            enforce_response_size("x" * 5000)


def test_enforce_response_size_without_django_settings_module():
    script = textwrap.dedent(
        """
        import os
        import sys

        os.environ.pop("DJANGO_SETTINGS_MODULE", None)
        os.environ["MAX_LLM_RESPONSE_BYTES"] = "4096"

        from llm.base import enforce_response_size
        from helpers.exceptions import LLMAPIError

        assert enforce_response_size("ok") == "ok"
        try:
            enforce_response_size("x" * 5000)
        except LLMAPIError:
            sys.exit(0)
        sys.exit(1)
        """
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("DJANGO_SETTINGS_MODULE", "MAX_LLM_RESPONSE_BYTES")
    }
    env["PYTHONPATH"] = os.path.dirname(os.path.dirname(__file__))
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=os.path.dirname(os.path.dirname(__file__)),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout
