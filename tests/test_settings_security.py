"""Security-related settings defaults and validation."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _run_settings_snippet(snippet: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    # These tests validate explicit/default environment behavior, independent
    # of a developer's local .env file.
    full_env = {
        "PYTHONPATH": str(ROOT),
        "PYTHON_DOTENV_DISABLED": "1",
        **env,
    }
    return subprocess.run(
        [sys.executable, "-c", snippet],
        env=full_env,
        capture_output=True,
        text=True,
        cwd=ROOT,
    )


def test_debug_defaults_to_false():
    proc = _run_settings_snippet(
        "import config.settings as s; print(s.DEBUG)",
        {"SECRET_KEY": "test-key"},
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "False"


def test_secret_key_required_when_debug_false():
    proc = _run_settings_snippet(
        "import config.settings",
        {"DJANGO_DEBUG": "false"},
    )
    assert proc.returncode != 0
    assert "SECRET_KEY" in proc.stderr


def test_secret_key_required_when_debug_true():
    proc = _run_settings_snippet(
        "import config.settings",
        {"DJANGO_DEBUG": "true"},
    )
    assert proc.returncode != 0
    assert "SECRET_KEY" in proc.stderr


def test_google_ai_api_key_defaults_empty():
    proc = _run_settings_snippet(
        "import config.settings as s; print(repr(s.GOOGLE_AI_API_KEY))",
        {"DJANGO_DEBUG": "true", "SECRET_KEY": "test-key"},
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "''"


def test_gemini_api_key_env_used_when_google_key_missing():
    proc = _run_settings_snippet(
        "import config.settings as s; print(s.GOOGLE_AI_API_KEY)",
        {
            "DJANGO_DEBUG": "true",
            "SECRET_KEY": "test-key",
            "GEMINI_API_KEY": "from-gemini-env",
        },
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "from-gemini-env"


def test_default_path_roots_exclude_base_dir():
    proc = _run_settings_snippet(
        "import config.settings as s; roots = [r.strip() for r in s._DEFAULT_PATH_ROOTS.split(',')]; print(str(s.BASE_DIR) in roots)",
        {"DJANGO_DEBUG": "true", "SECRET_KEY": "test-key"},
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "False"
