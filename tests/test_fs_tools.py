"""Tests for filesystem sandbox path enforcement."""

from __future__ import annotations

from pathlib import Path

import pytest
from django.conf import settings
from django.test import override_settings

from llm.output_parser import sanitize_arguments
from helpers.exceptions import SandboxViolationError
from tools.fs_tools import _validate_sandbox_path


def test_sanitize_allows_test_folder_path():
    test_path = str(settings.TEST_SANDBOX_DIR / "test_file.txt")
    sanitize_arguments("chmod", {"path": test_path, "mode": "644"})


def test_validate_sandbox_path_allows_test_folder():
    test_path = settings.TEST_SANDBOX_DIR / "test_file.txt"
    validated = _validate_sandbox_path(str(test_path))
    assert validated == test_path.resolve()


def test_validate_sandbox_path_allows_nested_subfolder(tmp_path):
    sandbox = tmp_path / "sandbox"
    nested = sandbox / "nested"
    nested.mkdir(parents=True)
    file_path = nested / "file.txt"
    file_path.write_text("")

    with override_settings(SANDBOX_ROOT=f"/opt/sandbox,{sandbox}"):
        validated = _validate_sandbox_path(str(file_path))
        assert validated == file_path.resolve()


def test_validate_sandbox_path_allows_opt_sandbox_root(tmp_path):
    opt_sandbox = tmp_path / "opt_sandbox"
    opt_sandbox.mkdir()
    file_path = opt_sandbox / "data.txt"
    file_path.write_text("")

    with override_settings(SANDBOX_ROOT=f"/opt/sandbox,{opt_sandbox}"):
        validated = _validate_sandbox_path(str(file_path))
        assert validated == file_path.resolve()


def test_validate_sandbox_path_rejects_outside_roots(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    file_path = outside / "secret.txt"
    file_path.write_text("")
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()

    with override_settings(SANDBOX_ROOT=str(sandbox)):
        with pytest.raises(SandboxViolationError):
            _validate_sandbox_path(str(file_path))


def test_default_sandbox_roots_include_test_folder():
    roots = [
        p.strip()
        for p in settings.SANDBOX_ROOT.split(",")
        if p.strip()
    ]
    test_folder = str(settings.TEST_SANDBOX_DIR)
    assert "/opt/sandbox" in roots
    assert test_folder in roots


def test_default_allowed_paths_include_test_folder():
    prefixes = [
        p.strip()
        for p in settings.ALLOWED_PATHS.split(",")
        if p.strip()
    ]
    assert str(settings.TEST_SANDBOX_DIR) in prefixes


@pytest.fixture
def sandbox_file(tmp_path):
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    file_path = sandbox / "chmod_test.txt"
    file_path.write_text("content")
    return sandbox, file_path


def test_sanitize_allows_symbolic_mode(tmp_path, sandbox_file):
    sandbox, file_path = sandbox_file
    with override_settings(SANDBOX_ROOT=str(sandbox)):
        sanitize_arguments(
            "chmod",
            {"path": str(file_path), "mode": "g-w,u-w"},
        )
