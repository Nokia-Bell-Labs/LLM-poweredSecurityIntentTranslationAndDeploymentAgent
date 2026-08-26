"""Tests for the YAML-manifest common tool invoker."""

from __future__ import annotations

import os
import pwd
import shutil

import pytest
from django.test import override_settings

from tools.common_invoker import invoke
from tools.fs_tools import _mode_octal


@pytest.fixture
def sandbox_file(tmp_path):
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    file_path = sandbox / "chmod_test.txt"
    file_path.write_text("content")
    return sandbox, file_path


def test_invoke_chmod_symbolic_clears_owner_write_only(tmp_path, sandbox_file):
    if shutil.which("chmod") is None:
        pytest.skip("chmod binary not available")

    sandbox, file_path = sandbox_file
    os.chmod(file_path, 0o755)

    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=str(sandbox)):
        result = invoke("chmod", path=str(file_path), mode="u-w")

    assert result["success"] is True
    mode = _mode_octal(os.stat(file_path).st_mode)
    assert mode == "555"


def test_invoke_chmod_octal_fallback(tmp_path, sandbox_file):
    sandbox, file_path = sandbox_file
    os.chmod(file_path, 0o755)

    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=str(sandbox)):
        result = invoke("chmod", path=str(file_path), mode="644")

    assert result["success"] is True
    mode = _mode_octal(os.stat(file_path).st_mode)
    assert mode == "644"


def test_invoke_chmod_rejects_flag_injection_as_invalid_octal(tmp_path, sandbox_file):
    sandbox, file_path = sandbox_file
    os.chmod(file_path, 0o755)

    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=str(sandbox)):
        result = invoke("chmod", path=str(file_path), mode="-R")

    assert result["success"] is False
    assert "Invalid octal mode" in (result["error"] or "")
    assert _mode_octal(os.stat(file_path).st_mode) == "755"


def test_invoke_chmod_rejects_reference_injection_as_invalid_octal(tmp_path, sandbox_file):
    sandbox, file_path = sandbox_file
    os.chmod(file_path, 0o755)

    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=str(sandbox)):
        result = invoke("chmod", path=str(file_path), mode="--reference=/etc/passwd")

    assert result["success"] is False
    assert "Invalid octal mode" in (result["error"] or "")
    assert _mode_octal(os.stat(file_path).st_mode) == "755"


def test_invoke_chmod_symbolic_preserves_acl_mask(tmp_path, sandbox_file):
    for binary in ("chmod", "setfacl", "getfacl"):
        if shutil.which(binary) is None:
            pytest.skip(f"{binary} binary not available")

    sandbox, file_path = sandbox_file
    username = pwd.getpwuid(os.getuid()).pw_name
    os.chmod(file_path, 0o664)

    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=str(sandbox)):
        acl_result = invoke(
            "setfacl",
            path=str(file_path),
            acl_spec=f"u:{username}:rwx,m::r--",
        )
        assert acl_result["success"] is True

        before = invoke("getfacl", path=str(file_path))
        assert before["success"] is True
        before_mask = next(
            line
            for line in before["stdout"].splitlines()
            if line.strip().startswith("mask::")
        )

        chmod_result = invoke("chmod", path=str(file_path), mode="u-w")
        assert chmod_result["success"] is True

        after = invoke("getfacl", path=str(file_path))
        assert after["success"] is True
        after_mask = next(
            line
            for line in after["stdout"].splitlines()
            if line.strip().startswith("mask::")
        )

    assert after_mask == before_mask == "mask::r--"
    user_line = next(
        line
        for line in after["stdout"].splitlines()
        if line.strip().startswith("user::")
    )
    assert user_line == "user::r--"


@pytest.mark.parametrize(
    "tool_id",
    ["chmod", "chown", "setfacl", "getfacl"],
)
def test_invoke_dispatches_all_manifest_kinds(tool_id):
    from tools.tool_docs import get_invoke_spec

    spec = get_invoke_spec(tool_id)
    assert spec is not None
    assert spec["kind"] == tool_id
