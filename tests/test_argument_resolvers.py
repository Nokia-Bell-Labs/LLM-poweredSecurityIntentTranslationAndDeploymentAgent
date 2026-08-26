"""Tests for manifest-driven argument resolvers."""

from __future__ import annotations

import os

import pytest
from django.test import override_settings

from tools.argument_resolvers import inject_rollback_pre_state, resolve_tool_arguments


def test_resolve_chmod_permission_changes(tmp_path):
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    file_path = sandbox / "file.txt"
    file_path.write_text("content")
    os.chmod(file_path, 0o644)

    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=str(sandbox)):
        args, original = resolve_tool_arguments(
            "chmod",
            {
                "path": str(file_path),
                "permission_changes": [
                    {"who": "owner", "permission": "write", "action": "deny"}
                ],
            },
        )

    assert original == "644"
    assert "permission_changes" not in args
    assert args["mode"]


def test_inject_chmod_rollback_uses_original_mode(tmp_path):
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    file_path = sandbox / "file.txt"
    file_path.write_text("content")

    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=str(sandbox)):
        rb_args = inject_rollback_pre_state(
            "chmod",
            {"path": str(file_path), "mode": "600"},
            "chmod",
            {"path": str(file_path), "mode": "000"},
            original_mode="644",
        )

    assert rb_args["mode"] == "644"
