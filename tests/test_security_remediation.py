from __future__ import annotations

import os
import pwd
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from django.core.exceptions import ImproperlyConfigured
from django.test import RequestFactory
from django.test import override_settings
from django.utils.html import conditional_escape

from helpers.exceptions import SecurityError
from llm.output_parser import (
    validate_mapping_paths,
    parse_json_response,
    validate_tool_arguments,
    validate_tool_mappings,
)
from modules.task_deployment import TaskDeploymentModule, execution_plan_digest
from models.irm import AssociatedTask, IRM, IRMMetadata, IntentAction, TaskType
from tools.common_invoker import invoke
from tools.fs_tools import validate_path_configuration
from tools.registry import WhitelistRegistry
from apps.intents.session_views import _require_post_json


def test_mapping_path_must_exactly_match_intent_allowlist(tmp_path: Path):
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    approved = sandbox / "approved.txt"
    substituted = sandbox / "substituted.txt"
    approved.write_text("approved")
    substituted.write_text("substituted")
    mapping = {
        "arguments": {"path": str(substituted), "mode": "600"},
        "rollback_arguments": {"path": str(substituted), "mode": "644"},
    }
    with override_settings(
        SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=str(sandbox)
    ):
        with pytest.raises(SecurityError, match="not authorized"):
            validate_mapping_paths(mapping, {str(approved)})


def test_rollback_path_must_match_primary(tmp_path: Path):
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    first = sandbox / "first.txt"
    second = sandbox / "second.txt"
    first.write_text("first")
    second.write_text("second")
    mapping = {
        "arguments": {"path": str(first), "mode": "600"},
        "rollback_arguments": {"path": str(second), "mode": "644"},
    }
    with override_settings(
        SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=str(sandbox)
    ):
        with pytest.raises(SecurityError, match="must match"):
            validate_mapping_paths(mapping, {str(first), str(second)})


def test_tool_arguments_reject_unknown_fields():
    with pytest.raises(SecurityError, match="Invalid arguments"):
        validate_tool_arguments(
            "chmod", {"path": "/srv/data/file", "mode": "600", "recursive": True}
        )


def test_tool_mapping_ids_must_exactly_match(monkeypatch):
    registry = WhitelistRegistry()
    monkeypatch.setattr("llm.output_parser.get_registry", lambda: registry)
    data = {
        "tool_mappings": [
            {
                "task_id": "unexpected",
                "tool_id": "chmod",
                "arguments": {"path": "/srv/data/file", "mode": "600"},
            }
        ],
        "unmappable_tasks": [],
    }
    with pytest.raises(SecurityError, match="do not match"):
        validate_tool_mappings(data, expected_task_ids={"expected"})


def test_removed_account_tools_are_not_registered():
    registry = WhitelistRegistry()
    for tool in ("groupadd", "groupdel", "usermod_addgroup", "usermod_removegroup"):
        assert not registry.is_allowed(tool)
        assert registry.get_executable(tool) is None


@pytest.mark.parametrize(
    "tool_call",
    [
        lambda path: invoke("chmod", path=path, mode="600"),
        lambda path: invoke("chown", path=path, owner=pwd.getpwuid(os.getuid()).pw_name),
        lambda path: invoke("getfacl", path=path),
        lambda path: invoke("setfacl", path=path, acl_spec="u::rw-"),
    ],
    ids=["chmod", "chown", "getfacl", "setfacl"],
)
def test_descriptor_open_rejects_final_symlink(tmp_path: Path, tool_call):
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("outside")
    os.chmod(outside, 0o644)
    link = sandbox / "link.txt"
    link.symlink_to(outside)

    with override_settings(
        SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=str(sandbox)
    ):
        result = tool_call(str(link))

    assert result["success"] is False
    assert oct(outside.stat().st_mode & 0o777) == "0o644"


@pytest.mark.parametrize(
    "tool_call",
    [
        lambda path: invoke("chmod", path=path, mode="600"),
        lambda path: invoke("chown", path=path, owner=pwd.getpwuid(os.getuid()).pw_name),
        lambda path: invoke("getfacl", path=path),
        lambda path: invoke("setfacl", path=path, acl_spec="u::rw-"),
    ],
    ids=["chmod", "chown", "getfacl", "setfacl"],
)
def test_descriptor_open_rejects_symlinked_ancestor(tmp_path: Path, tool_call):
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside = outside_dir / "file.txt"
    outside.write_text("outside")
    os.chmod(outside, 0o644)
    (sandbox / "redirect").symlink_to(outside_dir, target_is_directory=True)

    with override_settings(
        SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=str(sandbox)
    ):
        result = tool_call(str(sandbox / "redirect" / "file.txt"))

    assert result["success"] is False
    assert oct(outside.stat().st_mode & 0o777) == "0o644"


def test_allowed_roots_must_be_inside_sandbox(tmp_path: Path):
    sandbox = tmp_path / "sandbox"
    outside = tmp_path / "outside"
    sandbox.mkdir()
    outside.mkdir()
    with override_settings(
        SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=str(outside)
    ):
        with pytest.raises(ImproperlyConfigured):
            validate_path_configuration()


def test_execution_plan_digest_detects_mutation():
    original = [{"task_id": "t1", "tool_id": "chmod", "arguments": ["/x", "600"]}]
    changed = [{"task_id": "t1", "tool_id": "chmod", "arguments": ["/x", "777"]}]
    assert execution_plan_digest(original) != execution_plan_digest(changed)


@pytest.mark.asyncio
async def test_approved_filesystem_change_and_rollback_use_same_authorization(tmp_path: Path):
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    target = sandbox / "target.txt"
    target.write_text("data", encoding="utf-8")
    os.chmod(target, 0o644)
    rollback = AssociatedTask(
        task_id="rollback-1",
        tool="chmod",
        arguments=[str(target), "644"],
        task_type=TaskType.rollback,
    )
    primary = AssociatedTask(
        task_id="primary-1",
        tool="chmod",
        arguments=[str(target), "600"],
        rollback_tasks=[rollback.task_id],
    )
    irm = IRM(
        intent_id="intent-e2e",
        action=IntentAction.allow,
        owner="tester",
        metadata=IRMMetadata(raw_intent_in_NL=f"Restrict {target}"),
        associated_tasks=[primary, rollback],
    )
    deployer = TaskDeploymentModule(MagicMock(), WhitelistRegistry())

    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=str(sandbox)):
        deployer.prepare_for_execution(irm, authorized_paths={str(target)})
        result = await deployer.execute_intent(irm, authorized_paths={str(target)})
        assert result["status"] == "success"
        assert target.stat().st_mode & 0o777 == 0o600
        rollback_result = await deployer.execute_rollback(
            irm,
            [{"task_id": primary.task_id, "tool_id": "chmod", "arguments": [str(target), "644"]}],
        )

    assert rollback_result["status"] == "success"
    assert target.stat().st_mode & 0o777 == 0o644


def test_active_intents_renderer_does_not_build_rows_with_inner_html():
    for script in ("active.js", "session.js", "audit.js"):
        source = Path("static/js", script).read_text(encoding="utf-8")
        assert ".innerHTML" not in source
        assert "textContent" in source
        assert "createElement" in source


@pytest.mark.parametrize(
    "payload",
    [
        '\" onmouseover=\"alert(1)',
        "' onclick='alert(1)",
        "&quot; autofocus onfocus=alert(1)",
        "</div><script>alert(1)</script>",
    ],
)
def test_identifier_data_attributes_escape_xss_payloads(payload: str):
    from apps.ui.views import AuditView, SessionView

    request = RequestFactory().get("/")
    session = SessionView.as_view()(request, session_id=payload)
    session.render()
    audit = AuditView.as_view()(request, intent_id=payload)
    audit.render()
    escaped = conditional_escape(payload)
    assert escaped in session.content.decode("utf-8")
    assert escaped in audit.content.decode("utf-8")
    assert payload not in session.content.decode("utf-8")
    assert payload not in audit.content.decode("utf-8")


def test_json_request_must_be_bounded_object():
    factory = RequestFactory()
    array_request = factory.post("/api/test", data="[]", content_type="application/json")
    data, error = _require_post_json(array_request)
    assert data is None
    assert error is not None and error.status_code == 400

    with override_settings(MAX_JSON_BODY_BYTES=8):
        large_request = factory.post(
            "/api/test", data='{"value":"too-large"}', content_type="application/json"
        )
        data, error = _require_post_json(large_request)
    assert data is None
    assert error is not None and error.status_code == 413


def test_llm_response_size_limit():
    with override_settings(MAX_LLM_RESPONSE_BYTES=4096):
        with pytest.raises(Exception, match="size limit"):
            parse_json_response('{"value":"' + ("x" * 5000) + '"}')


def test_identifier_templates_do_not_embed_inline_javascript():
    session_template = Path("templates/ui/session.html").read_text(encoding="utf-8")
    audit_template = Path("templates/ui/audit.html").read_text(encoding="utf-8")
    index_template = Path("templates/ui/index.html").read_text(encoding="utf-8")
    assert 'const SESSION_ID = "{{ session_id }}"' not in session_template
    assert 'const INTENT_ID = "{{ intent_id }}"' not in audit_template
    assert "submitBtn.addEventListener" not in index_template
