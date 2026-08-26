"""HTML shell and ``/api/intents/*`` orchestration API."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from django.test import AsyncClient

from apps.core import container


@pytest.fixture(autouse=True)
def _clear_poc_stores():
    container.SESSION_STORE.clear()
    yield
    container.SESSION_STORE.clear()


def _clarify_result(
    *,
    is_clear: bool = True,
    clarification_question=None,
    conversation=None,
    understood_intent=None,
    resolved_dimensions=None,
    missing_dimensions=None,
    is_fully_satisfied: bool = False,
    is_partially_satisfied: bool = False,
    is_unsatisfiable: bool = False,
    satisfaction_message=None,
):
    return {
        "is_clear": is_clear,
        "clarification_question": clarification_question,
        "conversation": conversation if conversation is not None else [],
        "understood_intent": understood_intent,
        "resolved_dimensions": resolved_dimensions or {},
        "missing_dimensions": missing_dimensions or [],
        "is_fully_satisfied": is_fully_satisfied,
        "is_partially_satisfied": is_partially_satisfied,
        "is_unsatisfiable": is_unsatisfiable,
        "satisfaction_message": satisfaction_message,
    }


def test_status_payload_includes_irm_primary_tasks_nested():
    from apps.intents.session_views import _status_payload

    s = {
        "status": "irm_ready",
        "revision_count": 0,
        "irm": {
            "intent_id": "root",
            "associated_tasks": [],
            "sub_intents": [
                {
                    "intent_id": "child",
                    "associated_tasks": [
                        {
                            "task_id": "t1",
                            "tool": "chmod",
                            "task_type": "primary",
                            "rollback_tasks": [],
                        },
                    ],
                    "sub_intents": [],
                },
            ],
        },
    }
    p = _status_payload(s)
    assert len(p["irm_primary_tasks"]) == 1
    assert p["irm_primary_tasks"][0]["task_id"] == "t1"
    assert p["irm_primary_tasks"][0]["rollback_tool_id"] is None
    assert p["irm_primary_tasks"][0]["rollback_arguments"] == []


def test_status_payload_enriches_primary_tasks_with_rollback():
    from apps.intents.session_views import _status_payload

    s = {
        "status": "irm_ready",
        "revision_count": 0,
        "irm": {
            "intent_id": "root",
            "associated_tasks": [
                {
                    "task_id": "t1",
                    "tool": "chmod",
                    "arguments": ["/srv/data", "755"],
                    "task_type": "primary",
                    "rollback_tasks": ["t1_rollback"],
                },
                {
                    "task_id": "t1_rollback",
                    "tool": "chmod",
                    "arguments": ["644", "/srv/data"],
                    "task_type": "rollback",
                    "rollback_tasks": [],
                },
            ],
            "sub_intents": [],
        },
    }
    p = _status_payload(s)
    assert len(p["irm_primary_tasks"]) == 1
    pt = p["irm_primary_tasks"][0]
    assert pt["arguments"] == ["/srv/data", "755"]
    assert pt["rollback_tool_id"] == "chmod"
    assert pt["rollback_arguments"] == ["644", "/srv/data"]


def test_status_payload_includes_path_metadata():
    from apps.intents.session_views import _status_payload

    meta = [
        {
            "path": "/srv/*.txt",
            "is_wildcard": True,
            "files_covered": ["/srv/a.txt"],
            "total_count": 1,
        }
    ]
    s = {
        "status": "irm_ready",
        "revision_count": 0,
        "path_metadata": meta,
    }
    p = _status_payload(s)
    assert p["path_metadata"] == meta


@pytest.mark.django_db
@pytest.mark.asyncio
async def test_index_page_smoke():
    client = AsyncClient()
    response = await client.get("/")
    assert response.status_code == 200
    assert b"Filesystem Access Control" in response.content
    assert b"api.js" in response.content or b"/static/" in response.content


@pytest.mark.django_db
@pytest.mark.asyncio
async def test_session_status_unknown_returns_404():
    client = AsyncClient()
    response = await client.get("/api/intents/not-a-real-session/status/")
    assert response.status_code == 404


@pytest.mark.django_db
@pytest.mark.asyncio
async def test_session_status_clarifying_always_includes_clarification_fields():
    from uuid import uuid4

    from apps.intents.session_views import _status_payload

    sid = str(uuid4())
    container.session_put(
        sid,
        {
            "session_id": sid,
            "status": "clarifying",
            "clarification_question": None,
            "clarification_understood_intent": None,
            "clarification_round": 0,
            "revision_count": 0,
        },
    )
    s = container.session_get(sid)
    assert s is not None
    payload = _status_payload(s)
    assert payload["status"] == "clarifying"
    assert payload["clarification_question"] == ""
    assert payload["clarification_round"] == 1
    assert payload["understood_intent"] is None

    client = AsyncClient()
    response = await client.get(f"/api/intents/{sid}/status/")
    assert response.status_code == 200
    body = json.loads(response.content.decode())
    assert body["clarification_question"] == ""
    assert body["clarification_round"] == 1
    assert body["understood_intent"] is None


@pytest.mark.django_db
@pytest.mark.asyncio
async def test_session_status_clarifying_with_understood():
    from uuid import uuid4

    sid = str(uuid4())
    container.session_put(
        sid,
        {
            "session_id": sid,
            "status": "clarifying",
            "clarification_question": "Which path?",
            "clarification_understood_intent": "  user wants access  ",
            "clarification_round": 2,
            "revision_count": 0,
        },
    )
    client = AsyncClient()
    response = await client.get(f"/api/intents/{sid}/status/")
    assert response.status_code == 200
    body = json.loads(response.content.decode())
    assert body["clarification_question"] == "Which path?"
    assert body["clarification_round"] == 2
    assert body["understood_intent"] == "user wants access"


@pytest.mark.asyncio
async def test_execute_and_finalize_sets_failed_when_execute_raises():
    from models.irm import IRM, IRMMetadata, IntentAction
    from apps.intents.session_views import _execute_and_finalize

    session_id = "sess-exec-crash"
    irm = IRM(
        intent_id="intent-crash-1",
        action=IntentAction.allow,
        owner="user_01",
        metadata=IRMMetadata(raw_intent_in_NL="test"),
    )
    from modules.task_deployment import execution_plan_digest

    container.session_put(
        session_id,
        {
            "session_id": session_id,
            "intent_id": "intent-crash-1",
            "status": "executing",
            "irm": irm.to_full_dict(),
            "interaction_ids": {},
            "authorized_paths": [],
            "approval_plan_digest": execution_plan_digest([]),
        },
    )

    mock_deploy = MagicMock()
    mock_deploy.get_execution_queue.return_value = []
    mock_deploy.execute_intent = AsyncMock(
        side_effect=RuntimeError("unexpected executor failure"),
    )
    mock_ui = MagicMock()

    with (
        patch(
            "apps.intents.session_views.get_task_deployer",
            return_value=mock_deploy,
        ),
        patch(
            "apps.intents.session_views.get_user_interaction",
            return_value=mock_ui,
        ),
    ):
        await _execute_and_finalize(session_id)

    s = container.session_get(session_id)
    assert s is not None
    assert s["status"] == "failed"
    assert s["execution_report"]["failed_task"] == "execution"
    assert "unexpected executor failure" in s["execution_report"]["error"]
    mock_ui.notify_execution_failed.assert_called_once()


@pytest.mark.asyncio
async def test_pipeline_fails_on_unmappable_without_duplicate_notification():
    from uuid import uuid4

    from apps.intents.session_views import _run_clarify_then_process
    from helpers.exceptions import UnmappableTaskError

    session_id = str(uuid4())
    intent_id = "intent-unmappable-1"
    unmappable = [{"task_id": "t_1", "reason": "no matching tool"}]

    container.session_put(
        session_id,
        {
            "session_id": session_id,
            "status": "processing",
            "raw_intent": "do impossible thing",
            "user_id": "user_01",
            "intent_id": intent_id,
            "conversation": [{"role": "user", "content": "do impossible thing"}],
        },
    )

    mock_ui = MagicMock()

    async def _process_intent(*args, **kwargs):
        mock_ui.notify_termination(
            intent_id,
            reason="Tool not found",
            phase="tool_mapping",
            unmappable_tasks=unmappable,
        )
        raise UnmappableTaskError(unmappable)

    mock_proc = MagicMock()
    mock_proc.CLARIFICATION_LIMIT = 5
    mock_proc.clarify_intent = AsyncMock(
        return_value=_clarify_result(is_clear=True),
    )
    mock_proc.process_intent = AsyncMock(side_effect=_process_intent)

    with (
        patch(
            "apps.intents.session_views.get_intent_processor",
            return_value=mock_proc,
        ),
        patch(
            "apps.intents.session_views.get_user_interaction",
            return_value=mock_ui,
        ),
    ):
        await _run_clarify_then_process(session_id)

    s = container.session_get(session_id)
    assert s is not None
    assert s["status"] == "failed"
    assert s["execution_report"]["unmappable_tasks"] == unmappable
    mock_ui.notify_termination.assert_called_once()
    mock_ui.send_notification.assert_not_called()


@pytest.mark.django_db
@pytest.mark.asyncio
async def test_fully_satisfied_short_circuits_to_complete():
    from uuid import uuid4

    from apps.intents.session_views import _run_clarify_then_process

    session_id = str(uuid4())
    intent_id = "intent-satisfied-1"
    satisfaction_msg = "Alice already has read access on /srv/data."

    container.session_put(
        session_id,
        {
            "session_id": session_id,
            "status": "processing",
            "raw_intent": "grant read to alice on /srv/data",
            "original_raw_intent": "grant read to alice on /srv/data",
            "user_id": "user_01",
            "intent_id": intent_id,
            "conversation": [],
        },
    )

    mock_ui = MagicMock()
    mock_proc = MagicMock()
    mock_proc.CLARIFICATION_LIMIT = 5
    mock_proc.clarify_intent = AsyncMock(
        return_value=_clarify_result(
            is_clear=True,
            is_fully_satisfied=True,
            satisfaction_message=satisfaction_msg,
            conversation=[{"role": "assistant", "content": "{}"}],
        ),
    )
    mock_proc.process_intent = AsyncMock()

    with (
        patch(
            "apps.intents.session_views.get_intent_processor",
            return_value=mock_proc,
        ),
        patch(
            "apps.intents.session_views.get_user_interaction",
            return_value=mock_ui,
        ),
    ):
        await _run_clarify_then_process(session_id)

    s = container.session_get(session_id)
    assert s is not None
    assert s["status"] == "complete"
    assert s["execution_report"]["message"] == satisfaction_msg
    assert s["execution_report"]["completion_type"] == "already_satisfied"
    assert s["execution_report"]["completed_tasks"] == []
    assert s["irm"] is None
    assert s["display_irm"]["intent_status"] == "provisioning"
    assert s["display_irm"]["action"] == "allow"
    assert s["display_irm"]["metadata"]["raw_intent_in_NL"] == "grant read to alice on /srv/data"
    mock_proc.process_intent.assert_not_called()
    mock_ui.send_notification.assert_called_once_with(
        intent_id, satisfaction_msg, level="info"
    )


@pytest.mark.django_db
@pytest.mark.asyncio
async def test_unsatisfiable_short_circuits_to_complete():
    from uuid import uuid4

    from apps.intents.session_views import _run_clarify_then_process

    session_id = str(uuid4())
    intent_id = "intent-unsatisfiable-1"
    satisfaction_msg = "Creating user accounts is out of scope for filesystem access control."

    container.session_put(
        session_id,
        {
            "session_id": session_id,
            "status": "processing",
            "raw_intent": "create user bob and grant read to alice on /srv/data",
            "original_raw_intent": "create user bob and grant read to alice on /srv/data",
            "user_id": "user_01",
            "intent_id": intent_id,
            "conversation": [],
        },
    )

    mock_ui = MagicMock()
    mock_proc = MagicMock()
    mock_proc.CLARIFICATION_LIMIT = 5
    mock_proc.clarify_intent = AsyncMock(
        return_value=_clarify_result(
            is_clear=True,
            is_fully_satisfied=True,
            is_unsatisfiable=True,
            satisfaction_message=satisfaction_msg,
            conversation=[{"role": "assistant", "content": "{}"}],
        ),
    )
    mock_proc.process_intent = AsyncMock()

    with (
        patch(
            "apps.intents.session_views.get_intent_processor",
            return_value=mock_proc,
        ),
        patch(
            "apps.intents.session_views.get_user_interaction",
            return_value=mock_ui,
        ),
    ):
        await _run_clarify_then_process(session_id)

    s = container.session_get(session_id)
    assert s is not None
    assert s["status"] == "complete"
    assert s["execution_report"]["completion_type"] == "unsatisfiable"
    assert s["execution_report"]["message"] == satisfaction_msg
    mock_proc.process_intent.assert_not_called()
    mock_ui.send_notification.assert_called_once_with(
        intent_id, satisfaction_msg, level="warning"
    )


@pytest.mark.django_db
@pytest.mark.asyncio
async def test_partial_impossibility_enters_clarifying_state():
    from uuid import uuid4

    from apps.intents.session_views import _run_clarify_then_process

    session_id = str(uuid4())
    intent_id = "intent-partial-unsat-1"
    satisfaction_msg = (
        "Creating user accounts is out of scope. Read access for alice is actionable."
    )

    container.session_put(
        session_id,
        {
            "session_id": session_id,
            "status": "processing",
            "raw_intent": "create user bob and grant read to alice on /srv/data",
            "original_raw_intent": "create user bob and grant read to alice on /srv/data",
            "user_id": "user_01",
            "intent_id": intent_id,
            "conversation": [],
        },
    )

    mock_ui = MagicMock()
    mock_proc = MagicMock()
    mock_proc.CLARIFICATION_LIMIT = 5
    mock_proc.clarify_intent = AsyncMock(
        return_value=_clarify_result(
            is_clear=False,
            is_partially_satisfied=True,
            satisfaction_message=satisfaction_msg,
            clarification_question=satisfaction_msg + " Do you want to proceed?",
            conversation=[{"role": "assistant", "content": "{}"}],
        ),
    )

    with (
        patch(
            "apps.intents.session_views.get_intent_processor",
            return_value=mock_proc,
        ),
        patch(
            "apps.intents.session_views.get_user_interaction",
            return_value=mock_ui,
        ),
    ):
        await _run_clarify_then_process(session_id)

    s = container.session_get(session_id)
    assert s is not None
    assert s["status"] == "clarifying"
    assert s["is_partially_satisfied"] is True
    assert s["satisfaction_message"] == satisfaction_msg
    assert s["partial_satisfaction_prompted"] is True
    mock_ui.request_clarification.assert_called_once()


@pytest.mark.django_db
@pytest.mark.asyncio
async def test_start_and_pipeline_with_mock_processor():
    mock_irm_obj = MagicMock()
    mock_irm_obj.to_full_dict.return_value = {
        "intent_id": "intent-ui-test-1",
        "intent_status": "provisioning",
        "action": "allow",
        "scope": [{"type": "path", "value": "/srv/data"}],
        "conditions": {"combiner": "AND", "rules": []},
        "owner": "user_01",
        "metadata": {
            "raw_intent_in_NL": "Allow alice read /srv/data",
            "version": "1.0",
            "timestamp": "2020-01-01T00:00:00+00:00",
        },
        "associated_tasks": [
            {
                "task_id": "t_primary",
                "tool": "chmod",
                "arguments": ["/srv/data", "0755"],
                "task_status": "pending",
                "task_type": "primary",
                "rollback_tasks": [],
            },
        ],
    }

    proc = MagicMock()
    proc.CLARIFICATION_LIMIT = 5
    proc.clarify_intent = AsyncMock(
        return_value=_clarify_result(
            is_clear=True,
            conversation=[{"role": "assistant", "content": "{}"}],
            understood_intent="Allow alice read /srv/data",
            resolved_dimensions={
                "who": "alice",
                "what": "read",
                "where": "/srv/data",
            },
        ),
    )
    proc.process_intent = AsyncMock(
        return_value=(
            mock_irm_obj,
            [{"path": "/srv/data", "exists": True}],
            False,
        )
    )
    proc.revise_irm = AsyncMock(return_value=mock_irm_obj)

    mock_deploy = MagicMock()
    mock_deploy.get_execution_queue.return_value = [
        {
            "task_id": "t_primary",
            "tool_id": "chmod",
            "arguments": ["/srv/data", "0755"],
            "rollback_tool_id": None,
            "rollback_arguments": [],
        },
    ]
    from models.irm import IntentStatus, TaskStatus, TaskType

    async def _mock_execute(irm, retry_limit=2, *, authorized_paths=None):
        irm.intent_status = IntentStatus.active
        for task in irm.get_all_tasks_flat():
            if task.task_type == TaskType.primary:
                task.task_status = TaskStatus.success
        return {
            "status": "success",
            "completed_task_ids": ["t_primary"],
        }

    mock_deploy.execute_intent = AsyncMock(side_effect=_mock_execute)
    mock_deploy.prepare_for_execution.return_value = (
        mock_deploy.get_execution_queue.return_value
    )
    mock_deploy.propose_deletion = AsyncMock(
        return_value={
            "status": "pending_approval",
            "interaction_id": "ix-delete-1",
            "deletion_plan": [
                {
                    "task_id": "t_primary",
                    "tool_id": "chmod",
                    "arguments": ["/srv/data", "755"],
                    "rollback_tool_id": "chmod",
                    "rollback_arguments": ["/srv/data", "644"],
                },
            ],
        },
    )
    mock_deploy.confirm_deletion = AsyncMock(
        return_value={"success": True, "failed_task_id": None, "error": None},
    )

    mock_ui = MagicMock()
    mock_ui.request_clarification.return_value = "ix-clarify"
    mock_ui.present_irm_for_approval.return_value = "ix-irm"
    mock_ui.present_execution_queue.return_value = "ix-queue"
    mock_ui.notify_execution_complete.return_value = "ix-complete"

    def _process_request(source_module, data_type, operation, payload):
        if data_type == "irm" and operation == "list_active":
            return mock_lrm._active_intents
        if data_type == "execution_log" and operation == "list_for_intent":
            return []
        return None

    mock_lrm = MagicMock()
    mock_lrm._active_intents = [
        {
            "intent_id": "intent-ui-test-1",
            "raw_intent": "Allow alice read /srv/data",
            "action": "allow",
            "owner": "user_01",
            "created_at": "2020-01-01T00:00:00+00:00",
        },
    ]
    mock_lrm.process_request.side_effect = _process_request

    client = AsyncClient()
    with (
        patch("apps.intents.session_views.get_intent_processor", return_value=proc),
        patch(
            "apps.intents.session_views.get_task_deployer",
            return_value=mock_deploy,
        ),
        patch(
            "apps.intents.session_views.get_user_interaction",
            return_value=mock_ui,
        ),
        patch(
            "apps.intents.session_views.get_logger_retriever",
            return_value=mock_lrm,
        ),
        patch(
            "apps.intents.session_views.collect_path_metadata",
            return_value=[{"path": "/srv/data", "exists": True}],
        ),
    ):
        start = await client.post(
            "/api/intents/start/",
            data=json.dumps(
                {"raw_intent": "Allow alice read /srv/data", "user_id": "user_01"},
            ),
            content_type="application/json",
        )
        assert start.status_code == 200
        body = json.loads(start.content.decode())
        session_id = body["session_id"]
        assert session_id

        await asyncio.sleep(0.15)

        status = await client.get(f"/api/intents/{session_id}/status/")
        assert status.status_code == 200
        st = json.loads(status.content.decode())
        assert st["status"] == "irm_ready"
        assert st["irm"]["intent_id"] == "intent-ui-test-1"
        assert "irm_primary_tasks" in st
        assert len(st["irm_primary_tasks"]) == 1
        assert st["irm_primary_tasks"][0]["tool"] == "chmod"

        approve = await client.post(
            f"/api/intents/{session_id}/approve-irm/",
            data=json.dumps({"approved": True}),
            content_type="application/json",
        )
        assert approve.status_code == 200, approve.content
        ap = json.loads(approve.content.decode())
        assert ap["status"] == "executing"
        assert len(ap["execution_queue"]) == 1
        assert ap["execution_queue"][0]["tool_id"] == "chmod"

        await asyncio.sleep(0.05)

        done = await client.get(f"/api/intents/{session_id}/status/")
        final = json.loads(done.content.decode())
        assert final["status"] == "complete"
        assert final["irm"]["intent_status"] == "active"

        active = await client.get("/api/intents/active/")
        assert active.status_code == 200
        intents = json.loads(active.content.decode())
        assert len(intents) == 1
        assert intents[0]["intent_id"] == "intent-ui-test-1"

        delete = await client.delete("/api/intents/intent-ui-test-1/")
        assert delete.status_code == 200
        del_body = json.loads(delete.content.decode())
        assert del_body["interaction_id"] == "ix-delete-1"
        assert len(del_body["deletion_plan"]) == 1

        confirm = await client.post(
            "/api/intents/intent-ui-test-1/confirm-delete/",
            data=json.dumps({"interaction_id": "ix-delete-1", "approved": True}),
            content_type="application/json",
        )
        assert confirm.status_code == 200
        assert json.loads(confirm.content.decode())["ok"] is True

        mock_lrm._active_intents = []
        empty = await client.get("/api/intents/active/")
        assert json.loads(empty.content.decode()) == []


@pytest.mark.asyncio
async def test_audit_logs_endpoint():
    from models.irm import IRM, IRMMetadata, IntentAction

    intent_id = "intent-ui-test-1"
    tree = IRM(
        intent_id=intent_id,
        action=IntentAction.allow,
        owner="user_01",
        metadata=IRMMetadata(raw_intent_in_NL="Allow alice read /srv/data"),
    )

    sample_reasoning = [{
        "reasoning_id": "r-1",
        "intent_id": intent_id,
        "module": "intent_processing",
        "operation": "decompose",
        "summary": "Decomposed into one sub-intent",
        "created_at": "2020-01-01T00:00:00+00:00",
    }]
    sample_interaction = [{
        "interaction_id": "ix-1",
        "intent_id": intent_id,
        "interaction_type": "irm_approval_request",
        "message": '{"queue": []}',
        "user_response": '{"approved": true}',
        "created_at": "2020-01-01T00:01:00+00:00",
    }]
    sample_execution = [{
        "log_id": "log-1",
        "intent_id": intent_id,
        "task_id": "t_1",
        "tool_id": "chmod",
        "arguments": {"mode": "755", "path": "/srv/data"},
        "success": True,
        "stdout": "ok",
        "stderr": "",
        "error": None,
        "created_at": "2020-01-01T00:02:00+00:00",
    }]

    def _process_request(source_module, data_type, operation, payload):
        if data_type == "irm" and operation == "load_tree":
            req_id = payload.get("intent_id")
            if req_id == intent_id:
                return tree
            return None
        if data_type == "reasoning" and operation == "list_for_intent":
            return sample_reasoning
        if data_type == "interaction" and operation == "list_for_intent":
            return sample_interaction
        if data_type == "execution_log" and operation == "list_for_intent":
            return sample_execution
        return None

    mock_lrm = MagicMock()
    mock_lrm.process_request.side_effect = _process_request

    client = AsyncClient()
    with patch(
        "apps.intents.session_views.get_logger_retriever",
        return_value=mock_lrm,
    ):
        resp = await client.get(f"/api/intents/{intent_id}/audit/")
        assert resp.status_code == 200
        body = json.loads(resp.content.decode())
        assert set(body.keys()) == {
            "intent", "sub_intents", "reasoning", "interactions",
            "executions", "notes",
        }
        assert body["intent"]["intent_id"] == intent_id
        assert body["sub_intents"] == []
        assert len(body["reasoning"]) == 1
        assert body["reasoning"][0]["module"] == "intent_processing"
        assert len(body["interactions"]) == 1
        assert body["interactions"][0]["interaction_type"] == "irm_approval_request"
        assert len(body["executions"]) == 1
        assert body["executions"][0]["tool_id"] == "chmod"
        assert body["notes"]["reasoning_retention_days"] == 90

        not_found = await client.get("/api/intents/unknown-intent-id/audit/")
        assert not_found.status_code == 404


def _sample_irm_dict(intent_id: str = "intent-revise-1") -> dict:
    return {
        "intent_id": intent_id,
        "intent_status": "provisioning",
        "action": "allow",
        "scope": [{"type": "path", "value": "/srv/data"}],
        "conditions": {"combiner": "AND", "rules": []},
        "owner": "user_01",
        "metadata": {
            "raw_intent_in_NL": "Allow alice read /srv/data",
            "version": "1.0",
            "timestamp": "2020-01-01T00:00:00+00:00",
        },
        "associated_tasks": [
            {
                "task_id": "t_primary",
                "tool": "chmod",
                "arguments": ["/srv/data", "0755"],
                "task_status": "pending",
                "task_type": "primary",
                "rollback_tasks": [],
            },
        ],
        "sub_intents": [],
    }


@pytest.mark.django_db
@pytest.mark.asyncio
async def test_approve_irm_revision_returns_revising_immediately():
    from uuid import uuid4

    session_id = str(uuid4())
    intent_id = "intent-revise-1"
    irm_dict = _sample_irm_dict(intent_id)
    container.session_put(
        session_id,
        {
            "session_id": session_id,
            "intent_id": intent_id,
            "status": "irm_ready",
            "revision_count": 0,
            "irm": irm_dict,
            "interaction_ids": {"irm_approval": "ix-irm-1"},
            "planning_intent": "Allow alice read /srv/data",
            "satisfied_requirements_summary": "",
        },
    )

    mock_ui = MagicMock()
    mock_proc = MagicMock()
    mock_proc.revise_irm = AsyncMock()

    client = AsyncClient()
    with (
        patch("apps.intents.session_views.get_intent_processor", return_value=mock_proc),
        patch("apps.intents.session_views.get_user_interaction", return_value=mock_ui),
        patch(
            "apps.intents.session_views._run_revise_irm",
            new_callable=AsyncMock,
        ),
    ):
        response = await client.post(
            f"/api/intents/{session_id}/approve-irm/",
            data=json.dumps({"approved": False, "feedback": "Use 0644 instead"}),
            content_type="application/json",
        )

    assert response.status_code == 200
    body = json.loads(response.content.decode())
    assert body["status"] == "revising"
    assert body["revision_count"] == 0

    s = container.session_get(session_id)
    assert s is not None
    assert s["status"] == "revising"
    assert s["feedback"] == "Use 0644 instead"
    mock_ui.record_irm_approval.assert_called_once_with("ix-irm-1", False)
    mock_ui.record_irm_revision_request.assert_called_once()


@pytest.mark.asyncio
async def test_run_revise_irm_success_returns_to_irm_ready():
    from uuid import uuid4

    from apps.intents.session_views import _run_revise_irm

    session_id = str(uuid4())
    intent_id = "intent-revise-2"
    irm_dict = _sample_irm_dict(intent_id)
    revised_dict = dict(irm_dict)
    revised_dict["action"] = "deny"

    mock_irm = MagicMock()
    mock_irm.to_full_dict.return_value = revised_dict

    mock_ui = MagicMock()
    mock_ui.present_irm_for_approval.return_value = "ix-irm-2"

    mock_proc = MagicMock()
    mock_proc.revise_irm = AsyncMock(return_value=mock_irm)
    mock_deploy = MagicMock()
    mock_deploy.get_execution_queue.return_value = []

    container.session_put(
        session_id,
        {
            "session_id": session_id,
            "intent_id": intent_id,
            "status": "revising",
            "revision_count": 0,
            "feedback": "Change to deny",
            "irm": irm_dict,
            "interaction_ids": {"irm_approval": "ix-irm-1"},
            "planning_intent": "Allow alice read /srv/data",
            "satisfied_requirements_summary": "",
        },
    )

    with (
        patch("apps.intents.session_views.get_intent_processor", return_value=mock_proc),
        patch("apps.intents.session_views.get_user_interaction", return_value=mock_ui),
        patch("apps.intents.session_views.get_task_deployer", return_value=mock_deploy),
    ):
        await _run_revise_irm(session_id)

    s = container.session_get(session_id)
    assert s is not None
    assert s["status"] == "irm_ready"
    assert s["revision_count"] == 1
    assert s["irm"]["action"] == "deny"
    assert s["interaction_ids"]["irm_approval"] == "ix-irm-2"
    assert s["execution_queue"] == []
    mock_proc.revise_irm.assert_awaited_once()
    mock_ui.present_irm_for_approval.assert_called_once_with(
        intent_id, mock_irm, 1
    )


@pytest.mark.asyncio
async def test_run_revise_irm_failure_sets_failed_status():
    from uuid import uuid4

    from apps.intents.session_views import _run_revise_irm
    from helpers.exceptions import RevisionLimitError

    session_id = str(uuid4())
    intent_id = "intent-revise-3"
    irm_dict = _sample_irm_dict(intent_id)

    mock_ui = MagicMock()
    mock_proc = MagicMock()
    mock_proc.revise_irm = AsyncMock(side_effect=RevisionLimitError(3))

    container.session_put(
        session_id,
        {
            "session_id": session_id,
            "intent_id": intent_id,
            "status": "revising",
            "revision_count": 3,
            "feedback": "One more change",
            "irm": irm_dict,
            "interaction_ids": {"irm_approval": "ix-irm-1"},
            "planning_intent": "Allow alice read /srv/data",
            "satisfied_requirements_summary": "",
        },
    )

    with (
        patch("apps.intents.session_views.get_intent_processor", return_value=mock_proc),
        patch("apps.intents.session_views.get_user_interaction", return_value=mock_ui),
    ):
        await _run_revise_irm(session_id)

    s = container.session_get(session_id)
    assert s is not None
    assert s["status"] == "failed"
    assert "revision" in s["execution_report"]["error"].lower()
    mock_ui.send_notification.assert_called_once()


@pytest.mark.django_db
@pytest.mark.asyncio
async def test_approve_irm_revision_while_revising_returns_400():
    from uuid import uuid4

    session_id = str(uuid4())
    container.session_put(
        session_id,
        {
            "session_id": session_id,
            "intent_id": "intent-revise-4",
            "status": "revising",
            "revision_count": 0,
            "irm": _sample_irm_dict("intent-revise-4"),
            "interaction_ids": {},
        },
    )

    client = AsyncClient()
    mock_ui = MagicMock()
    with patch(
        "apps.intents.session_views.get_user_interaction",
        return_value=mock_ui,
    ):
        response = await client.post(
            f"/api/intents/{session_id}/approve-irm/",
            data=json.dumps({"approved": False, "feedback": "Another change"}),
            content_type="application/json",
        )
    assert response.status_code == 400
    body = json.loads(response.content.decode())
    assert "not ready" in body["error"].lower()
