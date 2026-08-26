"""Unit tests for UserInteractionModule (mocked logger, no MongoDB)."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from models.irm import IRM, IRMMetadata, IntentAction, Scope
from modules.user_interaction import (
    DELETION_APPROVAL,
    UserInteractionModule,
)


def _store_payload(mock_logger):
    args = mock_logger.process_request.call_args[0]
    assert args[1] == "interaction"
    assert args[2] == "store"
    return args[3]


def _store_message(mock_logger):
    return json.loads(_store_payload(mock_logger)["message"])


def _store_calls(mock_logger):
    return [
        call[0][3]
        for call in mock_logger.process_request.call_args_list
        if call[0][1] == "interaction" and call[0][2] == "store"
    ]


@pytest.fixture
def mock_logger():
    m = MagicMock()
    m.process_request.return_value = "interaction-id-001"
    return m


@pytest.fixture
def sample_irm():
    return IRM(
        action=IntentAction.allow,
        owner="user_01",
        scope=[Scope(type="path", value="/srv/data")],
        metadata=IRMMetadata(raw_intent_in_NL="allow alice to read /srv/data"),
    )


@pytest.fixture
def sample_queue():
    return [
        {
            "task_id": "task_001",
            "tool_id": "setfacl",
            "arguments": ["-m", "u:alice:r--", "/srv/data"],
            "rollback_tool_id": "setfacl",
            "rollback_arguments": ["/srv/data", "acl-text", "true"],
        },
        {
            "task_id": "task_002",
            "tool_id": "groupadd",
            "arguments": ["finance"],
            "rollback_tool_id": "groupdel",
            "rollback_arguments": ["finance"],
        },
    ]


@pytest.fixture
def ui_module(mock_logger):
    return UserInteractionModule(logger_retriever=mock_logger)


def test_request_clarification_calls_save_interaction(ui_module, mock_logger):
    iid = ui_module.request_clarification(
        "intent-1", "Which path?", round_number=1, clarification_limit=5
    )
    mock_logger.process_request.assert_called_once()
    payload = _store_payload(mock_logger)
    assert payload["intent_id"] == "intent-1"
    assert payload["interaction_type"] == "clarification_request"
    msg = json.loads(payload["message"])
    assert "question" in msg
    assert "round_number" in msg
    assert "clarification_limit" in msg
    assert iid == "interaction-id-001"


def test_request_clarification_round_number_in_message(ui_module, mock_logger):
    ui_module.request_clarification(
        "intent-1", "Which path?", round_number=3, clarification_limit=5
    )
    message = _store_payload(mock_logger)["message"]
    parsed = json.loads(message)
    assert parsed["round_number"] == 3
    assert parsed["clarification_limit"] == 5


def test_record_clarification_response_calls_update(ui_module, mock_logger):
    result = ui_module.record_clarification_response(
        "interaction-id-001", "/srv/finance"
    )
    mock_logger.process_request.assert_called_once_with(
        "user_interaction",
        "interaction",
        "update_response",
        {"interaction_id": "interaction-id-001", "user_response": "/srv/finance"},
    )
    assert result is None


def test_present_irm_for_approval_contains_irm_dict(ui_module, mock_logger, sample_irm):
    ui_module.present_irm_for_approval("intent-1", sample_irm, revision_count=0)
    message = _store_payload(mock_logger)["message"]
    parsed = json.loads(message)
    assert "irm" in parsed
    assert parsed["irm"]["action"] == "allow"
    assert parsed["revision_count"] == 0
    assert parsed["revision_limit"] == 3


def test_present_irm_for_approval_revision_count_reflected(
    ui_module, mock_logger, sample_irm
):
    ui_module.present_irm_for_approval("intent-1", sample_irm, revision_count=2)
    parsed = _store_message(mock_logger)
    assert parsed["revision_count"] == 2
    assert "1 revision(s) remaining" in parsed["instructions"]


def test_record_irm_approval_true(ui_module, mock_logger):
    ui_module.record_irm_approval("interaction-id-001", approved=True)
    mock_logger.process_request.assert_called_once_with(
        "user_interaction",
        "interaction",
        "update_response",
        {"interaction_id": "interaction-id-001", "user_response": '{"approved": true}'},
    )


def test_record_irm_approval_false(ui_module, mock_logger):
    ui_module.record_irm_approval("interaction-id-001", approved=False)
    mock_logger.process_request.assert_called_once_with(
        "user_interaction",
        "interaction",
        "update_response",
        {"interaction_id": "interaction-id-001", "user_response": '{"approved": false}'},
    )


def test_record_irm_revision_request_updates_and_creates(ui_module, mock_logger):
    ui_module.record_irm_revision_request(
        "intent-1", "interaction-id-001", "Change scope to /opt", revision_count=1
    )
    update_calls = [
        call
        for call in mock_logger.process_request.call_args_list
        if call[0][2] == "update_response"
    ]
    store_calls = _store_calls(mock_logger)
    assert len(update_calls) == 1
    assert len(store_calls) == 1
    assert store_calls[0]["interaction_type"] == "irm_revision_request"
    parsed = json.loads(store_calls[0]["message"])
    assert parsed["feedback"] == "Change scope to /opt"
    assert parsed["revision_count"] == 1


def test_present_execution_queue_adds_step_numbers(ui_module, mock_logger, sample_queue):
    ui_module.present_execution_queue("intent-1", sample_queue)
    parsed = _store_message(mock_logger)
    assert parsed["queue"][0]["step"] == 1
    assert parsed["queue"][1]["step"] == 2
    assert "display" in parsed["queue"][0]
    assert parsed["task_count"] == 2


def test_present_execution_queue_irreversible_warning(ui_module, mock_logger):
    queue_with_no_rollback = [
        {
            "task_id": "t1",
            "tool_id": "groupdel",
            "arguments": ["ops"],
            "rollback_tool_id": None,
            "rollback_arguments": None,
        }
    ]
    ui_module.present_execution_queue("intent-1", queue_with_no_rollback)
    parsed = _store_message(mock_logger)
    assert "irreversible_warning" in parsed
    assert "groupdel" in parsed["irreversible_warning"]


def test_present_execution_queue_no_irreversible_warning_when_all_reversible(
    ui_module, mock_logger, sample_queue
):
    ui_module.present_execution_queue("intent-1", sample_queue)
    parsed = _store_message(mock_logger)
    assert "irreversible_warning" not in parsed


def test_notify_execution_complete_status_is_active(ui_module, mock_logger):
    ui_module.notify_execution_complete("intent-1", ["task_001", "task_002"])
    parsed = _store_message(mock_logger)
    assert parsed["intent_status"] == "active"
    assert parsed["result"] == "success"
    assert parsed["task_count"] == 2


def test_notify_execution_failed_rollback_succeeded(ui_module, mock_logger):
    ui_module.notify_execution_failed(
        "intent-1",
        "task_002",
        "Permission denied",
        rollback_succeeded=True,
        requires_manual_intervention=[],
    )
    parsed = _store_message(mock_logger)
    assert parsed["result"] == "failure"
    assert "rolled back successfully" in parsed["message"]
    assert parsed["requires_manual_intervention"] == []


def test_notify_execution_failed_manual_intervention_required(ui_module, mock_logger):
    ui_module.notify_execution_failed(
        "intent-1",
        "task_002",
        "Permission denied",
        rollback_succeeded=False,
        requires_manual_intervention=["task_001"],
    )
    parsed = _store_message(mock_logger)
    assert "manual intervention" in parsed["message"]
    assert "task_001" in parsed["message"]
    assert parsed["requires_manual_intervention"] == ["task_001"]


def test_present_deletion_plan_enriches_queue(ui_module, mock_logger, sample_queue):
    ui_module.present_deletion_plan("intent-1", sample_queue)
    save_call = _store_payload(mock_logger)
    assert save_call["interaction_type"] == DELETION_APPROVAL
    parsed = json.loads(save_call["message"])
    assert parsed["rollback_queue"][0]["step"] == 1
    assert parsed["task_count"] == 2


def test_notify_deletion_complete(ui_module, mock_logger):
    ui_module.notify_deletion_complete("intent-1")
    parsed = _store_message(mock_logger)
    assert parsed["intent_status"] == "deleted"
    assert parsed["result"] == "success"


def test_notify_deletion_failed_message_contains_task_ids(ui_module, mock_logger):
    ui_module.notify_deletion_failed(
        "intent-1",
        "task_rb_001",
        "Command failed",
        requires_manual_intervention=["task_rb_001"],
    )
    parsed = _store_message(mock_logger)
    assert parsed["result"] == "failure"
    assert "task_rb_001" in parsed["message"]
    assert "manual intervention" in parsed["message"].lower()


def test_send_notification_default_level_is_info(ui_module, mock_logger):
    ui_module.send_notification("intent-1", "Processing has started.")
    parsed = _store_message(mock_logger)
    assert parsed["level"] == "info"
    assert parsed["message"] == "Processing has started."


def test_send_notification_custom_level(ui_module, mock_logger):
    ui_module.send_notification("intent-1", "Ollama is slow.", level="warning")
    parsed = _store_message(mock_logger)
    assert parsed["level"] == "warning"


def test_notify_termination_stores_workflow_termination(ui_module, mock_logger):
    from modules.user_interaction import WORKFLOW_TERMINATION

    unmappable = [{"task_id": "t_1", "reason": "no tool"}]
    iid = ui_module.notify_termination(
        "intent-1",
        "Tool not found",
        phase="tool_mapping",
        unmappable_tasks=unmappable,
    )
    payload = _store_payload(mock_logger)
    assert payload["intent_id"] == "intent-1"
    assert payload["interaction_type"] == WORKFLOW_TERMINATION
    parsed = json.loads(payload["message"])
    assert parsed["result"] == "terminated"
    assert parsed["intent_status"] == "terminated"
    assert parsed["reason"] == "Tool not found"
    assert parsed["phase"] == "tool_mapping"
    assert parsed["unmappable_tasks"] == unmappable
    assert iid == "interaction-id-001"


def test_all_methods_return_interaction_id_from_logger(
    ui_module, mock_logger, sample_irm, sample_queue
):
    methods_and_calls = [
        (
            lambda: ui_module.request_clarification(
                "i", "q?", round_number=1, clarification_limit=3
            ),
        ),
        (lambda: ui_module.present_irm_for_approval("i", sample_irm),),
        (lambda: ui_module.present_execution_queue("i", sample_queue),),
        (lambda: ui_module.notify_execution_complete("i", ["t1"]),),
        (
            lambda: ui_module.notify_execution_failed(
                "i", "t1", "e", False, []
            ),
        ),
        (lambda: ui_module.present_deletion_plan("i", sample_queue),),
        (lambda: ui_module.notify_deletion_complete("i"),),
        (
            lambda: ui_module.notify_deletion_failed(
                "i", "t1", "e", ["t1"]
            ),
        ),
        (
            lambda: ui_module.notify_termination(
                "i", "Tool not found", unmappable_tasks=[{"task_id": "t1"}]
            ),
        ),
        (lambda: ui_module.send_notification("i", "hello"),),
    ]
    for (fn,) in methods_and_calls:
        mock_logger.process_request.reset_mock()
        mock_logger.process_request.return_value = "interaction-id-001"
        assert fn() == "interaction-id-001"
