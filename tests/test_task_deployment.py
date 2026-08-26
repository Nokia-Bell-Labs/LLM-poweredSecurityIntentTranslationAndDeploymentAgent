"""Unit tests for TaskDeploymentModule."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import networkx as nx
import pytest

from models.irm import (
    AssociatedTask,
    IRM,
    IRMMetadata,
    IntentAction,
    IntentStatus,
    TaskStatus,
    TaskType,
)
from helpers.exceptions import SandboxViolationError, SecurityError
from modules.logger_retriever import CyclicDependencyError
from modules.task_deployment import TaskDeploymentModule, _run_tool


def _metadata(text: str = "test intent") -> IRMMetadata:
    return IRMMetadata(raw_intent_in_NL=text)


def _tool_fn(
    *,
    success: bool = True,
    snapshot: dict | None = None,
    error: str | None = None,
):
    def _run(**kwargs):
        return {
            "success": success,
            "stdout": "ok" if success else "",
            "stderr": "",
            "error": error if not success else None,
            "snapshot": snapshot or {},
        }

    return _run


def _lrm_calls(mock_logger, data_type: str, operation: str):
    return [
        call
        for call in mock_logger.process_request.call_args_list
        if call[0][1] == data_type and call[0][2] == operation
    ]


@pytest.fixture
def mock_logger():
    m = MagicMock()
    m._tasks: list[dict] = []
    m._rollback_tasks: list[dict] = []
    m._sorted_ids: list[str] = []
    m._intent = {"intent_id": "intent-1", "intent_status": "active"}
    m._topo_side_effect: Exception | None = None

    def process_request(source_module, data_type, operation, payload):
        if data_type == "irm" and operation == "get":
            return m._intent
        if data_type == "irm" and operation in ("store", "update_status"):
            return None
        if data_type == "task" and operation == "list_all_for_intent":
            return m._tasks
        if data_type == "task" and operation == "list_rollback_for_intent":
            return m._rollback_tasks
        if data_type == "task" and operation == "topological_sort":
            if m._topo_side_effect is not None:
                raise m._topo_side_effect
            return m._sorted_ids
        if data_type == "task" and operation == "update_status":
            return None
        if data_type == "execution_log" and operation == "store":
            return "log-1"
        return None

    m.process_request.side_effect = process_request
    return m


def _two_task_graph_mocks(mock_logger):
    tasks = [
        {
            "task_id": "t1",
            "tool": "chmod",
            "task_type": "primary",
            "task_status": "success",
            "arguments_json": json.dumps(["/srv/data", "755"]),
            "rollback_tasks_json": json.dumps(["rb-1"]),
            "snapshot_json": json.dumps(
                {"path": "/srv/data", "original_mode": "644"}
            ),
        },
        {
            "task_id": "t2",
            "tool": "chown",
            "task_type": "primary",
            "task_status": "success",
            "arguments_json": json.dumps(["/srv/data", "alice"]),
            "rollback_tasks_json": json.dumps(["rb-2"]),
            "snapshot_json": json.dumps(
                {
                    "path": "/srv/data",
                    "original_owner": "root",
                    "original_group": "root",
                }
            ),
        },
    ]
    mock_logger._tasks = tasks
    mock_logger._rollback_tasks = [
        {
            "task_id": "rb-1",
            "tool": "chmod",
            "task_type": "rollback",
            "arguments_json": json.dumps(["/srv/data", "644"]),
        },
        {
            "task_id": "rb-2",
            "tool": "chown",
            "task_type": "rollback",
            "arguments_json": json.dumps(["/srv/data", "root", "root"]),
        },
    ]
    mock_logger._sorted_ids = ["t1", "t2"]


@pytest.fixture
def mock_registry():
    m = MagicMock()
    m.is_allowed.side_effect = lambda tool_id: tool_id in {
        "chmod", "chown", "setfacl", "getfacl"
    }

    def get_executable(tool_id: str):
        if tool_id == "chmod":
            return _tool_fn(
                snapshot={"path": "/srv/data", "original_mode": "644"},
            )
        if tool_id == "chown":
            return _tool_fn(
                snapshot={
                    "path": "/srv/data",
                    "original_owner": "root",
                    "original_group": "root",
                },
            )
        if tool_id in ("chmod", "chown", "setfacl"):
            return _tool_fn()
        return _tool_fn()

    m.get_executable.side_effect = get_executable
    return m


@pytest.fixture
def deployment(mock_logger, mock_registry):
    return TaskDeploymentModule(mock_logger, mock_registry)


def test_build_execution_graph_raises_on_cycle(deployment):
    t1 = AssociatedTask(task_id="t1", tool="chmod", arguments=[], depends_on=["t2"])
    t2 = AssociatedTask(task_id="t2", tool="chown", arguments=[], depends_on=["t1"])
    irm = IRM(
        action=IntentAction.allow,
        owner="user1",
        metadata=_metadata(),
        associated_tasks=[t1, t2],
    )
    with pytest.raises(CyclicDependencyError):
        deployment.build_execution_graph(irm)


def test_get_execution_queue_topo_order_and_rollback(deployment):
    rb = AssociatedTask(
        task_id="rb-1",
        tool="chmod",
        arguments=["/srv/data", "644"],
        task_type=TaskType.rollback,
    )
    t1 = AssociatedTask(
        task_id="t1",
        tool="chmod",
        arguments=["/srv/data", "755"],
        rollback_tasks=["rb-1"],
    )
    t2 = AssociatedTask(
        task_id="t2",
        tool="chown",
        arguments=["/srv/data", "alice"],
        depends_on=["t1"],
        rollback_tasks=[],
    )
    irm = IRM(
        action=IntentAction.allow,
        owner="user1",
        metadata=_metadata(),
        associated_tasks=[t1, t2, rb],
    )

    queue = deployment.get_execution_queue(irm)
    assert [t["task_id"] for t in queue] == ["t1", "t2"]
    assert queue[0]["rollback_tool_id"] == "chmod"
    assert queue[0]["rollback_arguments"] == ["/srv/data", "644"]
    assert queue[1]["rollback_tool_id"] is None


def test_get_execution_queue_includes_nested_sub_intent_tasks(deployment):
    child = IRM(
        action=IntentAction.allow,
        owner="user1",
        metadata=_metadata("child"),
        associated_tasks=[
            AssociatedTask(
                task_id="t1",
                tool="chmod",
                arguments=["/tmp", "755"],
                task_type=TaskType.primary,
            ),
        ],
    )
    irm = IRM(
        action=IntentAction.allow,
        owner="user1",
        metadata=_metadata(),
        sub_intents=[child],
    )
    queue = deployment.get_execution_queue(irm)
    assert len(queue) == 1
    assert queue[0]["tool_id"] == "chmod"


def test_build_execution_graph_edge_direction(deployment):
    t1 = AssociatedTask(task_id="t1", tool="chmod", arguments=[])
    t2 = AssociatedTask(
        task_id="t2", tool="chown", arguments=[], depends_on=["t1"]
    )
    irm = IRM(
        action=IntentAction.allow,
        owner="user1",
        metadata=_metadata(),
        associated_tasks=[t1, t2],
    )
    G = deployment.build_execution_graph(irm)
    assert list(nx.topological_sort(G)) == ["t1", "t2"]


@pytest.mark.asyncio
async def test_execute_intent_success(deployment, mock_logger):
    irm = IRM(
        intent_id="intent-1",
        action=IntentAction.allow,
        owner="user1",
        metadata=_metadata(),
        associated_tasks=[
            AssociatedTask(task_id="t1", tool="chmod", arguments=["/srv/data", "755"]),
        ],
    )
    result = await deployment.execute_intent(irm)
    assert result["status"] == "success"
    assert result["completed_task_ids"] == ["t1"]
    assert irm.intent_status == IntentStatus.active
    irm_store = _lrm_calls(mock_logger, "irm", "store")
    assert len(irm_store) == 1
    active_status = [
        c
        for c in _lrm_calls(mock_logger, "irm", "update_status")
        if c[0][3]["status"] == "active"
    ]
    assert active_status


@pytest.mark.asyncio
async def test_execute_intent_failure_returns_rollback_plan_without_executing(
    deployment, mock_registry
):
    def get_executable(tool_id: str):
        if tool_id == "getfacl":
            return _tool_fn(success=False, error="Simulated failure")
        if tool_id == "chmod":
            return _tool_fn(snapshot={"path": "/srv/data", "original_mode": "644"})
        return _tool_fn()

    mock_registry.get_executable.side_effect = get_executable
    rb1 = AssociatedTask(
        task_id="rb-1",
        tool="chmod",
        arguments=["/srv/data", "644"],
        task_type=TaskType.rollback,
    )
    t1 = AssociatedTask(
        task_id="t1",
        tool="chmod",
        arguments=["/srv/data", "755"],
        rollback_tasks=["rb-1"],
    )
    t2 = AssociatedTask(
        task_id="t2",
        tool="getfacl",
        arguments=["/srv/data"],
        depends_on=["t1"],
    )
    irm = IRM(
        intent_id="intent-1",
        action=IntentAction.allow,
        owner="user1",
        metadata=_metadata(),
        associated_tasks=[t1, t2, rb1],
    )

    result = await deployment.execute_intent(irm, retry_limit=1)
    assert result["status"] == "pending_rollback"
    assert result["failed_task"] == "t2"
    assert len(result["rollback_plan"]) == 1
    assert result["rollback_plan"][0]["tool_id"] == "chmod"
    assert result["rollback_plan"][0]["arguments"] == ["/srv/data", "644"]

    rollback_calls = [
        c.args[0]
        for c in mock_registry.get_executable.call_args_list
    ]
    assert rollback_calls[-2:] == ["chmod", "getfacl"]


@pytest.mark.asyncio
async def test_execute_intent_failure_empty_rollback_plan_for_irreversible(
    deployment, mock_registry
):
    def get_executable(tool_id: str):
        if tool_id == "chmod":
            return _tool_fn(success=False, error="Simulated failure")
        if tool_id == "getfacl":
            return _tool_fn(snapshot={})
        return _tool_fn()

    mock_registry.get_executable.side_effect = get_executable

    t1 = AssociatedTask(
        task_id="t1",
        tool="getfacl",
        arguments=["/srv/data"],
        rollback_tasks=[],
    )
    t2 = AssociatedTask(
        task_id="t2",
        tool="chmod",
        arguments=["/srv/data", "755"],
        depends_on=["t1"],
    )
    irm = IRM(
        intent_id="intent-1",
        action=IntentAction.allow,
        owner="user1",
        metadata=_metadata(),
        associated_tasks=[t1, t2],
    )

    result = await deployment.execute_intent(irm, retry_limit=1)
    assert result["status"] == "pending_rollback"
    assert result["rollback_plan"] == []


@pytest.mark.asyncio
async def test_run_tool_converts_exception_to_failure_result():
    def _raise_sandbox(**kwargs):
        raise SandboxViolationError("Path outside sandbox: /bad/path")

    registry = MagicMock()
    registry.get_executable.return_value = _raise_sandbox

    result = await _run_tool(registry, "setfacl", ["/bad/path", "u:alice:rw-"])

    assert result["success"] is False
    assert "Path outside sandbox" in result["error"]


@pytest.mark.asyncio
async def test_execute_intent_tool_exception_surfaces_error(deployment, mock_registry):
    def _raise_sandbox(**kwargs):
        raise SandboxViolationError("Path outside sandbox: /bad/path")

    mock_registry.get_executable.side_effect = lambda tool_id: (
        _raise_sandbox if tool_id == "setfacl" else _tool_fn()
    )

    irm = IRM(
        intent_id="intent-1",
        action=IntentAction.allow,
        owner="user1",
        metadata=_metadata(),
        associated_tasks=[
            AssociatedTask(
                task_id="t1",
                tool="setfacl",
                arguments=["/bad/path", "u:ubuntu:rw-"],
            ),
        ],
    )

    with pytest.raises(SecurityError, match="Path outside sandbox"):
        await deployment.execute_intent(irm, retry_limit=1)


@pytest.mark.asyncio
async def test_execute_rollback_runs_in_reverse_order(deployment, mock_registry):
    irm = IRM(
        intent_id="intent-1",
        action=IntentAction.allow,
        owner="user1",
        metadata=_metadata(),
    )
    rollback_plan = [
        {
            "task_id": "t1",
            "tool_id": "chmod",
            "arguments": ["/srv/data", "644"],
        },
        {
            "task_id": "t2",
            "tool_id": "chown",
            "arguments": ["/srv/data", "root", "root"],
        },
    ]

    result = await deployment.execute_rollback(irm, rollback_plan)
    assert result["status"] == "success"

    tool_calls = [c.args[0] for c in mock_registry.get_executable.call_args_list]
    assert tool_calls == ["chown", "chmod"]


def test_build_deletion_plan_reverse_order(deployment, mock_logger):
    _two_task_graph_mocks(mock_logger)

    plan = deployment.build_deletion_plan("intent-1")

    assert [t["task_id"] for t in plan] == ["t2", "t1"]
    assert plan[0]["rollback_tool_id"] == "chown"
    assert plan[0]["rollback_arguments"] == [
        "/srv/data",
        "root",
        "root",
    ]
    assert plan[1]["rollback_tool_id"] == "chmod"
    assert plan[1]["rollback_arguments"] == ["/srv/data", "644"]
    assert _lrm_calls(mock_logger, "task", "list_all_for_intent")
    assert _lrm_calls(mock_logger, "task", "topological_sort")
    assert _lrm_calls(mock_logger, "task", "list_rollback_for_intent")


def test_build_deletion_plan_uses_irm_rollback_args(deployment, mock_logger):
    tasks = [
        {
            "task_id": "t1",
            "tool": "chmod",
            "task_type": "primary",
            "task_status": "success",
            "arguments_json": json.dumps(["/srv/data", "755"]),
            "rollback_tasks_json": json.dumps(["rb-1"]),
            "snapshot_json": json.dumps(
                {"path": "/srv/data", "original_mode": "644"}
            ),
        },
    ]
    mock_logger._tasks = tasks
    mock_logger._rollback_tasks = [
        {
            "task_id": "rb-1",
            "tool": "chmod",
            "task_type": "rollback",
            "arguments_json": json.dumps(["/wrong", "000"]),
        },
    ]
    mock_logger._sorted_ids = ["t1"]

    plan = deployment.build_deletion_plan("intent-1")

    assert plan[0]["rollback_arguments"] == ["/wrong", "000"]


def test_build_deletion_plan_raises_on_cycle(deployment, mock_logger):
    mock_logger._topo_side_effect = CyclicDependencyError("intent-1")
    with pytest.raises(CyclicDependencyError):
        deployment.build_deletion_plan("intent-1")


@pytest.mark.asyncio
async def test_propose_deletion_calls_present_deletion_plan(deployment, mock_logger):
    _two_task_graph_mocks(mock_logger)
    mock_ui = MagicMock()
    mock_ui.present_deletion_plan.return_value = "interaction-99"

    with patch(
        "modules.user_interaction.get_user_interaction", return_value=mock_ui
    ):
        result = await deployment.propose_deletion("intent-1")

    assert result["status"] == "pending_approval"
    assert result["interaction_id"] == "interaction-99"
    assert len(result["deletion_plan"]) == 2
    mock_ui.present_deletion_plan.assert_called_once_with(
        "intent-1", result["deletion_plan"]
    )


@pytest.mark.asyncio
async def test_confirm_deletion_cancels_when_not_approved(deployment):
    mock_ui = MagicMock()
    with patch(
        "modules.user_interaction.get_user_interaction", return_value=mock_ui
    ):
        result = await deployment.confirm_deletion("intent-1", "ix-1", False)

    assert result["cancelled"] is True
    mock_ui.record_deletion_response.assert_called_once_with("ix-1", False)
    mock_ui.notify_deletion_complete.assert_not_called()


@pytest.mark.asyncio
async def test_confirm_deletion_executes_on_approval(
    deployment, mock_logger, mock_registry
):
    _two_task_graph_mocks(mock_logger)
    mock_ui = MagicMock()

    with patch(
        "modules.user_interaction.get_user_interaction", return_value=mock_ui
    ):
        result = await deployment.confirm_deletion("intent-1", "ix-1", True)

    assert result["success"] is True
    deleted_status = [
        c
        for c in _lrm_calls(mock_logger, "irm", "update_status")
        if c[0][3]["status"] == "deleted"
    ]
    assert deleted_status
    mock_ui.notify_deletion_complete.assert_called_once_with("intent-1")

    tool_calls = [c.args[0] for c in mock_registry.get_executable.call_args_list]
    assert tool_calls[-2:] == ["chown", "chmod"]


@pytest.mark.asyncio
async def test_confirm_deletion_failure_stops_immediately(
    deployment, mock_logger, mock_registry
):
    tasks = [
        {
            "task_id": "t1",
            "tool": "chmod",
            "task_type": "primary",
            "task_status": "success",
            "arguments_json": json.dumps(["/srv/data", "755"]),
            "rollback_tasks_json": json.dumps(["rb-1"]),
            "snapshot_json": json.dumps(
                {"path": "/srv/data", "original_mode": "644"}
            ),
        },
    ]
    mock_logger._tasks = tasks
    mock_logger._rollback_tasks = [
        {
            "task_id": "rb-1",
            "tool": "chmod",
            "task_type": "rollback",
            "arguments_json": json.dumps(["/srv/data", "644"]),
        },
    ]
    mock_logger._sorted_ids = ["t1"]

    def get_executable(tool_id: str):
        if tool_id == "chmod":
            return _tool_fn(success=False, error="Simulated failure")
        return _tool_fn()

    mock_registry.get_executable.side_effect = get_executable
    mock_ui = MagicMock()

    with patch(
        "modules.user_interaction.get_user_interaction", return_value=mock_ui
    ):
        result = await deployment.confirm_deletion("intent-1", "ix-1", True)

    assert result["success"] is False
    assert result["failed_task_id"] == "t1"
    deleted_status = _lrm_calls(mock_logger, "irm", "update_status")
    assert not any(c[0][3]["status"] == "deleted" for c in deleted_status)
    mock_ui.notify_deletion_failed.assert_called_once()
