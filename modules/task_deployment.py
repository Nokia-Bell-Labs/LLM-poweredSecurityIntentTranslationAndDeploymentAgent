"""Task deployment — execution, rollback, and deletion orchestration."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from typing import TYPE_CHECKING, Any

import networkx as nx

from models.irm import (
    AssociatedTask,
    IRM,
    IRMMetadata,
    IntentAction,
    IntentStatus,
    TaskStatus,
    TaskType,
)
from models.serialization import argv_to_dict
from modules.logger_retriever import CyclicDependencyError
from helpers.exceptions import SecurityError
from llm.output_parser import sanitize_arguments, validate_tool_arguments
from tools.fs_tools import _validate_allowed_path
from tools.tool_docs import get_args_order

if TYPE_CHECKING:
    from modules.logger_retriever import LoggerRetrieverModule

logger = logging.getLogger(__name__)


def execution_plan_digest(queue: list[dict[str, Any]]) -> str:
    canonical = json.dumps(queue, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_execution_plan(
    irm: IRM,
    registry: Any,
    *,
    authorized_paths: set[str] | None = None,
) -> None:
    """Fail closed before privileged execution, including legacy persisted IRMs."""
    canonical_allowed = (
        {str(_validate_allowed_path(path)) for path in authorized_paths}
        if authorized_paths is not None
        else None
    )
    seen_ids: set[str] = set()
    for task in irm.get_all_tasks_flat():
        if task.task_id in seen_ids:
            raise SecurityError(f"Duplicate task id in execution plan: {task.task_id}")
        seen_ids.add(task.task_id)
        if not registry.is_allowed(task.tool) or registry.get_executable(task.tool) is None:
            raise SecurityError(f"Removed or disallowed tool in execution plan: {task.tool}")
        args = argv_to_dict(task.tool, list(task.arguments))
        args = validate_tool_arguments(task.tool, args)
        sanitize_arguments(task.tool, args)
        canonical_path = str(_validate_allowed_path(args["path"]))
        if canonical_allowed is not None and canonical_path not in canonical_allowed:
            raise SecurityError(
                f"Task path is not in the approved intent allowlist: {args['path']}"
            )


def quarantine_invalid_persisted_intents(logger_retriever: Any, registry: Any) -> list[str]:
    """Mark legacy active intents failed when they no longer satisfy execution policy."""
    quarantined: list[str] = []
    intents = logger_retriever.process_request(
        "task_deployment", "irm", "list_active", {}
    ) or []
    for record in intents:
        intent_id = str(record.get("intent_id") or "")
        if not intent_id:
            continue
        try:
            irm = logger_retriever.process_request(
                "task_deployment", "irm", "load_tree", {"intent_id": intent_id}
            )
            if irm is None:
                raise SecurityError("Persisted intent tree is missing")
            validate_execution_plan(irm, registry)
        except Exception as exc:
            logger.warning("Quarantining persisted intent %s: %s", intent_id, exc)
            logger_retriever.process_request(
                "task_deployment",
                "irm",
                "update_status",
                {"intent_id": intent_id, "status": "failed"},
            )
            quarantined.append(intent_id)
    return quarantined


def _kwargs_from_arguments(tool_id: str, arguments: list[str]) -> dict[str, str]:
    order = get_args_order(tool_id)
    if not order:
        return {f"arg_{i}": v for i, v in enumerate(arguments)}
    return {
        order[i]: arguments[i]
        for i in range(min(len(order), len(arguments)))
    }


def _failure_result(tool_id: str, error: str) -> dict[str, Any]:
    return {
        "success": False,
        "stdout": "",
        "stderr": "",
        "error": error,
        "snapshot": {},
    }


async def _run_tool(registry: Any, tool_id: str, arguments: list[str]) -> dict[str, Any]:
    fn = registry.get_executable(tool_id)
    if fn is None:
        return _failure_result(tool_id, f"Unknown or disallowed tool: {tool_id}")
    kwargs = _kwargs_from_arguments(tool_id, arguments)
    try:
        return await asyncio.to_thread(fn, **kwargs)
    except Exception as exc:
        logger.exception("Tool %s raised during execution", tool_id)
        return _failure_result(tool_id, str(exc))


def _resolve_rollback(
    primary: AssociatedTask, tasks_by_id: dict[str, AssociatedTask]
) -> tuple[str | None, list[str]]:
    for rb_id in primary.rollback_tasks:
        rb = tasks_by_id.get(rb_id)
        if rb and rb.task_type == TaskType.rollback:
            return rb.tool, list(rb.arguments)
    return None, []


def _build_rollback_plan_from_irm(
    irm: IRM, executed: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Build rollback plan from IRM rollback AssociatedTasks only."""
    tasks_by_id = {t.task_id: t for t in irm.get_all_tasks_flat()}
    plan: list[dict[str, Any]] = []
    for entry in executed:
        primary_id = entry["task_id"]
        primary = tasks_by_id.get(primary_id)
        rb_tool: str | None = None
        rb_args: list[str] = []
        if primary is not None:
            rb_tool, rb_args = _resolve_rollback(primary, tasks_by_id)
        if not rb_tool or not rb_args:
            continue
        plan.append(
            {
                "task_id": primary_id,
                "tool_id": rb_tool,
                "arguments": list(rb_args),
                "rollback_tool_id": rb_tool,
                "rollback_arguments": list(rb_args),
            }
        )
    return plan


def _parse_json_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except (json.JSONDecodeError, TypeError):
            pass
    return []


def _resolve_rollback_from_graph(
    primary: dict, rollback_by_id: dict[str, dict]
) -> tuple[str | None, list[str]]:
    for rb_id in _parse_json_list(primary.get("rollback_tasks_json")):
        rb = rollback_by_id.get(rb_id)
        if rb and rb.get("task_type") == "rollback":
            return rb.get("tool"), _parse_json_list(rb.get("arguments_json"))
    return None, []


def _to_rollback_entries(
    plan: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    entries: list[dict[str, Any]] = []
    missing: list[str] = []
    for item in plan:
        rb_tool = item.get("rollback_tool_id") or item.get("tool_id")
        rb_args = item.get("rollback_arguments") or item.get("arguments") or []
        if not rb_tool or not rb_args:
            missing.append(item["task_id"])
            continue
        entries.append(
            {
                "task_id": item["task_id"],
                "tool_id": rb_tool,
                "arguments": list(rb_args),
            }
        )
    return entries, missing


def _find_task_in_irm(irm: IRM, task_id: str) -> AssociatedTask | None:
    for task in irm.get_all_tasks_flat():
        if task.task_id == task_id:
            return task
    return None


def _irm_for_intent_id(intent_id: str) -> IRM:
    return IRM(
        intent_id=intent_id,
        action=IntentAction.allow,
        owner="system",
        metadata=IRMMetadata(raw_intent_in_NL=""),
    )


class TaskDeploymentModule:
    def __init__(self, logger_retriever: Any, registry: Any) -> None:
        self.logger = logger_retriever
        self.registry = registry

    def build_execution_graph(self, irm: IRM) -> nx.DiGraph:
        tasks = irm.get_all_tasks_flat()
        primary = [t for t in tasks if t.task_type == TaskType.primary]

        G = nx.DiGraph()
        G.add_nodes_from(t.task_id for t in primary)
        for task in primary:
            for dep_id in task.depends_on:
                if dep_id in G:
                    G.add_edge(dep_id, task.task_id)

        if not nx.is_directed_acyclic_graph(G):
            raise CyclicDependencyError(irm.intent_id)
        return G

    def get_execution_queue(self, irm: IRM) -> list[dict[str, Any]]:
        G = self.build_execution_graph(irm)
        tasks = irm.get_all_tasks_flat()
        tasks_by_id = {t.task_id: t for t in tasks}

        queue: list[dict[str, Any]] = []
        for task_id in nx.topological_sort(G):
            task = tasks_by_id[task_id]
            rb_tool, rb_args = _resolve_rollback(task, tasks_by_id)
            queue.append(
                {
                    "task_id": task.task_id,
                    "tool_id": task.tool,
                    "arguments": list(task.arguments),
                    "rollback_tool_id": rb_tool,
                    "rollback_arguments": rb_args,
                }
            )
        return queue

    def prepare_for_execution(
        self, irm: IRM, *, authorized_paths: set[str] | None = None
    ) -> list[dict[str, Any]]:
        """Persist graph with provisioning status and return execution queue."""
        validate_execution_plan(
            irm, self.registry, authorized_paths=authorized_paths
        )
        irm.intent_status = IntentStatus.provisioning
        self.logger.process_request(
            "task_deployment", "irm", "store", {"irm": irm}
        )
        return self.get_execution_queue(irm)

    def build_deletion_plan(self, intent_id: str) -> list[dict[str, Any]]:
        tasks = self.logger.process_request(
            "task_deployment",
            "task",
            "list_all_for_intent",
            {"intent_id": intent_id},
        )
        rollback_tasks = self.logger.process_request(
            "task_deployment",
            "task",
            "list_rollback_for_intent",
            {"intent_id": intent_id},
        )
        sorted_ids = self.logger.process_request(
            "task_deployment",
            "task",
            "topological_sort",
            {"intent_id": intent_id},
        )

        for task in [*tasks, *rollback_tasks]:
            tool = str(task.get("tool") or "")
            if not self.registry.is_allowed(tool) or self.registry.get_executable(tool) is None:
                self.logger.process_request(
                    "task_deployment",
                    "irm",
                    "update_status",
                    {"intent_id": intent_id, "status": "failed"},
                )
                raise SecurityError(
                    f"Persisted intent contains removed or disallowed tool '{tool}'; "
                    "manual intervention is required"
                )

        tasks_by_id = {t["task_id"]: t for t in tasks}
        rollback_by_id = {t["task_id"]: t for t in rollback_tasks}

        success_ids = {
            t["task_id"]
            for t in tasks
            if t.get("task_type") == "primary" and t.get("task_status") == "success"
        }
        deletion_order = [
            tid for tid in reversed(sorted_ids) if tid in success_ids
        ]

        plan: list[dict[str, Any]] = []
        for task_id in deletion_order:
            primary = tasks_by_id[task_id]
            rb_tool, rb_args = _resolve_rollback_from_graph(primary, rollback_by_id)
            plan.append(
                {
                    "task_id": task_id,
                    "tool_id": primary.get("tool", ""),
                    "arguments": _parse_json_list(primary.get("arguments_json")),
                    "rollback_tool_id": rb_tool,
                    "rollback_arguments": list(rb_args or []),
                }
            )
        return plan

    async def execute_intent(
        self,
        irm: IRM,
        retry_limit: int = 2,
        *,
        authorized_paths: set[str] | None = None,
    ) -> dict[str, Any]:
        validate_execution_plan(
            irm, self.registry, authorized_paths=authorized_paths
        )
        intent_id = irm.intent_id
        queue = self.get_execution_queue(irm)
        executed: list[dict[str, Any]] = []
        completed_task_ids: list[str] = []

        for task in queue:
            task_id = task["task_id"]
            tool_id = task["tool_id"]
            arguments = task["arguments"]
            associated = _find_task_in_irm(irm, task_id)
            if associated is not None:
                associated.task_status = TaskStatus.executing

            success = False
            stdout = ""
            stderr = ""
            last_error: str | None = None
            snapshot: dict[str, Any] = {}

            for _ in range(retry_limit):
                result = await _run_tool(self.registry, tool_id, arguments)
                success = bool(result.get("success"))
                stdout = str(result.get("stdout") or "")
                stderr = str(result.get("stderr") or "")
                last_error = result.get("error")
                snapshot = dict(result.get("snapshot") or {})

                status = "success" if success else "failure"
                await asyncio.to_thread(
                    self.logger.process_request,
                    "task_deployment",
                    "execution_log",
                    "store",
                    {
                        "intent_id": intent_id,
                        "task_id": task_id,
                        "tool_id": tool_id,
                        "arguments": argv_to_dict(tool_id, arguments),
                        "success": success,
                        "stdout": stdout,
                        "stderr": stderr,
                        "error": last_error,
                        "snapshot": snapshot,
                    },
                )
                await asyncio.to_thread(
                    self.logger.process_request,
                    "task_deployment",
                    "task",
                    "update_status",
                    {
                        "task_id": task_id,
                        "status": status,
                        "snapshot_json": json.dumps(snapshot),
                    },
                )
                if success:
                    break

            if success:
                if associated is not None:
                    associated.task_status = TaskStatus.success
                executed.append(
                    {"task_id": task_id, "tool_id": tool_id, "snapshot": snapshot}
                )
                completed_task_ids.append(task_id)
                continue

            if associated is not None:
                associated.task_status = TaskStatus.failure
            rollback_plan = _build_rollback_plan_from_irm(irm, executed)
            await asyncio.to_thread(
                self.logger.process_request,
                "task_deployment",
                "irm",
                "update_status",
                {"intent_id": intent_id, "status": "failed"},
            )
            return {
                "status": "pending_rollback",
                "failed_task": task_id,
                "error": last_error or "Task execution failed",
                "rollback_plan": rollback_plan,
                "completed_task_ids": completed_task_ids,
            }

        irm.intent_status = IntentStatus.active
        await asyncio.to_thread(
            self.logger.process_request,
            "task_deployment",
            "irm",
            "update_status",
            {"intent_id": intent_id, "status": "active"},
        )
        await asyncio.to_thread(
            self.logger.process_request,
            "task_deployment",
            "irm",
            "store",
            {"irm": irm},
        )
        return {
            "status": "success",
            "completed_task_ids": completed_task_ids,
        }

    async def execute_rollback(
        self,
        irm: IRM,
        rollback_plan: list[dict[str, Any]],
        *,
        reverse: bool = True,
    ) -> dict[str, Any]:
        intent_id = irm.intent_id
        entries = reversed(rollback_plan) if reverse else rollback_plan

        for entry in entries:
            task_id = entry["task_id"]
            tool_id = entry["tool_id"]
            arguments = entry.get("arguments") or []

            if not self.registry.is_allowed(tool_id):
                return {
                    "status": "failed",
                    "failed_task": task_id,
                    "error": f"Removed or disallowed rollback tool: {tool_id}",
                }
            try:
                args_dict = validate_tool_arguments(
                    tool_id, argv_to_dict(tool_id, list(arguments))
                )
                sanitize_arguments(tool_id, args_dict)
            except SecurityError as exc:
                return {
                    "status": "failed",
                    "failed_task": task_id,
                    "error": str(exc),
                }

            result = await _run_tool(self.registry, tool_id, arguments)
            success = bool(result.get("success"))
            stdout = str(result.get("stdout") or "")
            stderr = str(result.get("stderr") or "")
            error = result.get("error")
            snapshot = dict(result.get("snapshot") or {})

            await asyncio.to_thread(
                self.logger.process_request,
                "task_deployment",
                "execution_log",
                "store",
                {
                    "intent_id": intent_id,
                    "task_id": task_id,
                    "tool_id": tool_id,
                    "arguments": argv_to_dict(tool_id, arguments),
                    "success": success,
                    "stdout": stdout,
                    "stderr": stderr,
                    "error": error,
                    "snapshot": snapshot,
                },
            )
            status = "success" if success else "failure"
            await asyncio.to_thread(
                self.logger.process_request,
                "task_deployment",
                "task",
                "update_status",
                {
                    "task_id": task_id,
                    "status": status,
                    "snapshot_json": json.dumps(snapshot),
                },
            )

            if not success:
                return {
                    "status": "failed",
                    "failed_task": task_id,
                    "error": error or "Rollback execution failed",
                }

        return {"status": "success"}

    async def confirm_rollback(
        self,
        intent_id: str,
        interaction_id: str,
        approved: bool,
        rollback_plan: list[dict[str, Any]],
    ) -> dict[str, Any]:
        from modules.user_interaction import get_user_interaction

        ui = get_user_interaction()
        ui.record_rollback_response(interaction_id, approved)

        if not approved:
            return {
                "success": False,
                "cancelled": True,
                "rollback_succeeded": False,
                "error": None,
            }

        entries, missing = _to_rollback_entries(rollback_plan)
        if missing and not entries:
            ui.notify_execution_failed(
                intent_id,
                missing[0],
                "No rollback available",
                False,
                missing,
            )
            return {
                "success": False,
                "rollback_succeeded": False,
                "error": "No rollback available",
            }

        result = await self.execute_rollback(
            _irm_for_intent_id(intent_id), entries
        )
        if result["status"] != "success":
            failed = result.get("failed_task")
            remaining = [e["task_id"] for e in entries if e["task_id"] != failed]
            ui.notify_execution_failed(
                intent_id,
                str(failed),
                result.get("error") or "Rollback failed",
                False,
                remaining,
            )
            return {
                "success": False,
                "rollback_succeeded": False,
                "error": result.get("error"),
            }

        await asyncio.to_thread(
            self.logger.process_request,
            "task_deployment",
            "irm",
            "update_status",
            {"intent_id": intent_id, "status": "provisioning"},
        )
        return {"success": True, "rollback_succeeded": True, "error": None}

    async def propose_deletion(self, intent_id: str) -> dict[str, Any]:
        from modules.user_interaction import get_user_interaction

        intent = self.logger.process_request(
            "task_deployment", "irm", "get", {"intent_id": intent_id}
        )
        if intent is None:
            return {
                "status": "error",
                "success": False,
                "error": f"Intent {intent_id} not found",
            }
        if intent.get("intent_status") != "active":
            return {
                "status": "error",
                "success": False,
                "error": f"Intent {intent_id} is not active",
            }

        get_user_interaction().initiate_deletion(intent_id)

        try:
            plan = self.build_deletion_plan(intent_id)
        except (CyclicDependencyError, SecurityError) as exc:
            return {"status": "error", "success": False, "error": str(exc)}

        if not plan:
            await asyncio.to_thread(
                self.logger.process_request,
                "task_deployment",
                "irm",
                "update_status",
                {"intent_id": intent_id, "status": "deleted"},
            )
            return {"status": "deleted", "success": True}

        interaction_id = get_user_interaction().present_deletion_plan(
            intent_id, plan
        )
        return {
            "status": "pending_approval",
            "interaction_id": interaction_id,
            "deletion_plan": plan,
        }

    async def confirm_deletion(
        self, intent_id: str, interaction_id: str, approved: bool
    ) -> dict[str, Any]:
        from modules.user_interaction import get_user_interaction

        ui = get_user_interaction()
        ui.record_deletion_response(interaction_id, approved)

        if not approved:
            return {
                "success": False,
                "cancelled": True,
                "failed_task_id": None,
                "error": None,
            }

        intent = self.logger.process_request(
            "task_deployment", "irm", "get", {"intent_id": intent_id}
        )
        if intent is None:
            return {
                "success": False,
                "failed_task_id": None,
                "error": f"Intent {intent_id} not found",
            }
        if intent.get("intent_status") != "active":
            return {
                "success": False,
                "failed_task_id": None,
                "error": f"Intent {intent_id} is not active",
            }

        try:
            plan = self.build_deletion_plan(intent_id)
        except (CyclicDependencyError, SecurityError) as exc:
            return {
                "success": False,
                "failed_task_id": None,
                "error": str(exc),
            }

        if not plan:
            await asyncio.to_thread(
                self.logger.process_request,
                "task_deployment",
                "irm",
                "update_status",
                {"intent_id": intent_id, "status": "deleted"},
            )
            ui.notify_deletion_complete(intent_id)
            return {"success": True, "failed_task_id": None, "error": None}

        rollback_entries, missing = _to_rollback_entries(plan)
        if missing:
            ui.notify_deletion_failed(
                intent_id,
                missing[0],
                "No rollback available",
                missing,
            )
            return {
                "success": False,
                "failed_task_id": missing[0],
                "error": "No rollback available",
            }

        rollback_result = await self.execute_rollback(
            _irm_for_intent_id(intent_id),
            rollback_entries,
            reverse=False,
        )
        if rollback_result["status"] != "success":
            failed_task = rollback_result.get("failed_task")
            remaining = [
                e["task_id"]
                for e in rollback_entries
                if e["task_id"] != failed_task
            ]
            ui.notify_deletion_failed(
                intent_id,
                failed_task,
                rollback_result.get("error") or "Rollback execution failed",
                remaining,
            )
            return {
                "success": False,
                "failed_task_id": failed_task,
                "error": rollback_result.get("error"),
            }

        await asyncio.to_thread(
            self.logger.process_request,
            "task_deployment",
            "irm",
            "update_status",
            {"intent_id": intent_id, "status": "deleted"},
        )
        ui.notify_deletion_complete(intent_id)
        return {"success": True, "failed_task_id": None, "error": None}


_module: TaskDeploymentModule | None = None


def get_task_deployer() -> TaskDeploymentModule:
    global _module
    if _module is None:
        from modules.logger_retriever import get_logger_retriever
        from tools.registry import get_registry

        _module = TaskDeploymentModule(
            logger_retriever=get_logger_retriever(),
            registry=get_registry(),
        )
    return _module
