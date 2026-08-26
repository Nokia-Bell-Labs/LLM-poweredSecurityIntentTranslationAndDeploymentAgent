"""Canonical data-type conversions and API DTO serializers."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, TypedDict

from models.irm import IRM, TaskType
from tools.tool_docs import get_args_order

_PLANNING_SUB_INTENT_FROM_TASK_RE = re.compile(r"^(si_\d+)_")


class ExecutionQueueItem(TypedDict, total=False):
    task_id: str
    tool_id: str
    arguments: list[str]
    rollback_tool_id: str | None
    rollback_arguments: list[str]


RollbackPlanItem = ExecutionQueueItem


class ActiveIntentSummary(TypedDict):
    intent_id: str
    raw_intent: str
    action: str
    owner: str
    created_at: str


class ExecutionLogDTO(TypedDict, total=False):
    log_id: str
    task_id: str
    tool_id: str
    arguments: dict[str, Any]
    success: bool
    stdout: str
    stderr: str
    error: str | None
    created_at: str


def argv_to_dict(tool_id: str, arguments: list[str]) -> dict[str, Any]:
    """Convert positional argv to named dict for Mongo execution logs."""
    order = get_args_order(tool_id)
    if order:
        return {
            order[i]: arguments[i]
            for i in range(min(len(order), len(arguments)))
        }
    return {f"arg_{i}": v for i, v in enumerate(arguments)}


def _iso_datetime(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def serialize_intent_for_api(neo4j_dict: dict[str, Any]) -> ActiveIntentSummary:
    created = neo4j_dict.get("created_at") or neo4j_dict.get("timestamp") or ""
    return {
        "intent_id": str(neo4j_dict.get("intent_id") or ""),
        "raw_intent": str(
            neo4j_dict.get("raw_intent")
            or neo4j_dict.get("raw_intent_in_NL")
            or ""
        ),
        "action": str(neo4j_dict.get("action") or ""),
        "owner": str(neo4j_dict.get("owner") or ""),
        "created_at": _iso_datetime(created),
    }


def serialize_execution_log(mongo_dict: dict[str, Any]) -> ExecutionLogDTO:
    return {
        "log_id": str(mongo_dict.get("log_id") or ""),
        "task_id": str(mongo_dict.get("task_id") or ""),
        "tool_id": str(mongo_dict.get("tool_id") or ""),
        "arguments": dict(mongo_dict.get("arguments") or {}),
        "success": bool(mongo_dict.get("success")),
        "stdout": str(mongo_dict.get("stdout") or ""),
        "stderr": str(mongo_dict.get("stderr") or ""),
        "error": mongo_dict.get("error"),
        "created_at": _iso_datetime(mongo_dict.get("created_at")),
    }


class ReasoningLogDTO(TypedDict, total=False):
    reasoning_id: str
    intent_id: str
    module: str
    operation: str
    summary: str
    created_at: str


class InteractionLogDTO(TypedDict, total=False):
    interaction_id: str
    intent_id: str
    interaction_type: str
    message: str
    user_response: str | None
    created_at: str


class SubIntentAuditSummary(TypedDict, total=False):
    intent_id: str
    parent_id: str | None
    action: str
    raw_intent: str
    planning_sub_intent_id: str
    primary_task_count: int


def serialize_reasoning_log(mongo_dict: dict[str, Any]) -> ReasoningLogDTO:
    return {
        "reasoning_id": str(mongo_dict.get("reasoning_id") or ""),
        "intent_id": str(mongo_dict.get("intent_id") or ""),
        "module": str(mongo_dict.get("module") or ""),
        "operation": str(mongo_dict.get("operation") or ""),
        "summary": str(mongo_dict.get("summary") or ""),
        "created_at": _iso_datetime(mongo_dict.get("created_at")),
    }


def serialize_interaction_log(mongo_dict: dict[str, Any]) -> InteractionLogDTO:
    return {
        "interaction_id": str(mongo_dict.get("interaction_id") or ""),
        "intent_id": str(mongo_dict.get("intent_id") or ""),
        "interaction_type": str(mongo_dict.get("interaction_type") or ""),
        "message": str(mongo_dict.get("message") or ""),
        "user_response": mongo_dict.get("user_response"),
        "created_at": _iso_datetime(mongo_dict.get("created_at")),
    }


def _planning_sub_intent_id_from_irm(irm: IRM) -> str:
    for task in irm.associated_tasks:
        if task.task_type != TaskType.primary:
            continue
        match = _PLANNING_SUB_INTENT_FROM_TASK_RE.match(task.task_id)
        if match:
            return match.group(1)
    return "root"


def serialize_sub_intents_for_audit(irm: IRM) -> list[SubIntentAuditSummary]:
    """Flatten nested sub_intents (not root) for audit structure display."""
    out: list[SubIntentAuditSummary] = []

    def _walk(node: IRM) -> None:
        for child in node.sub_intents:
            meta = child.metadata
            planning_id = ""
            if hasattr(meta, "model_dump"):
                planning_id = str((meta.model_dump() or {}).get("sub_intent_id") or "")
            elif isinstance(meta, dict):
                planning_id = str(meta.get("sub_intent_id") or "")
            primary_count = sum(
                1 for t in child.associated_tasks if t.task_type.value == "primary"
            )
            out.append({
                "intent_id": child.intent_id,
                "parent_id": child.parent_id,
                "action": child.action.value,
                "raw_intent": child.metadata.raw_intent_in_NL,
                "planning_sub_intent_id": planning_id,
                "primary_task_count": primary_count,
            })
            _walk(child)

    _walk(irm)

    if not out:
        primary_count = sum(
            1 for t in irm.associated_tasks if t.task_type.value == "primary"
        )
        if primary_count:
            out.append({
                "intent_id": irm.intent_id,
                "parent_id": None,
                "action": irm.action.value,
                "raw_intent": irm.metadata.raw_intent_in_NL,
                "planning_sub_intent_id": _planning_sub_intent_id_from_irm(irm),
                "primary_task_count": primary_count,
            })

    return out


def format_tool_context_from_docs(docs: list[dict]) -> str:
    """Build AVAILABLE TOOLS prompt block from vector-store query results."""
    if not docs:
        return ""
    blocks = ["---\nAVAILABLE TOOLS (whitelisted):"]
    for doc in docs:
        if not isinstance(doc, dict):
            continue
        tool_id = doc.get("tool_id", "")
        content = doc.get("content", "")
        if tool_id and content:
            blocks.append("---")
            blocks.append(content)
    blocks.append("---")
    return "\n".join(blocks) + "\n"


def format_policies_block(policies: list[str]) -> str:
    if not policies:
        return ""
    lines = "\n".join(f"- {p}" for p in policies)
    return f"Relevant domain policies:\n{lines}\n"
