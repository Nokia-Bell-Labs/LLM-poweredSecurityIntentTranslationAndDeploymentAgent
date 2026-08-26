"""Pydantic v2 IRM models — aligned with source-of-truth.md § Core Data Model."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Union
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator


class IntentStatus(str, Enum):
    active = "active"
    failed = "failed"
    deleted = "deleted"
    provisioning = "provisioning"


class IntentAction(str, Enum):
    allow = "allow"
    deny = "deny"
    create = "create"
    delete = "delete"
    update = "update"


class TaskStatus(str, Enum):
    pending = "pending"
    executing = "executing"
    success = "success"
    failure = "failure"


class TaskType(str, Enum):
    primary = "primary"
    rollback = "rollback"


class Scope(BaseModel):
    type: str  # e.g. "path", "user", "group"
    value: str  # e.g. "/srv/data", "alice", "devs"


class ConditionRule(BaseModel):
    field: Any
    operator: str
    value: Any


class ConditionNode(BaseModel):
    """Design-aligned recursive conditions (combiner + rules)."""

    combiner: Literal["AND", "OR", "NOT"] = "AND"
    rules: list[Union[ConditionRule, "ConditionNode"]] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _reject_legacy_shapes(cls, data: Any) -> Any:
        if data is None:
            return {"combiner": "AND", "rules": []}
        if isinstance(data, list):
            raise ValueError(
                'conditions must be an object with "combiner" and "rules", not a list'
            )
        if not isinstance(data, dict):
            return data
        if "conditions" in data or "condition_combiner" in data:
            raise ValueError(
                'legacy ConditionGroup shape is not supported; use {"combiner", "rules"}'
            )
        if "combiner" not in data or "rules" not in data:
            raise ValueError(
                'conditions object must include both "combiner" and "rules" keys'
            )
        return data

    @model_validator(mode="before")
    @classmethod
    def _coerce_rules(cls, data: Any) -> Any:
        if not isinstance(data, dict) or "rules" not in data:
            return data
        rules = data.get("rules")
        if not isinstance(rules, list):
            return data
        coerced: list[Any] = []
        for item in rules:
            if isinstance(item, dict):
                if "combiner" in item and "rules" in item:
                    coerced.append(item)
                elif "field" in item and "operator" in item:
                    coerced.append(item)
                else:
                    raise ValueError(
                        "each rule must be a leaf {field, operator, value} "
                        "or nested {combiner, rules}"
                    )
            else:
                coerced.append(item)
        out = dict(data)
        out["rules"] = coerced
        return out


def _coerce_task_arguments_list(tool: str, raw: Any) -> list[str]:
    """LLM / tool-mapping often emit arguments as an object; IRM stores positional argv as list[str]."""
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, dict):
        from tools.tool_docs import get_args_order

        order = get_args_order(tool)
        if order:
            return [str(raw[k]) for k in order if k in raw]
        return [str(raw[k]) for k in sorted(raw.keys())]
    return [str(raw)]


class AssociatedTask(BaseModel):
    task_id: str = Field(default_factory=lambda: str(uuid4()))
    tool: str  # tool_id from whitelist
    arguments: list[str] = Field(default_factory=list)
    task_status: TaskStatus = TaskStatus.pending  # named task_status, not status
    depends_on: list[str] = Field(default_factory=list)  # list of task_ids
    reasoning_id: str | None = None
    task_type: TaskType = TaskType.primary
    rollback_tasks: list[str] = Field(default_factory=list)  # list of task_ids

    @model_validator(mode="before")
    @classmethod
    def _normalize_tool_and_arguments(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        tid = out.get("tool_id")
        if tid and not out.get("tool"):
            out["tool"] = str(tid)
        tool = str(out.get("tool") or "")
        out["arguments"] = _coerce_task_arguments_list(tool, out.get("arguments"))
        ts = out.get("task_status")
        if ts == "running":
            out["task_status"] = "executing"
        return out


class IRMMetadata(BaseModel):
    raw_intent_in_NL: str
    version: str = "1.0"
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class IRM(BaseModel):
    intent_id: str = Field(default_factory=lambda: str(uuid4()))
    intent_status: IntentStatus = IntentStatus.provisioning  # named intent_status, not status
    action: IntentAction
    scope: list[Scope] = Field(default_factory=list)
    conditions: ConditionNode = Field(
        default_factory=lambda: ConditionNode(combiner="AND", rules=[])
    )
    owner: str
    parent_id: str | None = None
    depends_on: list[str] = Field(default_factory=list)  # list of intent_ids
    sub_intents: list["IRM"] = Field(default_factory=list)
    metadata: IRMMetadata
    associated_tasks: list[AssociatedTask] = Field(default_factory=list)
    reasoning_id: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _reject_legacy_conditions(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        conditions = data.get("conditions")
        if isinstance(conditions, list):
            raise ValueError(
                'conditions must be an object with "combiner" and "rules", not a list'
            )
        return data

    def to_full_dict(self) -> dict:
        return self.model_dump(mode="json")

    def to_neo4j_dict(self) -> dict:
        """Scalar Intent properties for Neo4j node SET — nested data stored as graph."""
        return {
            "intent_id": self.intent_id,
            "intent_status": self.intent_status.value,
            "action": self.action.value,
            "owner": self.owner,
            "parent_id": self.parent_id,
            "raw_intent": self.metadata.raw_intent_in_NL,
            "version": self.metadata.version,
            "timestamp": self.metadata.timestamp,
            "reasoning_id": self.reasoning_id,
        }

    def get_all_tasks_flat(self) -> list[AssociatedTask]:
        tasks = list(self.associated_tasks)
        for sub in self.sub_intents:
            tasks.extend(sub.get_all_tasks_flat())
        return tasks


ConditionNode.model_rebuild()
IRM.model_rebuild()
