"""Reconstruct IRM instances from Neo4j graph query results."""

from __future__ import annotations

import json
from typing import Any

from models.irm import (
    AssociatedTask,
    ConditionNode,
    ConditionRule,
    IRM,
    IRMMetadata,
    IntentAction,
    IntentStatus,
    Scope,
    TaskStatus,
    TaskType,
)


def _parse_json_value(raw: Any) -> Any:
    if raw is None:
        return None
    if isinstance(raw, (dict, list)):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return raw
    return raw


def _task_from_neo4j(props: dict[str, Any]) -> AssociatedTask:
    arguments = _parse_json_value(props.get("arguments_json")) or []
    rollback_tasks = _parse_json_value(props.get("rollback_tasks_json")) or []
    if not isinstance(arguments, list):
        arguments = [str(arguments)]
    if not isinstance(rollback_tasks, list):
        rollback_tasks = [str(rollback_tasks)]
    return AssociatedTask(
        task_id=str(props["task_id"]),
        tool=str(props.get("tool") or ""),
        arguments=[str(x) for x in arguments],
        task_status=TaskStatus(props.get("task_status", "pending")),
        depends_on=list(props.get("depends_on") or []),
        reasoning_id=props.get("reasoning_id"),
        task_type=TaskType(props.get("task_type", "primary")),
        rollback_tasks=[str(x) for x in rollback_tasks],
    )


def _condition_node_from_graph(
    group_props: dict[str, Any],
    rules_data: list[dict[str, Any]],
) -> ConditionNode:
    rules: list[ConditionRule | ConditionNode] = []
    for item in sorted(rules_data, key=lambda r: r.get("order", 0)):
        if item.get("node_type") == "group":
            rules.append(
                _condition_node_from_graph(
                    item["props"],
                    item.get("children", []),
                )
            )
        else:
            props = item.get("props", item)
            rules.append(
                ConditionRule(
                    field=props.get("field"),
                    operator=str(props.get("operator", "")),
                    value=props.get("value"),
                )
            )
    return ConditionNode(
        combiner=group_props.get("combiner", "AND"),
        rules=rules,
    )


def build_irm_from_graph_record(record: dict[str, Any]) -> IRM:
    """Build an IRM from a flattened graph record produced by Neo4jStore.load_intent_tree."""
    intent = record["intent"]
    metadata = IRMMetadata(
        raw_intent_in_NL=str(intent.get("raw_intent") or ""),
        version=str(intent.get("version") or "1.0"),
        timestamp=str(intent.get("timestamp") or ""),
    )

    scope = [
        Scope(type=str(s["type"]), value=str(s["value"]))
        for s in record.get("scope", [])
    ]

    conditions_data = record.get("conditions")
    if conditions_data and conditions_data.get("props"):
        conditions = _condition_node_from_graph(
            conditions_data["props"],
            conditions_data.get("rules", []),
        )
    else:
        conditions = ConditionNode(combiner="AND", rules=[])

    associated_tasks = [
        _task_from_neo4j(t) for t in record.get("associated_tasks", [])
    ]

    sub_intents = [
        build_irm_from_graph_record(child) for child in record.get("sub_intents", [])
    ]

    return IRM(
        intent_id=str(intent["intent_id"]),
        intent_status=IntentStatus(intent.get("intent_status", "provisioning")),
        action=IntentAction(intent["action"]),
        scope=scope,
        conditions=conditions,
        owner=str(intent.get("owner") or ""),
        parent_id=intent.get("parent_id"),
        depends_on=[str(d) for d in record.get("depends_on", [])],
        sub_intents=sub_intents,
        metadata=metadata,
        associated_tasks=associated_tasks,
        reasoning_id=intent.get("reasoning_id"),
    )
