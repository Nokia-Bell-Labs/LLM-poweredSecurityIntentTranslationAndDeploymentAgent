"""Unit tests for models.irm — Intent Representation Model."""

from __future__ import annotations

import json

import pytest

from models.irm import (
    AssociatedTask,
    ConditionNode,
    ConditionRule,
    IRM,
    IRMMetadata,
    IntentStatus,
    TaskStatus,
)


def _metadata(text: str = "test intent") -> IRMMetadata:
    return IRMMetadata(raw_intent_in_NL=text)


def _empty_conditions() -> ConditionNode:
    return ConditionNode(combiner="AND", rules=[])


def build_sample_irm() -> IRM:
    return IRM(
        action="allow",
        owner="user1",
        metadata=_metadata("allow read /srv/reports"),
        associated_tasks=[
            AssociatedTask(tool="chmod", arguments=["/srv/reports", "755"]),
        ],
    )


def build_sample_irm_with_conditions() -> IRM:
    return IRM(
        action="allow",
        owner="user1",
        metadata=_metadata("conditional intent"),
        conditions=ConditionNode(
            combiner="AND",
            rules=[ConditionRule(field="size", operator=">", value=100)],
        ),
    )


def build_sample_irm_with_nested_conditions() -> IRM:
    return IRM(
        action="allow",
        owner="user1",
        metadata=_metadata("nested conditions"),
        conditions=ConditionNode(
            combiner="AND",
            rules=[
                ConditionRule(field="size", operator=">", value=100),
                ConditionNode(
                    combiner="OR",
                    rules=[
                        ConditionRule(field="owner", operator="==", value="alice"),
                        ConditionRule(field="owner", operator="==", value="bob"),
                    ],
                ),
            ],
        ),
    )


def build_sample_irm_with_subintent() -> IRM:
    child = IRM(
        action="allow",
        owner="u1",
        metadata=_metadata("child intent"),
        associated_tasks=[AssociatedTask(tool="chown", arguments=["alice", "/srv"])],
    )
    return IRM(
        action="allow",
        owner="u1",
        metadata=_metadata("parent intent"),
        associated_tasks=[AssociatedTask(tool="chmod", arguments=["/srv", "755"])],
        sub_intents=[child],
    )


def test_default_intent_status_is_provisioning():
    irm = IRM(
        action="allow",
        owner="user1",
        metadata={"raw_intent_in_NL": "test"},
    )
    assert irm.intent_status == IntentStatus.provisioning


def test_default_task_status_is_pending():
    task = AssociatedTask(tool="chmod", arguments=["/srv", "750"])
    assert task.task_status == TaskStatus.pending


def test_associated_task_dict_arguments_coerced_to_ordered_list():
    t = AssociatedTask(
        tool="setfacl",
        arguments={"path": "/srv/finance", "acl_spec": "u:bob:---"},
    )
    assert t.arguments == ["/srv/finance", "u:bob:---"]

    r = AssociatedTask(
        tool="setfacl",
        arguments={
            "path": "/srv/finance",
            "acl_spec": "u:bob",
            "replace_entire_acl": "true",
        },
    )
    assert r.arguments == ["/srv/finance", "u:bob", "true"]


def test_associated_task_tool_id_alias_fills_tool():
    t = AssociatedTask(tool_id="chmod", arguments={"path": "/x", "mode": "755"})
    assert t.tool == "chmod"
    assert t.arguments == ["/x", "755"]


def test_to_full_dict_serializes_enums_as_strings():
    irm = build_sample_irm()
    d = irm.to_full_dict()
    assert d["intent_status"] == "provisioning"
    assert d["associated_tasks"][0]["task_status"] == "pending"
    assert d["action"] == "allow"
    assert d["conditions"] == {"combiner": "AND", "rules": []}


def test_to_neo4j_dict_scalar_only():
    irm = build_sample_irm()
    d = irm.to_neo4j_dict()
    assert "associated_tasks" not in d
    assert "sub_intents" not in d
    assert "scope_json" not in d
    assert "conditions_json" not in d
    assert "depends_on_json" not in d
    assert d["intent_id"] == irm.intent_id
    assert d["action"] == "allow"


def test_conditions_object_structure():
    irm = build_sample_irm_with_conditions()
    assert irm.conditions.combiner == "AND"
    assert len(irm.conditions.rules) == 1
    assert irm.conditions.rules[0].field == "size"


def test_nested_conditions_structure():
    irm = build_sample_irm_with_nested_conditions()
    assert irm.conditions.combiner == "AND"
    assert len(irm.conditions.rules) == 2
    nested = irm.conditions.rules[1]
    assert isinstance(nested, ConditionNode)
    assert nested.combiner == "OR"
    assert len(nested.rules) == 2


def test_not_combiner_accepted():
    node = ConditionNode(
        combiner="NOT",
        rules=[ConditionRule(field="x", operator="==", value=1)],
    )
    assert node.combiner == "NOT"


def test_rejects_legacy_conditions_list():
    with pytest.raises(ValueError, match="not a list"):
        IRM(
            action="allow",
            owner="u1",
            conditions=[],
            metadata=_metadata("x"),
        )


def test_rejects_legacy_condition_group_shape():
    with pytest.raises(ValueError, match="legacy ConditionGroup"):
        ConditionNode.model_validate(
            {
                "conditions": [{"field": "a", "operator": "==", "value": 1}],
                "condition_combiner": "AND",
            }
        )


def test_get_all_tasks_flat_includes_sub_intent_tasks():
    parent = build_sample_irm_with_subintent()
    tasks = parent.get_all_tasks_flat()
    assert len(tasks) == 2


def test_conditions_default_empty_object():
    irm = IRM(
        action="allow",
        owner="u1",
        metadata=_metadata("x"),
    )
    assert irm.conditions.combiner == "AND"
    assert irm.conditions.rules == []


def test_sub_intents_recursive():
    child = IRM(action="allow", owner="u1", metadata=_metadata("c"))
    parent = IRM(
        action="allow",
        owner="u1",
        sub_intents=[child],
        metadata=_metadata("p"),
    )
    assert len(parent.sub_intents) == 1
    assert isinstance(parent.sub_intents[0], IRM)
