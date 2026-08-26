"""Neo4j graph persistence round-trip tests for IRM scope, conditions, and dependencies."""

from __future__ import annotations

import uuid

import pytest

from datastores.neo4j_store import Neo4jStore
from models.irm import (
    AssociatedTask,
    ConditionNode,
    ConditionRule,
    IRM,
    IRMMetadata,
    IntentAction,
    Scope,
)

pytestmark = pytest.mark.neo4j


def _neo4j_available() -> bool:
    try:
        from django.conf import settings

        store = Neo4jStore(
            settings.NEO4J_URI,
            settings.NEO4J_USER,
            settings.NEO4J_PASSWORD,
        )
        store.close()
        return True
    except Exception:
        return False


@pytest.fixture
def neo4j_store():
    if not _neo4j_available():
        pytest.skip("Neo4j not available")
    from django.conf import settings

    store = Neo4jStore(
        settings.NEO4J_URI,
        settings.NEO4J_USER,
        settings.NEO4J_PASSWORD,
    )
    yield store
    with store.driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")
    store.close()


def _metadata(text: str = "test") -> IRMMetadata:
    return IRMMetadata(raw_intent_in_NL=text)


def _build_irm_with_graph_features(root_id: str, child_id: str, dep_id: str) -> IRM:
    dep_intent = IRM(
        intent_id=dep_id,
        action=IntentAction.allow,
        owner="dep_owner",
        metadata=_metadata("dependency intent"),
    )
    child = IRM(
        intent_id=child_id,
        action=IntentAction.allow,
        owner="child_owner",
        scope=[Scope(type="path", value="/child")],
        conditions=ConditionNode(
            combiner="OR",
            rules=[ConditionRule(field="mode", operator="==", value="755")],
        ),
        metadata=_metadata("child intent"),
        associated_tasks=[
            AssociatedTask(
                task_id=str(uuid.uuid4()),
                tool="chmod",
                arguments=["/child", "755"],
            )
        ],
    )
    root = IRM(
        intent_id=root_id,
        action=IntentAction.allow,
        owner="root_owner",
        scope=[
            Scope(type="path", value="/srv/data"),
            Scope(type="user", value="alice"),
        ],
        conditions=ConditionNode(
            combiner="AND",
            rules=[
                ConditionRule(field="size", operator=">", value="100"),
                ConditionNode(
                    combiner="NOT",
                    rules=[
                        ConditionRule(field="hidden", operator="==", value="true")
                    ],
                ),
            ],
        ),
        depends_on=[dep_id],
        metadata=_metadata("root intent"),
        associated_tasks=[
            AssociatedTask(
                task_id=str(uuid.uuid4()),
                tool="setfacl",
                arguments=["/srv/data", "u:alice:r--"],
            )
        ],
        sub_intents=[child],
    )
    # Persist dependency intent first so DEPENDS_ON MERGE succeeds
    return root, dep_intent


@pytest.mark.skipif(not _neo4j_available(), reason="Neo4j not available")
def test_save_load_round_trip_scope_conditions_deps(neo4j_store):
    root_id = str(uuid.uuid4())
    child_id = str(uuid.uuid4())
    dep_id = str(uuid.uuid4())
    root, dep = _build_irm_with_graph_features(root_id, child_id, dep_id)

    neo4j_store.save_intent(dep)
    neo4j_store.save_intent(root)

    loaded = neo4j_store.load_intent_tree(root_id)
    assert loaded is not None
    assert loaded.intent_id == root_id
    assert len(loaded.scope) == 2
    assert loaded.scope[0].type == "path"
    assert loaded.conditions.combiner == "AND"
    assert len(loaded.conditions.rules) == 2
    nested = loaded.conditions.rules[1]
    assert isinstance(nested, ConditionNode)
    assert nested.combiner == "NOT"
    assert loaded.depends_on == [dep_id]
    assert len(loaded.sub_intents) == 1
    assert loaded.sub_intents[0].intent_id == child_id
    assert len(loaded.sub_intents[0].associated_tasks) == 1
    assert len(loaded.associated_tasks) == 1


@pytest.mark.skipif(not _neo4j_available(), reason="Neo4j not available")
def test_resave_clears_stale_scope_nodes(neo4j_store):
    intent_id = str(uuid.uuid4())
    irm = IRM(
        intent_id=intent_id,
        action=IntentAction.allow,
        owner="u1",
        scope=[Scope(type="path", value="/a")],
        metadata=_metadata("shrink scope"),
    )
    neo4j_store.save_intent(irm)

    irm.scope = []
    neo4j_store.save_intent(irm)

    loaded = neo4j_store.load_intent_tree(intent_id)
    assert loaded is not None
    assert loaded.scope == []


@pytest.mark.skipif(not _neo4j_available(), reason="Neo4j not available")
def test_sub_intent_tasks_linked_to_child_intent(neo4j_store):
    root_id = str(uuid.uuid4())
    child_id = str(uuid.uuid4())
    child_task_id = str(uuid.uuid4())
    child = IRM(
        intent_id=child_id,
        action=IntentAction.allow,
        owner="c",
        metadata=_metadata("child"),
        associated_tasks=[
            AssociatedTask(task_id=child_task_id, tool="chmod", arguments=["/x", "755"])
        ],
    )
    root = IRM(
        intent_id=root_id,
        action=IntentAction.allow,
        owner="r",
        metadata=_metadata("root"),
        sub_intents=[child],
    )
    neo4j_store.save_intent(root)

    loaded_child = neo4j_store.load_intent_tree(child_id)
    loaded_root = neo4j_store.load_intent_tree(root_id)
    assert loaded_child is not None
    assert len(loaded_child.associated_tasks) == 1
    assert loaded_child.associated_tasks[0].task_id == child_task_id
    assert loaded_root is not None
    assert len(loaded_root.associated_tasks) == 0
