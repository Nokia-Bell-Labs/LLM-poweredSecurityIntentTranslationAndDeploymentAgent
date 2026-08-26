"""
Neo4j graph store for intents, tasks, tools, and dependencies.

Property names align with models/irm.py (intent_status, task_status) rather than
generic ``status``. Relationship MERGE is used for idempotent writes (see plan).
Topological sort uses edges prerequisite -> dependent so NetworkX order matches
``to_task`` runs before ``from_task`` for (t1)-[:DEPENDS_ON]->(t2).

Scope, conditions, and intent-level depends_on are stored as graph nodes/edges.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from uuid import uuid4

import networkx as nx
from neo4j import GraphDatabase
from neo4j.exceptions import ServiceUnavailable

from django.conf import settings

from models.irm import ConditionNode, ConditionRule, IRM
from models.irm_neo4j import build_irm_from_graph_record

logger = logging.getLogger(__name__)


class CyclicDependencyError(Exception):
    """Raised when task dependency graph contains a cycle."""

    def __init__(self, intent_id: str) -> None:
        super().__init__(f"Cyclic dependency detected in tasks for intent {intent_id}")
        self.intent_id = intent_id


def _node_props(node) -> dict:
    """Convert a Neo4j Node to a plain property dict."""
    return {k: node[k] for k in node.keys()}


def _json_str(value) -> str:
    return json.dumps(value)


class Neo4jStore:
    def __init__(self, uri: str, user: str, password: str) -> None:
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        try:
            self.driver.verify_connectivity()
            logger.info("Neo4j connection established.")
        except ServiceUnavailable as e:
            logger.error("Neo4j not reachable: %s", e)
            raise

    def save_intent(self, irm: IRM) -> None:
        with self.driver.session() as session:
            session.execute_write(self._tx_save_intent_tree, irm)

    @staticmethod
    def _tx_clear_intent_subgraph(tx, intent_id: str) -> None:
        tx.run(
            """
            MATCH (i:Intent {intent_id: $intent_id})
            OPTIONAL MATCH (i)-[:HAS_SCOPE]->(s:Scope)
            DETACH DELETE s
            """,
            intent_id=intent_id,
        )
        tx.run(
            """
            MATCH (i:Intent {intent_id: $intent_id})
            OPTIONAL MATCH (i)-[:HAS_CONDITION_ROOT]->(root:ConditionGroup)
            OPTIONAL MATCH (root)-[:HAS_RULE*0..]->(cn)
            WHERE cn:ConditionGroup OR cn:ConditionRule
            DETACH DELETE cn
            """,
            intent_id=intent_id,
        )
        tx.run(
            """
            MATCH (i:Intent {intent_id: $intent_id})-[r:DEPENDS_ON]->()
            DELETE r
            """,
            intent_id=intent_id,
        )

    @staticmethod
    def _tx_save_scope_nodes(tx, intent_id: str, irm: IRM) -> None:
        for scope in irm.scope:
            scope_id = str(uuid4())
            tx.run(
                """
                MATCH (i:Intent {intent_id: $intent_id})
                CREATE (s:Scope {scope_id: $scope_id, type: $type, value: $value})
                MERGE (i)-[:HAS_SCOPE]->(s)
                """,
                intent_id=intent_id,
                scope_id=scope_id,
                type=scope.type,
                value=scope.value,
            )

    @staticmethod
    def _tx_save_condition_group(
        tx,
        parent_group_id: str | None,
        intent_id: str | None,
        node: ConditionNode,
        order: int | None = None,
    ) -> str:
        group_id = str(uuid4())
        tx.run(
            """
            CREATE (g:ConditionGroup {group_id: $group_id, combiner: $combiner})
            """,
            group_id=group_id,
            combiner=node.combiner,
        )
        if parent_group_id is None and intent_id is not None:
            tx.run(
                """
                MATCH (i:Intent {intent_id: $intent_id}), (g:ConditionGroup {group_id: $group_id})
                MERGE (i)-[:HAS_CONDITION_ROOT]->(g)
                """,
                intent_id=intent_id,
                group_id=group_id,
            )
        elif parent_group_id is not None and order is not None:
            tx.run(
                """
                MATCH (parent:ConditionGroup {group_id: $parent_group_id}),
                      (g:ConditionGroup {group_id: $group_id})
                MERGE (parent)-[:HAS_RULE {order: $order}]->(g)
                """,
                parent_group_id=parent_group_id,
                group_id=group_id,
                order=order,
            )

        for idx, rule in enumerate(node.rules):
            if isinstance(rule, ConditionNode):
                Neo4jStore._tx_save_condition_group(
                    tx, group_id, None, rule, order=idx
                )
            elif isinstance(rule, ConditionRule):
                rule_id = str(uuid4())
                tx.run(
                    """
                    CREATE (r:ConditionRule {
                        rule_id: $rule_id,
                        field: $field,
                        operator: $operator,
                        value: $value
                    })
                    WITH r
                    MATCH (g:ConditionGroup {group_id: $group_id})
                    MERGE (g)-[:HAS_RULE {order: $order}]->(r)
                    """,
                    rule_id=rule_id,
                    field=str(rule.field),
                    operator=rule.operator,
                    value=str(rule.value),
                    group_id=group_id,
                    order=idx,
                )
        return group_id

    @staticmethod
    def _tx_save_condition_tree(tx, intent_id: str, irm: IRM) -> None:
        if not irm.conditions.rules:
            return
        Neo4jStore._tx_save_condition_group(
            tx, None, intent_id, irm.conditions
        )

    @staticmethod
    def _tx_save_intent_depends_on(tx, intent_id: str, irm: IRM) -> None:
        for dep_id in irm.depends_on:
            tx.run(
                """
                MATCH (i:Intent {intent_id: $intent_id}), (dep:Intent {intent_id: $dep_id})
                MERGE (i)-[:DEPENDS_ON]->(dep)
                """,
                intent_id=intent_id,
                dep_id=dep_id,
            )

    @staticmethod
    def _tx_save_task(tx, intent_id: str, task, now_iso: str) -> None:
        arguments_json = _json_str(task.arguments)
        rollback_tasks_json = _json_str(task.rollback_tasks)
        tx.run(
            """
            MERGE (t:Task {task_id: $task_id})
            SET t.tool = $tool,
                t.arguments_json = $arguments_json,
                t.rollback_tasks_json = $rollback_tasks_json,
                t.task_status = $task_status,
                t.task_type = $task_type,
                t.reasoning_id = $reasoning_id,
                t.snapshot_json = null,
                t.created_at = coalesce(t.created_at, $created_at),
                t.updated_at = $updated_at
            """,
            task_id=task.task_id,
            tool=task.tool,
            arguments_json=arguments_json,
            rollback_tasks_json=rollback_tasks_json,
            task_status=task.task_status.value,
            task_type=task.task_type.value,
            reasoning_id=task.reasoning_id,
            created_at=now_iso,
            updated_at=now_iso,
        )
        tx.run(
            """
            MATCH (i:Intent {intent_id: $intent_id}), (t:Task {task_id: $task_id})
            MERGE (i)-[:HAS_TASK]->(t)
            """,
            intent_id=intent_id,
            task_id=task.task_id,
        )
        tx.run(
            """
            MERGE (tool:Tool {tool_id: $tool_id})
            WITH tool
            MATCH (t:Task {task_id: $task_id})
            MERGE (t)-[:USES_TOOL]->(tool)
            """,
            tool_id=task.tool,
            task_id=task.task_id,
        )
        for dep_id in task.depends_on:
            tx.run(
                """
                MATCH (t1:Task {task_id: $task_id}), (t2:Task {task_id: $dep_id})
                MERGE (t1)-[:DEPENDS_ON]->(t2)
                """,
                task_id=task.task_id,
                dep_id=dep_id,
            )
        for rollback_id in task.rollback_tasks:
            tx.run(
                """
                MATCH (rb:Task {task_id: $rollback_id}), (t:Task {task_id: $task_id})
                MERGE (rb)-[:ROLLBACK_FOR]->(t)
                """,
                rollback_id=rollback_id,
                task_id=task.task_id,
            )

    @staticmethod
    def _tx_save_intent_tree(tx, irm: IRM) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        d = irm.to_neo4j_dict()
        tx.run(
            """
            MERGE (i:Intent {intent_id: $intent_id})
            SET i.intent_status = $intent_status,
                i.action = $action,
                i.owner = $owner,
                i.parent_id = $parent_id,
                i.raw_intent = $raw_intent,
                i.version = $version,
                i.timestamp = $timestamp,
                i.reasoning_id = $reasoning_id,
                i.created_at = coalesce(i.created_at, $created_at),
                i.updated_at = $updated_at
            """,
            intent_id=d["intent_id"],
            intent_status=d["intent_status"],
            action=d["action"],
            owner=d["owner"],
            parent_id=d["parent_id"],
            raw_intent=d["raw_intent"],
            version=d["version"],
            timestamp=d["timestamp"],
            reasoning_id=d["reasoning_id"],
            created_at=now_iso,
            updated_at=now_iso,
        )

        Neo4jStore._tx_clear_intent_subgraph(tx, irm.intent_id)
        Neo4jStore._tx_save_scope_nodes(tx, irm.intent_id, irm)
        Neo4jStore._tx_save_condition_tree(tx, irm.intent_id, irm)
        Neo4jStore._tx_save_intent_depends_on(tx, irm.intent_id, irm)

        for task in irm.associated_tasks:
            Neo4jStore._tx_save_task(tx, irm.intent_id, task, now_iso)

        for child in irm.sub_intents:
            Neo4jStore._tx_save_intent_tree(tx, child)
            tx.run(
                """
                MATCH (parent:Intent {intent_id: $parent_id}),
                      (child:Intent {intent_id: $child_id})
                MERGE (parent)-[:HAS_SUBINTENT]->(child)
                """,
                parent_id=irm.intent_id,
                child_id=child.intent_id,
            )

    @staticmethod
    def _fetch_condition_tree(tx, intent_id: str) -> dict | None:
        root_rec = tx.run(
            """
            MATCH (i:Intent {intent_id: $intent_id})-[:HAS_CONDITION_ROOT]->(root:ConditionGroup)
            RETURN root
            """,
            intent_id=intent_id,
        ).single()
        if root_rec is None:
            return None

        def build_group(group_node) -> dict:
            group_id = group_node["group_id"]
            rules_recs = tx.run(
                """
                MATCH (g:ConditionGroup {group_id: $group_id})-[hr:HAS_RULE]->(child)
                RETURN hr.order AS order, child, labels(child) AS labels
                ORDER BY hr.order
                """,
                group_id=group_id,
            )
            rules: list[dict] = []
            for r in rules_recs:
                labels = r["labels"]
                if "ConditionGroup" in labels:
                    rules.append(
                        {
                            "order": r["order"],
                            "node_type": "group",
                            "props": _node_props(r["child"]),
                            "children": build_group(r["child"])["rules"],
                        }
                    )
                else:
                    rules.append(
                        {
                            "order": r["order"],
                            "node_type": "rule",
                            "props": _node_props(r["child"]),
                        }
                    )
            return {
                "props": _node_props(group_node),
                "rules": rules,
            }

        return build_group(root_rec["root"])

    @staticmethod
    def _fetch_intent_graph_record(tx, intent_id: str) -> dict | None:
        intent_rec = tx.run(
            "MATCH (i:Intent {intent_id: $intent_id}) RETURN i",
            intent_id=intent_id,
        ).single()
        if intent_rec is None:
            return None

        scope_rows = tx.run(
            """
            MATCH (i:Intent {intent_id: $intent_id})-[:HAS_SCOPE]->(s:Scope)
            RETURN s.type AS type, s.value AS value
            ORDER BY s.scope_id
            """,
            intent_id=intent_id,
        )
        scope = [{"type": r["type"], "value": r["value"]} for r in scope_rows]

        depends_rows = tx.run(
            """
            MATCH (i:Intent {intent_id: $intent_id})-[:DEPENDS_ON]->(dep:Intent)
            RETURN dep.intent_id AS dep_id
            """,
            intent_id=intent_id,
        )
        depends_on = [r["dep_id"] for r in depends_rows]

        task_rows = tx.run(
            """
            MATCH (i:Intent {intent_id: $intent_id})-[:HAS_TASK]->(t:Task)
            RETURN t
            ORDER BY t.created_at ASC
            """,
            intent_id=intent_id,
        )
        associated_tasks: list[dict] = []
        for tr in task_rows:
            tprops = _node_props(tr["t"])
            task_id = tprops["task_id"]
            dep_edges = tx.run(
                """
                MATCH (t:Task {task_id: $task_id})-[:DEPENDS_ON]->(dep:Task)
                RETURN dep.task_id AS dep_id
                """,
                task_id=task_id,
            )
            tprops["depends_on"] = [r["dep_id"] for r in dep_edges]
            rb_edges = tx.run(
                """
                MATCH (rb:Task)-[:ROLLBACK_FOR]->(t:Task {task_id: $task_id})
                RETURN rb.task_id AS rb_id
                """,
                task_id=task_id,
            )
            tprops["rollback_tasks"] = [r["rb_id"] for r in rb_edges]
            associated_tasks.append(tprops)

        child_rows = tx.run(
            """
            MATCH (i:Intent {intent_id: $intent_id})-[:HAS_SUBINTENT]->(child:Intent)
            RETURN child.intent_id AS child_id
            ORDER BY child.created_at ASC
            """,
            intent_id=intent_id,
        )
        sub_intents = []
        for cr in child_rows:
            child_record = Neo4jStore._fetch_intent_graph_record(tx, cr["child_id"])
            if child_record:
                sub_intents.append(child_record)

        return {
            "intent": _node_props(intent_rec["i"]),
            "scope": scope,
            "conditions": Neo4jStore._fetch_condition_tree(tx, intent_id),
            "depends_on": depends_on,
            "associated_tasks": associated_tasks,
            "sub_intents": sub_intents,
        }

    def load_intent_tree(self, intent_id: str) -> IRM | None:
        with self.driver.session() as session:
            record = session.execute_read(
                self._fetch_intent_graph_record, intent_id
            )
        if record is None:
            return None
        return build_irm_from_graph_record(record)

    def get_intent(self, intent_id: str) -> dict | None:
        with self.driver.session() as session:
            rec = session.run(
                "MATCH (i:Intent {intent_id: $intent_id}) RETURN i",
                intent_id=intent_id,
            ).single()
            if rec is None:
                return None
            return _node_props(rec["i"])

    def update_intent_status(self, intent_id: str, status: str) -> None:
        updated_at = datetime.now(timezone.utc).isoformat()
        with self.driver.session() as session:
            session.run(
                """
                MATCH (i:Intent {intent_id: $intent_id})
                SET i.intent_status = $status, i.updated_at = $updated_at
                """,
                intent_id=intent_id,
                status=status,
                updated_at=updated_at,
            )

    def update_task_status(
        self, task_id: str, status: str, snapshot_json: str | None = None
    ) -> None:
        updated_at = datetime.now(timezone.utc).isoformat()
        with self.driver.session() as session:
            if snapshot_json is not None:
                session.run(
                    """
                    MATCH (t:Task {task_id: $task_id})
                    SET t.task_status = $status, t.updated_at = $updated_at,
                        t.snapshot_json = $snapshot_json
                    """,
                    task_id=task_id,
                    status=status,
                    updated_at=updated_at,
                    snapshot_json=snapshot_json,
                )
            else:
                session.run(
                    """
                    MATCH (t:Task {task_id: $task_id})
                    SET t.task_status = $status, t.updated_at = $updated_at
                    """,
                    task_id=task_id,
                    status=status,
                    updated_at=updated_at,
                )

    def get_all_tasks_for_intent(self, intent_id: str) -> list[dict]:
        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (root:Intent {intent_id: $intent_id})
                OPTIONAL MATCH (root)-[:HAS_SUBINTENT*0..]->(i:Intent)-[:HAS_TASK]->(t:Task)
                RETURN DISTINCT t
                ORDER BY t.created_at ASC
                """,
                intent_id=intent_id,
            )
            return [_node_props(r["t"]) for r in result if r["t"] is not None]

    def get_active_intents(self) -> list[dict]:
        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (i:Intent {intent_status: "active"})
                RETURN i
                ORDER BY i.created_at DESC
                """
            )
            return [_node_props(r["i"]) for r in result]

    def topological_sort_tasks(self, intent_id: str) -> list[str]:
        with self.driver.session() as session:
            task_rows = session.run(
                """
                MATCH (root:Intent {intent_id: $intent_id})
                OPTIONAL MATCH (root)-[:HAS_SUBINTENT*0..]->(i:Intent)-[:HAS_TASK]->(t:Task)
                WHERE t.task_type = "primary"
                RETURN DISTINCT t.task_id AS task_id
                """,
                intent_id=intent_id,
            )
            task_ids = [r["task_id"] for r in task_rows if r["task_id"]]

            edge_rows = session.run(
                """
                MATCH (root:Intent {intent_id: $intent_id})
                OPTIONAL MATCH (root)-[:HAS_SUBINTENT*0..]->(i:Intent)-[:HAS_TASK]->(t1:Task)-[:DEPENDS_ON]->(t2:Task)
                RETURN DISTINCT t1.task_id AS from_task, t2.task_id AS to_task
                """,
                intent_id=intent_id,
            )
            edges = [
                {"from_task": r["from_task"], "to_task": r["to_task"]}
                for r in edge_rows
                if r["from_task"] and r["to_task"]
            ]

        G = nx.DiGraph()
        G.add_nodes_from(task_ids)
        for edge in edges:
            # t1 DEPENDS_ON t2 => t2 must complete before t1 => edge prerequisite -> dependent
            G.add_edge(edge["to_task"], edge["from_task"])

        if not nx.is_directed_acyclic_graph(G):
            raise CyclicDependencyError(intent_id)

        return list(nx.topological_sort(G))

    def get_rollback_tasks_for_intent(self, intent_id: str) -> list[dict]:
        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (root:Intent {intent_id: $intent_id})
                OPTIONAL MATCH (root)-[:HAS_SUBINTENT*0..]->(i:Intent)-[:HAS_TASK]->(t:Task)
                WHERE t.task_type = "rollback"
                RETURN DISTINCT t
                """,
                intent_id=intent_id,
            )
            return [_node_props(r["t"]) for r in result if r["t"]]

    def close(self) -> None:
        self.driver.close()


_store: Neo4jStore | None = None


def get_neo4j_store() -> Neo4jStore:
    global _store
    if _store is None:
        _store = Neo4jStore(
            uri=settings.NEO4J_URI,
            user=settings.NEO4J_USER,
            password=settings.NEO4J_PASSWORD,
        )
    return _store
