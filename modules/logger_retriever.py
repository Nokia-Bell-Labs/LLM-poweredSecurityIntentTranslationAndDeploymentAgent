"""
Single routing layer between feature modules and datastores.

Feature modules should call ``process_request`` — a rule-based entry point that
evaluates ``source_module``, ``data_type``, and ``operation`` to select the
correct backend. Typed methods (``save_intent``, ``get_tool_context``, etc.)
remain available as the delegation layer used internally by the router.

Only this module imports from ``datastores/`` (except ``apps.intents`` startup,
which connects backends per project convention).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from datastores.mongo_store import (
    get_execution_logs_for_intent,
    get_interactions_for_intent,
    get_reasoning_for_intent,
    save_execution_log,
    save_interaction,
    save_reasoning,
    update_interaction_response,
)
from datastores.neo4j_store import CyclicDependencyError, Neo4jStore
from datastores.vector_store import (
    get_relevant_policies,
    get_similar_few_shots,
    get_tools_for_query,
)

if TYPE_CHECKING:
    from models.irm import IRM

logger = logging.getLogger(__name__)

# Re-export for callers that catch graph errors via the façade.
__all__ = [
    "CyclicDependencyError",
    "LoggerRetrieverModule",
    "RoutingError",
    "get_logger_retriever",
]


class RoutingError(ValueError):
    """No matching rule for (source_module, data_type, operation)."""


@dataclass(frozen=True)
class RoutingRule:
    data_type: str
    operation: str
    backend: Literal["neo4j", "mongo", "vector"]
    handler_name: str
    source_modules: frozenset[str] | None = None


_SOURCE_ALIASES: dict[str, str] = {
    "IPM": "intent_processing",
    "IntentProcessingModule": "intent_processing",
    "TDM": "task_deployment",
    "TaskDeploymentModule": "task_deployment",
    "UIM": "user_interaction",
    "UserInteractionModule": "user_interaction",
    "session_views": "session_views",
}

_REASONING_MODULE_NAMES: dict[str, str] = {
    "intent_processing": "IntentProcessingModule",
    "task_deployment": "TaskDeploymentModule",
    "user_interaction": "UserInteractionModule",
}


def _require_payload(payload: dict, *keys: str) -> None:
    missing = [key for key in keys if key not in payload]
    if missing:
        raise KeyError(
            f"Missing required payload key(s): {', '.join(missing)}"
        )


def _map_reasoning_module(normalized_source: str) -> str:
    return _REASONING_MODULE_NAMES.get(normalized_source, normalized_source)


PayloadMapper = Callable[[str, dict], dict[str, Any]]

_PAYLOAD_MAPPERS: dict[tuple[str, str], PayloadMapper] = {
    ("irm", "store"): lambda _src, p: (
        _require_payload(p, "irm"),
        {"irm": p["irm"]},
    )[1],
    ("irm", "get"): lambda _src, p: (
        _require_payload(p, "intent_id"),
        {"intent_id": p["intent_id"]},
    )[1],
    ("irm", "update_status"): lambda _src, p: (
        _require_payload(p, "intent_id", "status"),
        {"intent_id": p["intent_id"], "status": p["status"]},
    )[1],
    ("irm", "list_active"): lambda _src, _p: {},
    ("irm", "load_tree"): lambda _src, p: (
        _require_payload(p, "intent_id"),
        {"intent_id": p["intent_id"]},
    )[1],
    ("task", "update_status"): lambda _src, p: (
        _require_payload(p, "task_id", "status"),
        {
            "task_id": p["task_id"],
            "status": p["status"],
            "snapshot_json": p.get("snapshot_json"),
        },
    )[1],
    ("task", "list_all_for_intent"): lambda _src, p: (
        _require_payload(p, "intent_id"),
        {"intent_id": p["intent_id"]},
    )[1],
    ("task", "list_rollback_for_intent"): lambda _src, p: (
        _require_payload(p, "intent_id"),
        {"intent_id": p["intent_id"]},
    )[1],
    ("task", "topological_sort"): lambda _src, p: (
        _require_payload(p, "intent_id"),
        {"intent_id": p["intent_id"]},
    )[1],
    ("reasoning", "store"): lambda src, p: (
        _require_payload(p, "operation", "intent_id", "summary"),
        {
            "module": _map_reasoning_module(src),
            "operation": p["operation"],
            "intent_id": p["intent_id"],
            "summary": p["summary"],
        },
    )[1],
    ("reasoning", "list_for_intent"): lambda _src, p: (
        _require_payload(p, "intent_id"),
        {"intent_id": p["intent_id"]},
    )[1],
    ("interaction", "store"): lambda _src, p: (
        _require_payload(p, "intent_id", "interaction_type", "message"),
        {
            "intent_id": p["intent_id"],
            "interaction_type": p["interaction_type"],
            "message": p["message"],
        },
    )[1],
    ("interaction", "update_response"): lambda _src, p: (
        _require_payload(p, "interaction_id", "user_response"),
        {
            "interaction_id": p["interaction_id"],
            "user_response": p["user_response"],
        },
    )[1],
    ("interaction", "list_for_intent"): lambda _src, p: (
        _require_payload(p, "intent_id"),
        {"intent_id": p["intent_id"]},
    )[1],
    ("execution_log", "store"): lambda _src, p: (
        _require_payload(
            p,
            "intent_id",
            "task_id",
            "tool_id",
            "arguments",
            "success",
            "stdout",
            "stderr",
            "error",
            "snapshot",
        ),
        {
            "intent_id": p["intent_id"],
            "task_id": p["task_id"],
            "tool_id": p["tool_id"],
            "arguments": p["arguments"],
            "success": p["success"],
            "stdout": p["stdout"],
            "stderr": p["stderr"],
            "error": p["error"],
            "snapshot": p["snapshot"],
        },
    )[1],
    ("execution_log", "list_for_intent"): lambda _src, p: (
        _require_payload(p, "intent_id"),
        {"intent_id": p["intent_id"]},
    )[1],
    ("context_enrichment", "query_tools"): lambda _src, p: (
        _require_payload(p, "query"),
        {"query": p["query"], "n": p.get("n", 5)},
    )[1],
    ("context_enrichment", "query_few_shots"): lambda _src, p: (
        _require_payload(p, "query"),
        {"query": p["query"], "n": p.get("n", 3)},
    )[1],
    ("context_enrichment", "query_policies"): lambda _src, p: (
        _require_payload(p, "query"),
        {"query": p["query"], "n": p.get("n", 3)},
    )[1],
}


ROUTING_RULES: tuple[RoutingRule, ...] = (
    RoutingRule("irm", "store", "neo4j", "save_intent"),
    RoutingRule("irm", "get", "neo4j", "get_intent"),
    RoutingRule("irm", "update_status", "neo4j", "update_intent_status"),
    RoutingRule("irm", "list_active", "neo4j", "get_active_intents"),
    RoutingRule("irm", "load_tree", "neo4j", "load_intent_tree"),
    RoutingRule("task", "update_status", "neo4j", "update_task_status"),
    RoutingRule("task", "list_all_for_intent", "neo4j", "get_all_tasks_for_intent"),
    RoutingRule(
        "task", "list_rollback_for_intent", "neo4j", "get_rollback_tasks_for_intent"
    ),
    RoutingRule("task", "topological_sort", "neo4j", "topological_sort_tasks"),
    RoutingRule(
        "reasoning",
        "store",
        "mongo",
        "save_reasoning",
        source_modules=frozenset({"intent_processing"}),
    ),
    RoutingRule("reasoning", "list_for_intent", "mongo", "get_reasoning_for_intent"),
    RoutingRule("interaction", "store", "mongo", "save_interaction"),
    RoutingRule("interaction", "update_response", "mongo", "update_interaction_response"),
    RoutingRule("interaction", "list_for_intent", "mongo", "get_interactions_for_intent"),
    RoutingRule("execution_log", "store", "mongo", "save_execution_log"),
    RoutingRule(
        "execution_log", "list_for_intent", "mongo", "get_execution_logs_for_intent"
    ),
    RoutingRule("context_enrichment", "query_tools", "vector", "get_tool_context"),
    RoutingRule("context_enrichment", "query_few_shots", "vector", "get_similar_few_shots"),
    RoutingRule("context_enrichment", "query_policies", "vector", "get_relevant_policies"),
)


class LoggerRetrieverModule:
    def __init__(self, neo4j_store: Neo4jStore) -> None:
        self.neo4j = neo4j_store

    def process_request(
        self,
        source_module: str,
        data_type: str,
        operation: str,
        payload: dict,
    ) -> Any:
        normalized_source = _SOURCE_ALIASES.get(source_module, source_module)
        rule = self._resolve_rule(normalized_source, data_type, operation)
        handler = getattr(self, rule.handler_name)
        args = self._build_args(data_type, operation, normalized_source, payload)
        logger.debug(
            "LRM route: source=%s data_type=%s operation=%s -> %s.%s",
            normalized_source,
            data_type,
            operation,
            rule.backend,
            rule.handler_name,
        )
        return handler(**args)

    def _resolve_rule(
        self, normalized_source: str, data_type: str, operation: str
    ) -> RoutingRule:
        for rule in ROUTING_RULES:
            if rule.data_type != data_type or rule.operation != operation:
                continue
            if rule.source_modules is not None:
                if normalized_source not in rule.source_modules:
                    continue
            return rule
        raise RoutingError(
            f"No routing rule for source={normalized_source!r}, "
            f"data_type={data_type!r}, operation={operation!r}"
        )

    def _build_args(
        self,
        data_type: str,
        operation: str,
        normalized_source: str,
        payload: dict,
    ) -> dict[str, Any]:
        mapper = _PAYLOAD_MAPPERS.get((data_type, operation))
        if mapper is None:
            raise RoutingError(
                f"No payload mapper for data_type={data_type!r}, operation={operation!r}"
            )
        return mapper(normalized_source, payload)

    def save_intent(self, irm: "IRM") -> None:
        logger.debug("Saving intent %s to Neo4j", irm.intent_id)
        self.neo4j.save_intent(irm)

    def get_intent(self, intent_id: str) -> dict | None:
        logger.debug("Fetching intent %s from Neo4j", intent_id)
        return self.neo4j.get_intent(intent_id)

    def load_intent_tree(self, intent_id: str) -> "IRM | None":
        logger.debug("Loading full IRM tree for intent %s from Neo4j", intent_id)
        return self.neo4j.load_intent_tree(intent_id)

    def update_intent_status(self, intent_id: str, status: str) -> None:
        logger.debug("Updating intent %s status to %s", intent_id, status)
        self.neo4j.update_intent_status(intent_id, status)

    def update_task_status(
        self, task_id: str, status: str, snapshot_json: str | None = None
    ) -> None:
        self.neo4j.update_task_status(task_id, status, snapshot_json)

    def get_all_tasks_for_intent(self, intent_id: str) -> list[dict]:
        return self.neo4j.get_all_tasks_for_intent(intent_id)

    def get_active_intents(self) -> list[dict]:
        return self.neo4j.get_active_intents()

    def topological_sort_tasks(self, intent_id: str) -> list[str]:
        return self.neo4j.topological_sort_tasks(intent_id)

    def get_rollback_tasks_for_intent(self, intent_id: str) -> list[dict]:
        return self.neo4j.get_rollback_tasks_for_intent(intent_id)

    def save_reasoning(
        self, module: str, operation: str, intent_id: str, summary: str
    ) -> str:
        return save_reasoning(module, operation, intent_id, summary)

    def get_reasoning_for_intent(self, intent_id: str) -> list[dict]:
        return get_reasoning_for_intent(intent_id)

    def save_interaction(
        self, intent_id: str, interaction_type: str, message: str
    ) -> str:
        return save_interaction(intent_id, interaction_type, message)

    def update_interaction_response(
        self, interaction_id: str, user_response: str
    ) -> None:
        update_interaction_response(interaction_id, user_response)

    def get_interactions_for_intent(self, intent_id: str) -> list[dict]:
        return get_interactions_for_intent(intent_id)

    def save_execution_log(
        self,
        intent_id: str,
        task_id: str,
        tool_id: str,
        arguments: dict,
        success: bool,
        stdout: str,
        stderr: str,
        error: str | None,
        snapshot: dict,
    ) -> str:
        return save_execution_log(
            intent_id,
            task_id,
            tool_id,
            arguments,
            success,
            stdout,
            stderr,
            error,
            snapshot,
        )

    def get_execution_logs_for_intent(self, intent_id: str) -> list[dict]:
        return get_execution_logs_for_intent(intent_id)

    def get_tool_context(self, query: str, n: int = 5) -> list[dict]:
        return get_tools_for_query(query, n)

    def get_similar_few_shots(self, query: str, n: int = 3) -> list[dict]:
        return get_similar_few_shots(query, n)

    def get_relevant_policies(self, query: str, n: int = 3) -> list[str]:
        return get_relevant_policies(query, n)


_module: LoggerRetrieverModule | None = None


def get_logger_retriever() -> LoggerRetrieverModule:
    global _module
    if _module is None:
        from datastores.neo4j_store import get_neo4j_store

        _module = LoggerRetrieverModule(neo4j_store=get_neo4j_store())
    return _module
