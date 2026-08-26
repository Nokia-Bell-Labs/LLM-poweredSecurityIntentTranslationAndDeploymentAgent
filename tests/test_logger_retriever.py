from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from datastores.neo4j_store import CyclicDependencyError
from models.irm import IRM, IRMMetadata, IntentAction
from modules.logger_retriever import LoggerRetrieverModule, RoutingError


@pytest.fixture
def mock_neo4j():
    m = MagicMock()
    m.get_intent.return_value = {"intent_id": "i1", "intent_status": "provisioning"}
    m.get_active_intents.return_value = []
    m.topological_sort_tasks.return_value = ["t_1", "t_2"]
    m.update_intent_status.return_value = None
    m.update_task_status.return_value = None
    m.save_intent.return_value = None
    m.get_rollback_tasks_for_intent.return_value = []
    m.load_intent_tree.return_value = None
    return m


@pytest.fixture
def logger_retriever(mock_neo4j):
    return LoggerRetrieverModule(neo4j_store=mock_neo4j)


def _sample_irm() -> IRM:
    return IRM(
        action=IntentAction.allow,
        owner="alice",
        metadata=IRMMetadata(raw_intent_in_NL="allow read on /srv/data"),
    )


def test_save_intent_delegates_to_neo4j(logger_retriever, mock_neo4j):
    irm = _sample_irm()
    logger_retriever.save_intent(irm)
    mock_neo4j.save_intent.assert_called_once_with(irm)


def test_update_intent_status_delegates(logger_retriever, mock_neo4j):
    logger_retriever.update_intent_status("intent-1", "active")
    mock_neo4j.update_intent_status.assert_called_once_with("intent-1", "active")


def test_update_task_status_with_snapshot(logger_retriever, mock_neo4j):
    logger_retriever.update_task_status(
        "task-1", "success", '{"original_mode": "755"}'
    )
    mock_neo4j.update_task_status.assert_called_once_with(
        "task-1", "success", '{"original_mode": "755"}'
    )


def test_topological_sort_returns_ordered_list(logger_retriever, mock_neo4j):
    mock_neo4j.topological_sort_tasks.return_value = ["t_1", "t_2"]
    out = logger_retriever.topological_sort_tasks("intent-1")
    assert out == ["t_1", "t_2"]


def test_cyclic_dependency_propagates(logger_retriever, mock_neo4j):
    mock_neo4j.topological_sort_tasks.side_effect = CyclicDependencyError("intent-1")
    with pytest.raises(CyclicDependencyError):
        logger_retriever.topological_sort_tasks("intent-1")


@patch("modules.logger_retriever.save_reasoning")
def test_save_reasoning_delegates_to_mongo(mock_save, logger_retriever):
    mock_save.return_value = "reasoning-id-123"
    rid = logger_retriever.save_reasoning(
        "IntentProcessingModule",
        "decompose_intent",
        "intent-1",
        "summary text",
    )
    mock_save.assert_called_once_with(
        "IntentProcessingModule",
        "decompose_intent",
        "intent-1",
        "summary text",
    )
    assert rid == "reasoning-id-123"


@patch("modules.logger_retriever.save_interaction")
def test_save_interaction_delegates_to_mongo(mock_save, logger_retriever):
    mock_save.return_value = "interaction-id-456"
    iid = logger_retriever.save_interaction(
        "intent-1", "clarification_request", "Which path?"
    )
    mock_save.assert_called_once_with(
        "intent-1", "clarification_request", "Which path?"
    )
    assert iid == "interaction-id-456"


@patch("modules.logger_retriever.update_interaction_response")
def test_update_interaction_response(mock_upd, logger_retriever):
    logger_retriever.update_interaction_response("interaction-id-456", "/srv/data")
    mock_upd.assert_called_once_with("interaction-id-456", "/srv/data")


@patch("modules.logger_retriever.save_execution_log")
def test_save_execution_log_delegates(mock_save, logger_retriever):
    mock_save.return_value = "log-id-789"
    lid = logger_retriever.save_execution_log(
        "intent-1",
        "task-1",
        "chmod",
        {"path": "/srv/data", "mode": "750"},
        True,
        "output",
        "",
        None,
        {"original_mode": "755"},
    )
    mock_save.assert_called_once_with(
        "intent-1",
        "task-1",
        "chmod",
        {"path": "/srv/data", "mode": "750"},
        True,
        "output",
        "",
        None,
        {"original_mode": "755"},
    )
    assert lid == "log-id-789"


@patch("modules.logger_retriever.get_tools_for_query")
def test_get_tool_context_delegates_to_chroma(mock_q, logger_retriever):
    mock_list = [{"tool_id": "chmod", "content": "doc", "metadata": {}}]
    mock_q.return_value = mock_list
    out = logger_retriever.get_tool_context("change file permissions", 5)
    mock_q.assert_called_once_with("change file permissions", 5)
    assert out == mock_list


@patch("modules.logger_retriever.get_similar_few_shots")
def test_get_similar_few_shots_delegates(mock_sim, logger_retriever):
    mock_sim.return_value = []
    out = logger_retriever.get_similar_few_shots("deny bob access to /srv", 3)
    mock_sim.assert_called_once_with("deny bob access to /srv", 3)
    assert out == []


class TestProcessRequestRouting:
    def test_irm_store_routes_to_neo4j(self, logger_retriever, mock_neo4j):
        irm = _sample_irm()
        logger_retriever.process_request(
            "task_deployment", "irm", "store", {"irm": irm}
        )
        mock_neo4j.save_intent.assert_called_once_with(irm)

    def test_irm_load_tree_routes_to_neo4j(self, logger_retriever, mock_neo4j):
        mock_neo4j.load_intent_tree.return_value = _sample_irm()
        out = logger_retriever.process_request(
            "task_deployment", "irm", "load_tree", {"intent_id": "intent-1"}
        )
        mock_neo4j.load_intent_tree.assert_called_once_with("intent-1")
        assert out is not None

    def test_irm_update_status_routes_to_neo4j(self, logger_retriever, mock_neo4j):
        logger_retriever.process_request(
            "task_deployment",
            "irm",
            "update_status",
            {"intent_id": "intent-1", "status": "active"},
        )
        mock_neo4j.update_intent_status.assert_called_once_with("intent-1", "active")

    @patch("modules.logger_retriever.save_reasoning")
    def test_reasoning_store_routes_to_mongo(self, mock_save, logger_retriever):
        mock_save.return_value = "rid-1"
        rid = logger_retriever.process_request(
            "intent_processing",
            "reasoning",
            "store",
            {
                "operation": "decompose_intent",
                "intent_id": "intent-1",
                "summary": "summary text",
            },
        )
        mock_save.assert_called_once_with(
            "IntentProcessingModule",
            "decompose_intent",
            "intent-1",
            "summary text",
        )
        assert rid == "rid-1"

    @patch("modules.logger_retriever.save_reasoning")
    def test_reasoning_store_accepts_ipm_alias(self, mock_save, logger_retriever):
        mock_save.return_value = "rid-2"
        logger_retriever.process_request(
            "IPM",
            "reasoning",
            "store",
            {
                "operation": "map_tools",
                "intent_id": "intent-2",
                "summary": "mapped",
            },
        )
        mock_save.assert_called_once_with(
            "IntentProcessingModule",
            "map_tools",
            "intent-2",
            "mapped",
        )

    @patch("modules.logger_retriever.save_interaction")
    def test_interaction_store_routes_to_mongo(self, mock_save, logger_retriever):
        mock_save.return_value = "iid-1"
        iid = logger_retriever.process_request(
            "user_interaction",
            "interaction",
            "store",
            {
                "intent_id": "intent-1",
                "interaction_type": "clarification_request",
                "message": "Which path?",
            },
        )
        mock_save.assert_called_once_with(
            "intent-1", "clarification_request", "Which path?"
        )
        assert iid == "iid-1"

    @patch("modules.logger_retriever.get_tools_for_query")
    def test_context_enrichment_query_tools_routes_to_vector(
        self, mock_q, logger_retriever
    ):
        mock_q.return_value = [{"tool_id": "chmod"}]
        out = logger_retriever.process_request(
            "intent_processing",
            "context_enrichment",
            "query_tools",
            {"query": "chmod file", "n": 5},
        )
        mock_q.assert_called_once_with("chmod file", 5)
        assert out == [{"tool_id": "chmod"}]

    def test_unknown_route_raises_routing_error(self, logger_retriever):
        with pytest.raises(RoutingError, match="No routing rule"):
            logger_retriever.process_request(
                "intent_processing", "unknown", "store", {}
            )

    def test_missing_payload_key_raises(self, logger_retriever):
        with pytest.raises(KeyError, match="intent_id"):
            logger_retriever.process_request("task_deployment", "irm", "get", {})

    def test_reasoning_store_rejects_non_ipm_source(self, logger_retriever):
        with pytest.raises(RoutingError, match="No routing rule"):
            logger_retriever.process_request(
                "task_deployment",
                "reasoning",
                "store",
                {
                    "operation": "execute",
                    "intent_id": "intent-1",
                    "summary": "x",
                },
            )

    def test_topological_sort_propagates_cyclic_dependency(
        self, logger_retriever, mock_neo4j
    ):
        mock_neo4j.topological_sort_tasks.side_effect = CyclicDependencyError(
            "intent-1"
        )
        with pytest.raises(CyclicDependencyError):
            logger_retriever.process_request(
                "task_deployment",
                "task",
                "topological_sort",
                {"intent_id": "intent-1"},
            )
