"""
Tests for IntentProcessingModule, output_parser, and related stubs.

When tests use a custom mock registry, patch llm.output_parser.get_registry so
validate_tool_mappings sees the same whitelist as the module's injected registry.
"""

from __future__ import annotations

import json
import os
from unittest.mock import MagicMock, patch

import pytest

from llm.output_parser import (
    DEFAULT_CLARIFICATION_QUESTION,
    correct_owner_setfacl_to_chmod,
    resolve_tool_arguments,
    sanitize_arguments,
    validate_clarification_response,
    validate_decomposition_response,
    validate_task_generation_response,
    validate_task_scope,
    validate_tool_mappings,
)
from helpers.intent.readiness import (
    assess_intent_readiness,
    consolidate_intent_text,
    intent_implies_filesystem_target,
)
from helpers.exceptions import (
    ClarificationLimitError,
    ClarificationNeededError,
    LLMParseError,
    RevisionLimitError,
    SecurityError,
    UnmappableTaskError,
)
from modules.intent_processing import (
    IntentProcessingModule,
    _assign_tasks_by_sub_intent,
    _extract_pipeline_tasks_from_irm,
    _extract_sub_intents_from_irm,
    _flatten_atomic_irm,
    _should_flatten_atomic,
    _sub_intent_description_from_node,
    _task_description_from_associated,
)
from models.irm import AssociatedTask, IRM, IRMMetadata, IntentAction, IntentStatus, TaskType
from models.serialization import serialize_sub_intents_for_audit
from llm import prompts as prompts_module


@pytest.fixture
def mock_llm():
    """Returns a mock LLM with a configurable ``chat`` response queue."""

    class _MockLLM:
        def __init__(self) -> None:
            self.responses: list[str] = []

        async def chat(self, messages, expect_json=False, max_retries=3):
            if not self.responses:
                raise RuntimeError("MockLLM: no queued responses")
            return self.responses.pop(0)

    return _MockLLM()


@pytest.fixture
def mock_logger():
    """Returns a mock LoggerRetrieverModule."""

    def _process_request(source_module, data_type, operation, payload):
        if data_type == "context_enrichment" and operation == "query_tools":
            return [
                {"tool_id": "chmod", "content": "[chmod]: change file mode bits"},
            ]
        if data_type == "context_enrichment" and operation == "query_policies":
            return []
        if data_type == "context_enrichment" and operation == "query_few_shots":
            return []
        if data_type == "reasoning" and operation == "store":
            return "test-reasoning-id"
        return None

    m = MagicMock()
    m.process_request.side_effect = _process_request
    return m


@pytest.fixture
def mock_registry():
    """Returns a mock WhitelistRegistry."""
    m = MagicMock()
    m.get_allowed_ids.return_value = [
        "chmod",
        "chown",
        "setfacl",
        "getfacl",
    ]
    m.get_tools_context_for_prompt.return_value = (
        "AVAILABLE TOOLS (whitelisted):\n[chmod]: ...\n"
    )
    return m


def _processor(mock_llm, mock_registry, mock_logger):
    return IntentProcessingModule(
        llm=mock_llm,
        registry=mock_registry,
        logger_retriever=mock_logger,
    )


@pytest.mark.asyncio
async def test_clarify_intent_clear(mock_llm, mock_logger, mock_registry, tmp_path):
    from django.test import override_settings

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    target = sandbox / "file.txt"
    target.write_text("x", encoding="utf-8")
    test_path = str(target)

    mock_llm.responses.append(
        json.dumps(
            {
                "is_clear": True,
                "clarification_question": None,
                "understood_intent": f"grant read to alice on {test_path}",
                "missing_dimensions": [],
                "resolved_dimensions": {
                    "who": "alice",
                    "what": "grant read",
                    "where": test_path,
                },
            }
        )
    )
    proc = _processor(mock_llm, mock_registry, mock_logger)
    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=str(sandbox)):
        result = await proc.clarify_intent("intent text", [], round_number=1)
    assert result["is_clear"] is True
    assert result["clarification_question"] is None
    assert result["understood_intent"] == f"grant read to alice on {test_path}"
    assert result["resolved_dimensions"]["where"] == test_path
    assert result["missing_dimensions"] == []
    assert result["is_fully_satisfied"] is False
    assert result["is_partially_satisfied"] is False
    conv = result["conversation"]
    assert len(conv) == 1
    assert conv[0]["role"] == "assistant"


@pytest.mark.asyncio
async def test_clarify_intent_unclear(mock_llm, mock_logger, mock_registry):
    mock_llm.responses.append(
        json.dumps(
            {
                "is_clear": False,
                "clarification_question": "Which path?",
                "understood_intent": None,
                "missing_dimensions": ["where"],
                "resolved_dimensions": {
                    "who": None,
                    "what": None,
                    "where": None,
                },
            }
        )
    )
    proc = _processor(mock_llm, mock_registry, mock_logger)
    result = await proc.clarify_intent("vague", [], round_number=1)
    assert result["is_clear"] is False
    assert result["clarification_question"] == "Which path?"
    assert result["understood_intent"] is None
    assert "where" in result["missing_dimensions"]
    assert len(result["conversation"]) == 1


@pytest.mark.asyncio
async def test_clarify_intent_partial_who_answer_keeps_where_missing(
    mock_llm, mock_logger, mock_registry
):
    mock_llm.responses.append(
        json.dumps(
            {
                "is_clear": True,
                "clarification_question": None,
                "understood_intent": (
                    "Remove write permissions for everyone on the file test1.txt"
                ),
                "missing_dimensions": [],
                "resolved_dimensions": {
                    "who": "everyone",
                    "what": "deny write",
                    "where": "test1.txt",
                },
            }
        )
    )
    proc = _processor(mock_llm, mock_registry, mock_logger)
    conversation = [{"role": "user", "content": "to everyone"}]
    result = await proc.clarify_intent(
        "Deny write access on file test1.txt",
        conversation,
        round_number=2,
    )
    assert result["is_clear"] is False
    assert "where" in result["missing_dimensions"]
    assert result["clarification_question"]
    q = result["clarification_question"].lower()
    assert "absolute path" in q or "path" in q


def test_validate_clarification_response_rejects_premature_clear():
    out = validate_clarification_response(
        {
            "is_clear": True,
            "clarification_question": None,
            "understood_intent": "deny write for everyone on test1.txt",
            "missing_dimensions": [],
            "resolved_dimensions": {
                "who": "everyone",
                "what": "deny write",
                "where": "test1.txt",
            },
        },
        raw_intent="Deny write access on file test1.txt",
        conversation=[{"role": "user", "content": "to everyone"}],
    )
    assert out["is_clear"] is False
    assert "where" in out["missing_dimensions"]


def test_validate_clarification_response_multi_dimension_mapping(tmp_path):
    from django.test import override_settings

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    target = sandbox / "test1.txt"
    target.write_text("x", encoding="utf-8")
    test_path = str(target)

    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=str(sandbox)):
        out = validate_clarification_response(
            {
                "is_clear": True,
                "clarification_question": None,
                "understood_intent": (
                    f"Deny write access for everyone on {test_path}"
                ),
                "missing_dimensions": [],
                "resolved_dimensions": {
                    "who": "everyone",
                    "what": "deny write",
                    "where": test_path,
                },
            },
            raw_intent="Deny write access on file test1.txt",
            conversation=[
                {
                    "role": "user",
                    "content": f"everyone on {test_path}",
                }
            ],
        )
    assert out["is_clear"] is True
    assert out["resolved_dimensions"]["who"] == "everyone"
    assert out["resolved_dimensions"]["where"] == test_path


def test_validate_task_scope_rejects_relative_only_intent():
    sub = "Deny write access on file test1.txt"
    tasks = [
        {
            "task_id": "t_1",
            "description": "deny write on /srv/invented/test1.txt",
            "is_reversible": True,
            "rollback_description": "restore",
        }
    ]
    scoped = validate_task_scope(sub, tasks)
    assert scoped == []


def test_validate_decomposition_requires_user_input_raises():
    with pytest.raises(ClarificationNeededError) as exc_info:
        validate_decomposition_response(
            {
                "needs_decomposition": False,
                "requires_user_input": True,
                "clarification_question": "Which path?",
                "sub_intents": [
                    {"id": "si_1", "description": "vague"},
                ],
                "reasoning": "unclear",
            }
        )
    assert exc_info.value.question == "Which path?"


def test_validate_decomposition_requires_single_sub_intent_when_not_decomposed():
    with pytest.raises(LLMParseError, match="exactly one"):
        validate_decomposition_response(
            {
                "needs_decomposition": False,
                "sub_intents": [
                    {"id": "si_1", "description": "a"},
                    {"id": "si_2", "description": "b"},
                ],
                "reasoning": "inconsistent",
            }
        )


def test_validate_clarification_response_unclear_empty_question():
    out = validate_clarification_response(
        {
            "is_clear": False,
            "clarification_question": None,
            "understood_intent": None,
        }
    )
    assert out["is_clear"] is False
    assert out["clarification_question"]
    assert "who" in out["clarification_question"].lower()
    assert out["understood_intent"] is None


def test_validate_clarification_response_unclear_whitespace_question():
    out = validate_clarification_response(
        {
            "is_clear": False,
            "clarification_question": "   ",
            "understood_intent": "partial guess",
        }
    )
    assert out["clarification_question"]
    assert out["understood_intent"] == "partial guess"


def test_validate_clarification_response_fully_satisfied_skips_readiness():
    out = validate_clarification_response(
        {
            "is_clear": False,
            "is_fully_satisfied": True,
            "is_partially_satisfied": False,
            "satisfaction_message": "Alice already has read access.",
            "clarification_question": None,
            "understood_intent": None,
            "missing_dimensions": [],
            "resolved_dimensions": {
                "who": "alice",
                "what": "grant read",
                "where": "/srv/data/file.txt",
            },
        },
    )
    assert out["is_clear"] is True
    assert out["is_fully_satisfied"] is True
    assert out["understood_intent"] is None


def test_validate_clarification_response_partial_blocks_clear_without_confirmation():
    out = validate_clarification_response(
        {
            "is_clear": True,
            "is_fully_satisfied": False,
            "is_partially_satisfied": True,
            "satisfaction_message": "Read access is already granted.",
            "clarification_question": None,
            "understood_intent": "grant write to alice on /srv/data/file.txt",
            "missing_dimensions": [],
            "resolved_dimensions": {
                "who": "alice",
                "what": "grant write",
                "where": "/srv/data/file.txt",
            },
        },
        raw_intent="grant read and write to alice on /srv/data/file.txt",
        partial_satisfaction_prompted=False,
    )
    assert out["is_clear"] is False
    assert "proceed" in out["clarification_question"].lower()


def test_validate_clarification_response_partial_allows_clear_after_prompted():
    from unittest.mock import patch

    from helpers.intent.readiness import ReadinessResult

    payload = {
        "is_clear": True,
        "is_fully_satisfied": False,
        "is_partially_satisfied": True,
        "satisfaction_message": "Read access is already granted.",
        "clarification_question": None,
        "understood_intent": "grant write to alice on /srv/data/file.txt",
        "missing_dimensions": [],
        "resolved_dimensions": {
            "who": "alice",
            "what": "grant write",
            "where": "/srv/data/file.txt",
        },
    }
    with patch(
        "llm.output_parser.assess_intent_readiness",
        return_value=ReadinessResult(ready=True),
    ):
        out = validate_clarification_response(
            payload,
            raw_intent="grant read and write to alice on /srv/data/file.txt",
            partial_satisfaction_prompted=True,
        )
    assert out["is_clear"] is True
    assert out["understood_intent"] == "grant write to alice on /srv/data/file.txt"


def test_validate_clarification_response_partial_uses_satisfaction_message():
    out = validate_clarification_response(
        {
            "is_clear": False,
            "is_fully_satisfied": False,
            "is_partially_satisfied": True,
            "satisfaction_message": "Read access is already granted. Proceed with write?",
            "clarification_question": None,
            "understood_intent": None,
            "missing_dimensions": [],
            "resolved_dimensions": {
                "who": "alice",
                "what": "grant read and write",
                "where": "/srv/data/file.txt",
            },
        },
    )
    assert out["is_clear"] is False
    assert out["is_partially_satisfied"] is True
    assert "already granted" in out["clarification_question"].lower()


def test_validate_clarification_response_unsatisfiable_coercion():
    out = validate_clarification_response(
        {
            "is_clear": False,
            "is_fully_satisfied": False,
            "is_partially_satisfied": False,
            "is_unsatisfiable": True,
            "satisfaction_message": "User creation is out of scope.",
            "clarification_question": None,
            "understood_intent": "create user bob",
            "missing_dimensions": [],
            "resolved_dimensions": {
                "who": "bob",
                "what": "create user",
                "where": "/srv/data",
            },
        },
    )
    assert out["is_unsatisfiable"] is True
    assert out["is_fully_satisfied"] is True
    assert out["is_partially_satisfied"] is False
    assert out["is_clear"] is True
    assert out["understood_intent"] is None


def test_validate_clarification_response_unsatisfiable_requires_message():
    out = validate_clarification_response(
        {
            "is_clear": True,
            "is_fully_satisfied": False,
            "is_partially_satisfied": False,
            "is_unsatisfiable": True,
            "satisfaction_message": None,
            "clarification_question": None,
            "understood_intent": None,
            "missing_dimensions": [],
            "resolved_dimensions": {},
        },
    )
    assert out["is_clear"] is False
    assert out["clarification_question"]


def test_validate_clarification_response_partial_impossibility_blocks_clear_without_confirmation():
    out = validate_clarification_response(
        {
            "is_clear": True,
            "is_fully_satisfied": False,
            "is_partially_satisfied": True,
            "is_unsatisfiable": False,
            "satisfaction_message": "User creation is out of scope and not possible on this system.",
            "clarification_question": None,
            "understood_intent": "grant read to alice on /srv/data",
            "missing_dimensions": [],
            "resolved_dimensions": {
                "who": "alice",
                "what": "grant read",
                "where": "/srv/data",
            },
        },
        raw_intent="create user bob and grant read to alice on /srv/data",
        partial_satisfaction_prompted=False,
    )
    assert out["is_clear"] is False
    assert out["is_partially_satisfied"] is True
    assert "proceed" in out["clarification_question"].lower()


@pytest.mark.asyncio
async def test_clarify_intent_skips_satisfaction_override_when_unsatisfiable(
    mock_llm, mock_logger, mock_registry, tmp_path
):
    from django.test import override_settings

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    target = sandbox / "file.txt"
    target.write_text("x", encoding="utf-8")
    test_path = str(target)

    mock_llm.responses.append(
        json.dumps(
            {
                "is_clear": True,
                "is_fully_satisfied": True,
                "is_partially_satisfied": False,
                "is_unsatisfiable": True,
                "satisfaction_message": "Default executable bits on new files are not possible on Linux.",
                "clarification_question": None,
                "understood_intent": None,
                "missing_dimensions": [],
                "resolved_dimensions": {
                    "who": "owner",
                    "what": "executable by default",
                    "where": test_path,
                },
            }
        )
    )
    proc = _processor(mock_llm, mock_registry, mock_logger)
    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=str(sandbox)):
        result = await proc.clarify_intent(
            f"make new files executable by default in {test_path}", [], round_number=1
        )
    assert result["is_unsatisfiable"] is True
    assert result["is_fully_satisfied"] is True
    assert "not possible" in result["satisfaction_message"].lower()


@pytest.mark.asyncio
async def test_clarify_intent_fully_satisfied_returns_flags(
    mock_llm, mock_logger, mock_registry, tmp_path
):
    from django.test import override_settings

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    target = sandbox / "file.txt"
    target.write_text("x", encoding="utf-8")
    test_path = str(target)

    mock_llm.responses.append(
        json.dumps(
            {
                "is_clear": True,
                "is_fully_satisfied": True,
                "is_partially_satisfied": False,
                "satisfaction_message": "Access already granted.",
                "clarification_question": None,
                "understood_intent": None,
                "missing_dimensions": [],
                "resolved_dimensions": {
                    "who": "alice",
                    "what": "grant read",
                    "where": test_path,
                },
            }
        )
    )
    proc = _processor(mock_llm, mock_registry, mock_logger)
    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=str(sandbox)):
        result = await proc.clarify_intent(
            f"grant read to alice on {test_path}", [], round_number=1
        )
    assert result["is_clear"] is True
    assert result["is_fully_satisfied"] is True
    assert result["understood_intent"] is None
    assert result["satisfaction_message"] == "Access already granted."


@pytest.mark.asyncio
async def test_clarify_intent_deny_read_on_world_readable_not_fully_satisfied(
    mock_llm, mock_logger, mock_registry, tmp_path
):
    """Regression: deny read for ubuntu on mode 664 must not short-circuit as satisfied."""
    from django.test import override_settings
    from unittest.mock import patch

    sandbox = tmp_path / "sandbox"
    test_folder = sandbox / "test_folder"
    test_folder.mkdir(parents=True)
    target = test_folder / "test1.txt"
    target.write_text("", encoding="utf-8")
    target.chmod(0o664)
    test_path = str(target)

    mock_llm.responses.append(
        json.dumps(
            {
                "is_clear": True,
                "is_fully_satisfied": False,
                "is_partially_satisfied": False,
                "satisfaction_message": None,
                "clarification_question": None,
                "understood_intent": f"Deny read access to user ubuntu on {test_path}",
                "missing_dimensions": [],
                "resolved_dimensions": {
                    "who": "ubuntu",
                    "what": "deny read",
                    "where": test_path,
                },
            }
        )
    )
    proc = _processor(mock_llm, mock_registry, mock_logger)
    user_records = [{"username": "ubuntu", "groups": ["ubuntu"]}]
    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=str(sandbox)):
        with patch(
            "modules.intent_processing.collect_user_metadata",
            return_value=user_records,
        ):
            result = await proc.clarify_intent(
                f"Deny read access to user ubuntu on {test_path}",
                [],
                round_number=1,
            )
    assert result["is_fully_satisfied"] is False
    assert result.get("understood_intent") is not None


@pytest.mark.asyncio
async def test_clarification_limit_raises(mock_llm, mock_logger, mock_registry):
    proc = _processor(mock_llm, mock_registry, mock_logger)
    with pytest.raises(ClarificationLimitError):
        await proc.clarify_intent("x", [], round_number=proc.CLARIFICATION_LIMIT + 1)


@pytest.mark.asyncio
async def test_decompose_single_intent(mock_llm, mock_logger, mock_registry):
    mock_llm.responses.append(
        json.dumps(
            {
                "needs_decomposition": False,
                "sub_intents": [
                    {"id": "si_1", "description": "single intent desc"},
                ],
                "reasoning": "one subject one path",
            }
        )
    )
    proc = _processor(mock_llm, mock_registry, mock_logger)
    subs, rid, needs_decomposition = await proc.decompose_intent("intent", "intent-1")
    assert len(subs) == 1
    assert subs[0]["id"] == "si_1"
    assert rid == "test-reasoning-id"
    assert needs_decomposition is False
    reasoning_calls = [
        c
        for c in mock_logger.process_request.call_args_list
        if c[0][1] == "reasoning" and c[0][2] == "store"
    ]
    assert reasoning_calls


@pytest.mark.asyncio
async def test_decompose_multiple_intents(mock_llm, mock_logger, mock_registry):
    mock_llm.responses.append(
        json.dumps(
            {
                "needs_decomposition": True,
                "sub_intents": [
                    {"id": "si_1", "description": "a"},
                    {"id": "si_2", "description": "b"},
                ],
                "reasoning": "split",
            }
        )
    )
    proc = _processor(mock_llm, mock_registry, mock_logger)
    subs, _, needs_decomposition = await proc.decompose_intent("intent", "id")
    assert len(subs) == 2
    assert needs_decomposition is True


@pytest.mark.asyncio
async def test_generate_tasks_basic(mock_llm, mock_logger, mock_registry):
    mock_llm.responses.append(
        json.dumps(
            {
                "tasks": [
                    {
                        "task_id": "t_1",
                        "description": "set perms",
                        "is_reversible": True,
                        "rollback_description": "restore mode",
                    }
                ],
                "reasoning": "need chmod",
            }
        )
    )
    proc = _processor(mock_llm, mock_registry, mock_logger)
    sub_intents = [{"id": "si_1", "description": "do something"}]
    tasks, _ = await proc.generate_tasks(sub_intents, "intent-x")
    tool_calls = [
        c
        for c in mock_logger.process_request.call_args_list
        if c[0][1] == "context_enrichment" and c[0][2] == "query_tools"
    ]
    assert tool_calls
    assert len(tasks) == 1
    assert tasks[0]["sub_intent_id"] == "si_1"
    assert tasks[0]["task_id"] == "si_1_t_1"
    assert tasks[0]["reasoning_id"] == "test-reasoning-id"


@pytest.mark.asyncio
async def test_map_tools_success(mock_llm, mock_logger, mock_registry):
    from django.conf import settings

    test_path = str(settings.TEST_SANDBOX_DIR / "test1.txt")
    mock_llm.responses.append(
        json.dumps(
            {
                "tool_mappings": [
                    {
                        "task_id": "t_1",
                        "tool_id": "chmod",
                        "arguments": {"path": test_path, "mode": "750"},
                        "rollback_tool_id": "chmod",
                        "rollback_arguments": {
                            "path": test_path,
                            "mode": "755",
                        },
                        "reasoning": "chmod for mode",
                    }
                ],
                "unmappable_tasks": [],
            }
        )
    )
    proc = _processor(mock_llm, mock_registry, mock_logger)
    tasks = [
        {
            "task_id": "t_1",
            "description": f"chmod path {test_path}",
            "is_reversible": True,
            "rollback_description": "x",
        }
    ]
    with patch("llm.output_parser.get_registry", return_value=mock_registry):
        with patch(
            "modules.intent_processing.build_tool_mapping_prompt",
            wraps=prompts_module.build_tool_mapping_prompt,
        ) as mock_build:
            mappings, reasoning_id = await proc.map_tools(
                tasks,
                "intent-x",
                path_context=f"deny write on {test_path}",
            )
            meta = mock_build.call_args.kwargs.get("path_metadata", "")
            assert "Path metadata" in meta
    assert len(mappings) == 1
    assert mappings[0]["tool_id"] == "chmod"
    assert reasoning_id == "test-reasoning-id"


@pytest.mark.asyncio
async def test_map_tools_resolves_permission_changes(
    mock_llm, mock_logger, mock_registry, tmp_path
):
    from django.test import override_settings

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    test_path = sandbox / "perm_resolve_test.txt"
    test_path.write_text("content")
    os.chmod(test_path, 0o755)
    test_path_str = str(test_path)

    mock_llm.responses.append(
        json.dumps(
            {
                "tool_mappings": [
                    {
                        "task_id": "t_1",
                        "tool_id": "chmod",
                        "arguments": {
                            "path": test_path_str,
                            "permission_changes": [
                                {
                                    "who": "owner",
                                    "permission": "write",
                                    "action": "deny",
                                }
                            ],
                        },
                        "rollback_tool_id": "chmod",
                        "rollback_arguments": {
                            "path": test_path_str,
                            "mode": "644",
                        },
                        "reasoning": "deny owner write preserving other bits",
                    }
                ],
                "unmappable_tasks": [],
            }
        )
    )
    proc = _processor(mock_llm, mock_registry, mock_logger)
    tasks = [
        {
            "task_id": "t_1",
            "description": f"deny owner write on {test_path_str}",
            "is_reversible": True,
            "rollback_description": "restore mode",
        }
    ]
    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=str(sandbox)):
        with patch("llm.output_parser.get_registry", return_value=mock_registry):
            mappings, _ = await proc.map_tools(tasks, "intent-x")
    assert mappings[0]["arguments"]["mode"] == "u-w"
    assert "permission_changes" not in mappings[0]["arguments"]
    assert mappings[0]["rollback_arguments"]["mode"] == "755"


@pytest.mark.asyncio
async def test_map_tools_single_chmod_for_duplicate_tasks(
    mock_llm, mock_logger, mock_registry, tmp_path
):
    from django.test import override_settings

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    test_path = sandbox / "dup_chmod_test.txt"
    test_path.write_text("content")
    os.chmod(test_path, 0o755)
    test_path_str = str(test_path)

    mock_llm.responses.append(
        json.dumps(
            {
                "tool_mappings": [
                    {
                        "task_id": "t_1",
                        "tool_id": "chmod",
                        "arguments": {
                            "path": test_path_str,
                            "permission_changes": [
                                {
                                    "who": "owner",
                                    "permission": "write",
                                    "action": "deny",
                                }
                            ],
                        },
                        "rollback_tool_id": "chmod",
                        "rollback_arguments": {
                            "path": test_path_str,
                            "mode": "755",
                        },
                        "reasoning": "deny owner write",
                    },
                    {
                        "task_id": "t_2",
                        "tool_id": "chmod",
                        "arguments": {
                            "path": test_path_str,
                            "permission_changes": [
                                {
                                    "who": "group",
                                    "permission": "write",
                                    "action": "deny",
                                }
                            ],
                        },
                        "rollback_tool_id": "chmod",
                        "rollback_arguments": {
                            "path": test_path_str,
                            "mode": "755",
                        },
                        "reasoning": "deny group write",
                    },
                ],
                "unmappable_tasks": [],
            }
        )
    )
    proc = _processor(mock_llm, mock_registry, mock_logger)
    tasks = [
        {
            "task_id": "t_1",
            "description": f"deny owner write on {test_path_str}",
            "is_reversible": True,
            "rollback_description": "restore mode",
        },
        {
            "task_id": "t_2",
            "description": f"deny group write on {test_path_str}",
            "is_reversible": True,
            "rollback_description": "restore mode",
        },
    ]
    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=str(sandbox)):
        with patch("llm.output_parser.get_registry", return_value=mock_registry):
            mappings, _ = await proc.map_tools(tasks, "intent-x")
    assert len(mappings) == 1
    assert mappings[0]["task_id"] == "t_1"
    assert mappings[0]["arguments"]["mode"] == "g-w,u-w"
    assert mappings[0]["absorbed_task_ids"] == ["t_2"]
    assert mappings[0]["rollback_arguments"]["mode"] == "755"


def test_resolve_tool_arguments_chmod_permission_changes(tmp_path):
    from django.test import override_settings

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    file_path = sandbox / "file.txt"
    file_path.write_text("x")
    os.chmod(file_path, 0o644)

    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=str(sandbox)):
        args, original = resolve_tool_arguments(
            "chmod",
            {
                "path": str(file_path),
                "permission_changes": [
                    {"who": "owner", "permission": "write", "action": "deny"}
                ],
            },
        )
    assert args["mode"] == "u-w"
    assert original == "644"
    assert "permission_changes" not in args


@pytest.mark.asyncio
async def test_map_tools_non_whitelisted(mock_llm, mock_logger, mock_registry):
    mock_llm.responses.append(
        json.dumps(
            {
                "tool_mappings": [
                    {
                        "task_id": "t_1",
                        "tool_id": "rm",
                        "arguments": {"path": "/srv/data"},
                        "rollback_tool_id": None,
                        "rollback_arguments": None,
                        "reasoning": "bad",
                    }
                ],
                "unmappable_tasks": [],
            }
        )
    )
    proc = _processor(mock_llm, mock_registry, mock_logger)
    tasks = [
        {
            "task_id": "t_1",
            "description": "delete",
            "is_reversible": False,
            "rollback_description": None,
        }
    ]
    with patch("llm.output_parser.get_registry", return_value=mock_registry):
        with pytest.raises(UnmappableTaskError):
            await proc.map_tools(tasks, "intent-x")


@pytest.mark.asyncio
async def test_map_tools_unmappable_task(mock_llm, mock_logger, mock_registry):
    mock_llm.responses.append(
        json.dumps(
            {
                "tool_mappings": [],
                "unmappable_tasks": [
                    {"task_id": "t_1", "reason": "no matching tool"},
                ],
            }
        )
    )
    proc = _processor(mock_llm, mock_registry, mock_logger)
    tasks = [
        {
            "task_id": "t_1",
            "description": "weird",
            "is_reversible": False,
            "rollback_description": None,
        }
    ]
    with patch("llm.output_parser.get_registry", return_value=mock_registry):
        with pytest.raises(UnmappableTaskError):
            await proc.map_tools(tasks, "intent-x")


def test_sanitize_path_traversal():
    with pytest.raises(SecurityError):
        sanitize_arguments("chmod", {"path": "/srv/../../etc/passwd", "mode": "777"})


def test_sanitize_command_injection():
    with pytest.raises(SecurityError):
        sanitize_arguments(
            "chmod", {"path": "/srv/data; rm -rf /", "mode": "755"}
        )


def test_sanitize_disallowed_path():
    with pytest.raises(SecurityError):
        sanitize_arguments("chmod", {"path": "/etc/sudoers", "mode": "644"})


def test_sanitize_nested_list_flag_injection():
    with pytest.raises(SecurityError, match="dash"):
        sanitize_arguments("chmod", {"path": "/srv/data", "items": ["-rf"]})


def test_sanitize_nested_dict_metachar():
    with pytest.raises(SecurityError, match="metacharacter"):
        sanitize_arguments("chmod", {"path": "/srv/data", "opts": {"x": "a;b"}})


def test_sanitize_top_level_dash_prefix_rejected():
    with pytest.raises(SecurityError, match="dash"):
        sanitize_arguments("chmod", {"path": "/srv/data", "mode": "-R"})


def test_sanitize_setfacl_acl_spec_allows_commas_but_rejects_null_byte():
    sanitize_arguments(
        "setfacl",
        {"path": "/srv/data/file", "acl_spec": "u:alice:rwx,g:staff:r--"},
    )
    with pytest.raises(SecurityError):
        sanitize_arguments(
            "setfacl",
            {"path": "/srv/data/file", "acl_spec": "u:alice:rwx\x00"},
        )


def _valid_irm_json(owner: str = "user_1", path: str = "/srv/reports"):
    return json.dumps(
        {
            "intent_id": "will-be-overwritten",
            "intent_status": "provisioning",
            "action": "allow",
            "scope": [{"type": "path", "value": path}],
            "conditions": {"combiner": "AND", "rules": []},
            "owner": owner,
            "parent_id": None,
            "depends_on": [],
            "sub_intents": [],
            "metadata": {
                "raw_intent_in_NL": f"allow user alice to read {path}",
                "version": "1.0",
                "timestamp": "2026-01-01T00:00:00+00:00",
            },
            "associated_tasks": [
                {
                    "task_id": "t_1",
                    "tool": "chmod",
                    "arguments": [path, "755"],
                    "task_status": "pending",
                    "depends_on": [],
                    "reasoning_id": None,
                    "task_type": "primary",
                    "rollback_tasks": [],
                }
            ],
            "reasoning_id": None,
        }
    )


@pytest.mark.asyncio
async def test_generate_irm_valid(mock_llm, mock_logger, mock_registry):
    mock_llm.responses.append(_valid_irm_json())
    proc = _processor(mock_llm, mock_registry, mock_logger)
    irm = await proc.generate_irm(
        "allow user alice to read /srv/reports",
        [{"id": "si_1", "description": "..."}],
        [
            {
                "task_id": "t_1",
                "tool_id": "chmod",
                "arguments": {"path": "/srv/reports", "mode": "755"},
            }
        ],
        "user_1",
        "fixed-intent-id",
        pipeline_tasks=[
            {"task_id": "t_1", "sub_intent_id": "si_1", "reasoning_id": "plan-rid"}
        ],
        decomposition_reasoning_id="dec-rid",
        tool_mapping_reasoning_id="map-rid",
    )
    assert irm.intent_id == "fixed-intent-id"
    assert irm.owner == "user_1"
    assert irm.intent_status.value == "provisioning"
    assert irm.reasoning_id == "map-rid"
    assert irm.associated_tasks[0].reasoning_id == "plan-rid"


@pytest.mark.asyncio
async def test_generate_irm_uses_validated_task_mappings(mock_llm, mock_logger, mock_registry):
    """Sanitized map_tools() values must win over LLM-regenerated tool arguments."""
    irm_data = json.loads(_valid_irm_json())
    irm_data["associated_tasks"][0]["arguments"] = ["/srv/reports", "777"]
    mock_llm.responses.append(json.dumps(irm_data))
    proc = _processor(mock_llm, mock_registry, mock_logger)
    irm = await proc.generate_irm(
        "allow user alice to read /srv/reports",
        [{"id": "si_1", "description": "..."}],
        [
            {
                "task_id": "t_1",
                "tool_id": "chmod",
                "arguments": {"path": "/srv/reports", "mode": "755"},
            }
        ],
        "user_1",
        "fixed-intent-id",
        pipeline_tasks=[{"task_id": "t_1", "sub_intent_id": "si_1"}],
    )
    assert irm.associated_tasks[0].tool == "chmod"
    assert irm.associated_tasks[0].arguments == ["/srv/reports", "755"]


@pytest.mark.asyncio
async def test_revise_irm_limit_raises(mock_llm, mock_logger, mock_registry):
    proc = _processor(mock_llm, mock_registry, mock_logger)
    irm_dict = json.loads(_valid_irm_json())
    with pytest.raises(RevisionLimitError):
        await proc.revise_irm(
            irm_dict,
            "change something",
            revision_count=proc.REVISION_LIMIT,
            intent_id="x",
        )


def test_extract_sub_intents_from_irm_root_tasks():
    data = json.loads(_valid_irm_json())
    sub_intents = _extract_sub_intents_from_irm(data)
    assert len(sub_intents) == 1
    assert sub_intents[0]["id"] == "root"
    assert "allow" in sub_intents[0]["description"]


def test_extract_sub_intents_from_irm_nested_children():
    data = {
        "action": "allow",
        "scope": [],
        "associated_tasks": [],
        "sub_intents": [
            {
                "action": "deny",
                "scope": [{"type": "path", "value": "/a/test1.txt"}],
                "metadata": {"sub_intent_id": "si_1"},
                "associated_tasks": [
                    {
                        "task_id": "si_1_t_1",
                        "tool": "chmod",
                        "arguments": ["/a/test1.txt", "464"],
                        "task_type": "primary",
                    }
                ],
            },
            {
                "action": "deny",
                "scope": [{"type": "path", "value": "/a/test2.txt"}],
                "metadata": {"sub_intent_id": "si_2"},
                "associated_tasks": [
                    {
                        "task_id": "si_2_t_1",
                        "tool": "setfacl",
                        "arguments": ["/a/test2.txt", "u:testuser:---"],
                        "task_type": "primary",
                    }
                ],
            },
        ],
    }
    sub_intents = _extract_sub_intents_from_irm(data)
    assert {si["id"] for si in sub_intents} == {"si_1", "si_2"}


def test_extract_pipeline_tasks_from_irm_root_and_nested():
    root_data = json.loads(_valid_irm_json())
    root_sub_intents = _extract_sub_intents_from_irm(root_data)
    root_tasks = _extract_pipeline_tasks_from_irm(root_data, root_sub_intents)
    assert len(root_tasks) == 1
    assert root_tasks[0]["task_id"] == "t_1"
    assert root_tasks[0]["sub_intent_id"] == "root"
    assert "chmod" in root_tasks[0]["description"]

    nested_data = {
        "action": "allow",
        "scope": [],
        "associated_tasks": [],
        "sub_intents": [
            {
                "action": "deny",
                "scope": [{"type": "path", "value": "/a/test1.txt"}],
                "metadata": {"sub_intent_id": "si_1"},
                "associated_tasks": [
                    {
                        "task_id": "si_1_t_1",
                        "tool": "chmod",
                        "arguments": ["/a/test1.txt", "464"],
                        "task_type": "primary",
                    }
                ],
            }
        ],
    }
    nested_sub_intents = _extract_sub_intents_from_irm(nested_data)
    nested_tasks = _extract_pipeline_tasks_from_irm(nested_data, nested_sub_intents)
    assert len(nested_tasks) == 1
    assert nested_tasks[0]["task_id"] == "si_1_t_1"
    assert nested_tasks[0]["sub_intent_id"] == "si_1"
    assert "chmod" in nested_tasks[0]["description"]
    assert "/a/test1.txt" in nested_tasks[0]["description"]


def test_task_description_includes_acl_changes():
    desc = _task_description_from_associated(
        {
            "tool": "setfacl",
            "arguments": {
                "path": "/home/ubuntu/ibss/test_folder/test2.txt",
                "acl_changes": "u:admin1:r-x",
            },
        },
        node_nl="Deny write access to user admin1 on file /home/ubuntu/ibss/test_folder/test2.txt",
    )
    assert "admin1" in desc
    assert "acl_changes" in desc
    assert "setfacl" in desc


def test_sub_intent_description_prefers_raw_intent_nl():
    node = {
        "action": "update",
        "scope": [{"type": "path", "value": "/home/ubuntu/ibss/test_folder/test2.txt"}],
        "metadata": {
            "raw_intent_in_NL": (
                "Deny write access to user admin1 on file "
                "/home/ubuntu/ibss/test_folder/test2.txt"
            ),
        },
    }
    assert _sub_intent_description_from_node(node).startswith("Deny write access to user admin1")


@pytest.mark.asyncio
async def test_revise_irm_reruns_map_tools(mock_llm, mock_logger, mock_registry, tmp_path):
    from django.test import override_settings

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    reports = sandbox / "reports"
    reports.mkdir()
    test_path = str(reports)

    revised = json.loads(_valid_irm_json(path=test_path))
    revised["associated_tasks"][0]["arguments"] = [test_path, "777"]
    mock_llm.responses.append(json.dumps(revised))
    mock_llm.responses.append(
        json.dumps(
            {
                "tool_mappings": [
                    {
                        "task_id": "t_1",
                        "tool_id": "chmod",
                        "arguments": {"path": test_path, "mode": "755"},
                        "rollback_tool_id": "chmod",
                        "rollback_arguments": {"path": test_path, "mode": "644"},
                        "reasoning": "validated mapping",
                    }
                ],
                "unmappable_tasks": [],
            }
        )
    )
    proc = _processor(mock_llm, mock_registry, mock_logger)
    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=[str(sandbox)]):
        with patch("llm.output_parser.get_registry", return_value=mock_registry):
            irm = await proc.revise_irm(
                json.loads(_valid_irm_json(path=test_path)),
                "use mode 755 instead",
                revision_count=0,
                intent_id="revise-intent-id",
                planning_intent=f"allow read on {test_path}",
            )
    assert irm.associated_tasks[0].tool == "chmod"
    assert irm.associated_tasks[0].arguments == [test_path, "755"]


@pytest.mark.asyncio
async def test_revise_irm_sanitizes_revised_arguments(
    mock_llm, mock_logger, mock_registry, tmp_path
):
    from django.test import override_settings

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    reports = sandbox / "reports"
    reports.mkdir()
    test_path = str(reports)

    revised = json.loads(_valid_irm_json(path=f"{test_path}/../etc/passwd"))
    mock_llm.responses.append(json.dumps(revised))
    mock_llm.responses.append(
        json.dumps(
            {
                "tool_mappings": [
                    {
                        "task_id": "t_1",
                        "tool_id": "chmod",
                        "arguments": {
                            "path": f"{test_path}/../etc/passwd",
                            "mode": "755",
                        },
                        "reasoning": "bad path",
                    }
                ],
                "unmappable_tasks": [],
            }
        )
    )
    proc = _processor(mock_llm, mock_registry, mock_logger)
    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=[str(sandbox)]):
        with patch("llm.output_parser.get_registry", return_value=mock_registry):
            with pytest.raises(SecurityError):
                await proc.revise_irm(
                    json.loads(_valid_irm_json(path=test_path)),
                    "change path",
                    revision_count=0,
                    intent_id="revise-security-id",
                )


@pytest.mark.asyncio
async def test_revise_irm_materializes_rollback_tasks(
    mock_llm, mock_logger, mock_registry, tmp_path
):
    from django.test import override_settings

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    reports = sandbox / "reports"
    reports.mkdir()
    test_path = str(reports)

    revised = json.loads(_valid_irm_json(path=test_path))
    revised["associated_tasks"][0]["rollback_tasks"] = []
    mock_llm.responses.append(json.dumps(revised))
    mock_llm.responses.append(
        json.dumps(
            {
                "tool_mappings": [
                    {
                        "task_id": "t_1",
                        "tool_id": "chmod",
                        "arguments": {"path": test_path, "mode": "755"},
                        "rollback_tool_id": "chmod",
                        "rollback_arguments": {"path": test_path, "mode": "644"},
                        "reasoning": "with rollback",
                    }
                ],
                "unmappable_tasks": [],
            }
        )
    )
    proc = _processor(mock_llm, mock_registry, mock_logger)
    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=[str(sandbox)]):
        with patch("llm.output_parser.get_registry", return_value=mock_registry):
            irm = await proc.revise_irm(
                json.loads(_valid_irm_json(path=test_path)),
                "add rollback",
                revision_count=0,
                intent_id="revise-rollback-id",
            )
    rollback_tasks = [
        t for t in irm.get_all_tasks_flat() if t.task_type.value == "rollback"
    ]
    assert len(rollback_tasks) == 1
    assert rollback_tasks[0].tool == "chmod"
    assert irm.associated_tasks[0].rollback_tasks == [rollback_tasks[0].task_id]


@pytest.mark.asyncio
async def test_revise_irm_unmappable_task_raises(mock_llm, mock_logger, mock_registry):
    revised = json.loads(_valid_irm_json())
    mock_llm.responses.append(json.dumps(revised))
    mock_llm.responses.append(
        json.dumps(
            {
                "tool_mappings": [],
                "unmappable_tasks": [
                    {"task_id": "t_1", "reason": "no suitable tool"},
                ],
            }
        )
    )
    proc = _processor(mock_llm, mock_registry, mock_logger)
    mock_ui = MagicMock()
    with (
        patch("llm.output_parser.get_registry", return_value=mock_registry),
        patch(
            "modules.user_interaction.get_user_interaction",
            return_value=mock_ui,
        ),
    ):
        with pytest.raises(UnmappableTaskError) as exc_info:
            await proc.revise_irm(
                json.loads(_valid_irm_json()),
                "use unsupported tool",
                revision_count=0,
                intent_id="unmappable-revise-id",
            )
    mock_ui.notify_termination.assert_called_once_with(
        "unmappable-revise-id",
        reason="Tool not found",
        phase="tool_mapping",
        unmappable_tasks=[{"task_id": "t_1", "reason": "no suitable tool"}],
    )
    assert exc_info.value.intent_id == "unmappable-revise-id"


@pytest.mark.asyncio
async def test_revise_irm_no_clarification_needed_error(
    mock_llm, mock_logger, mock_registry, tmp_path
):
    from django.test import override_settings

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    test_file = sandbox / "test2.txt"
    test_file.write_text("x", encoding="utf-8")
    test_path = str(test_file)

    revised = {
        "intent_id": "revise-id",
        "intent_status": "provisioning",
        "action": "update",
        "scope": [{"type": "path", "value": test_path}],
        "conditions": {"combiner": "AND", "rules": []},
        "owner": "user_01",
        "sub_intents": [
            {
                "intent_status": "provisioning",
                "action": "update",
                "scope": [{"type": "path", "value": test_path}],
                "conditions": {"combiner": "AND", "rules": []},
                "owner": "user_01",
                "metadata": {
                    "raw_intent_in_NL": f"Deny write access to user admin1 on file {test_path}",
                    "version": "1.1",
                    "timestamp": "2026-01-01T00:00:00+00:00",
                },
                "associated_tasks": [
                    {
                        "task_id": "si_1_t_1",
                        "tool": "setfacl",
                        "arguments": {
                            "path": test_path,
                            "acl_changes": "u:admin1:r-x",
                        },
                        "task_type": "primary",
                    }
                ],
            }
        ],
        "metadata": {
            "raw_intent_in_NL": f"Deny write access to user admin1 on file {test_path}",
            "version": "1.0",
            "timestamp": "2026-01-01T00:00:00+00:00",
        },
        "associated_tasks": [],
    }
    mock_llm.responses.append(json.dumps(revised))
    mock_llm.responses.append(
        json.dumps(
            {
                "requires_user_input": True,
                "clarification_question": "Please specify ACL entries",
                "tool_mappings": [],
                "unmappable_tasks": [
                    {
                        "task_id": "si_1_t_1",
                        "reason": "missing ACL specifications",
                    }
                ],
            }
        )
    )
    proc = _processor(mock_llm, mock_registry, mock_logger)
    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=[str(sandbox)]):
        with patch("llm.output_parser.get_registry", return_value=mock_registry):
            with patch(
                "modules.user_interaction.get_user_interaction",
                return_value=MagicMock(),
            ):
                with pytest.raises(UnmappableTaskError) as exc_info:
                    await proc.revise_irm(
                        json.loads(_valid_irm_json(path=test_path)),
                        "change user to admin1",
                        revision_count=0,
                        intent_id="no-clarify-revise-id",
                    )
    assert exc_info.value.intent_id == "no-clarify-revise-id"


@pytest.mark.asyncio
async def test_revise_irm_subject_change_admin1(
    mock_llm, mock_logger, mock_registry, tmp_path
):
    from django.test import override_settings

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    test_file = sandbox / "test_folder" / "test2.txt"
    test_file.parent.mkdir(parents=True, exist_ok=True)
    test_file.write_text("x", encoding="utf-8")
    test_path = str(test_file)

    revised = {
        "intent_id": "revise-admin1-id",
        "intent_status": "provisioning",
        "action": "update",
        "scope": [{"type": "path", "value": test_path}],
        "conditions": {"combiner": "AND", "rules": []},
        "owner": "user_01",
        "sub_intents": [
            {
                "intent_status": "provisioning",
                "action": "update",
                "scope": [{"type": "path", "value": test_path}],
                "conditions": {"combiner": "AND", "rules": []},
                "owner": "user_01",
                "metadata": {
                    "raw_intent_in_NL": f"Deny write access to user admin1 on file {test_path}",
                    "version": "1.1",
                    "timestamp": "2026-01-01T00:00:00+00:00",
                },
                "associated_tasks": [
                    {
                        "task_id": "si_1_t_1",
                        "tool": "setfacl",
                        "arguments": {
                            "path": test_path,
                            "acl_changes": "u:admin1:r-x",
                        },
                        "task_type": "primary",
                        "rollback_tasks": [],
                    }
                ],
            }
        ],
        "metadata": {
            "raw_intent_in_NL": f"Deny write access to user admin1 on file {test_path}",
            "version": "1.1",
            "timestamp": "2026-01-01T00:00:00+00:00",
        },
        "associated_tasks": [],
    }
    mock_llm.responses.append(json.dumps(revised))
    mock_llm.responses.append(
        json.dumps(
            {
                "requires_user_input": False,
                "clarification_question": None,
                "tool_mappings": [
                    {
                        "task_id": "si_1_t_1",
                        "tool_id": "setfacl",
                        "arguments": {
                            "path": test_path,
                            "acl_changes": [
                                {
                                    "subject_type": "user",
                                    "subject": "admin1",
                                    "permission": "write",
                                    "action": "deny",
                                }
                            ],
                        },
                        "rollback_tool_id": "setfacl",
                        "rollback_arguments": {
                            "path": test_path,
                            "replace_entire_acl": True,
                            "acl_spec": (
                                "# file: test2.txt\n"
                                "# owner: ubuntu\n"
                                "user::rw-\ngroup::rw-\nother::r--\n"
                            ),
                        },
                        "reasoning": "admin1 is not the owner",
                    }
                ],
                "unmappable_tasks": [],
            }
        )
    )
    current = json.loads(_valid_irm_json(path=test_path))
    current["associated_tasks"] = []
    current["sub_intents"] = [
        {
            "intent_status": "provisioning",
            "action": "update",
            "scope": [{"type": "path", "value": test_path}],
            "conditions": {"combiner": "AND", "rules": []},
            "owner": "user_01",
            "metadata": {
                "raw_intent_in_NL": f"Deny write access to user ubuntu on file {test_path}",
                "version": "1.0",
                "timestamp": "2026-01-01T00:00:00+00:00",
            },
            "associated_tasks": [
                {
                    "task_id": "si_1_t_1",
                    "tool": "chmod",
                    "arguments": [test_path, "464"],
                    "task_type": "primary",
                    "rollback_tasks": [],
                }
            ],
        }
    ]
    proc = _processor(mock_llm, mock_registry, mock_logger)
    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=[str(sandbox)]):
        with patch("llm.output_parser.get_registry", return_value=mock_registry):
            irm = await proc.revise_irm(
                current,
                "Instead of ubuntu change the user to admin1",
                revision_count=0,
                intent_id="revise-admin1-id",
                planning_intent=f"chmod u-w {test_path}",
            )
    primary = [
        t
        for t in irm.get_all_tasks_flat()
        if t.task_type.value == "primary"
    ]
    assert len(primary) == 1
    assert primary[0].tool == "setfacl"
    assert isinstance(primary[0].arguments, list)
    assert test_path in primary[0].arguments[0]


@pytest.mark.asyncio
async def test_full_pipeline(mock_llm, mock_logger, mock_registry, tmp_path):
    from django.test import override_settings

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    reports = sandbox / "reports"
    reports.mkdir()
    test_path = str(reports)

    mock_llm.responses.extend(
        [
            json.dumps(
                {
                    "needs_decomposition": False,
                    "sub_intents": [
                        {
                            "id": "si_1",
                            "description": f"allow user alice to read {test_path}",
                        }
                    ],
                    "reasoning": "single",
                }
            ),
            json.dumps(
                {
                    "tasks": [
                        {
                            "task_id": "t_1",
                            "description": "ensure readable",
                            "is_reversible": True,
                            "rollback_description": "restore mode",
                        }
                    ],
                    "reasoning": "chmod",
                }
            ),
            json.dumps(
                {
                    "tool_mappings": [
                        {
                            "task_id": "si_1_t_1",
                            "tool_id": "chmod",
                            "arguments": {
                                "path": test_path,
                                "mode": "755",
                            },
                            "rollback_tool_id": "chmod",
                            "rollback_arguments": {
                                "path": test_path,
                                "mode": "644",
                            },
                            "reasoning": "map to chmod",
                        }
                    ],
                    "unmappable_tasks": [],
                }
            ),
            _valid_irm_json("user_1", path=test_path),
        ]
    )
    proc = _processor(mock_llm, mock_registry, mock_logger)
    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=str(sandbox)):
        with patch("llm.output_parser.get_registry", return_value=mock_registry):
            irm, _, needs_decomposition = await proc.process_intent(
                f"allow user alice to read {test_path}",
                "user_1",
                intent_id="test-intent-id",
            )
    assert irm.intent_id == "test-intent-id"
    assert needs_decomposition is False
    assert irm.owner == "user_1"
    assert irm.intent_status.value == "provisioning"
    reasoning_calls = [
        c
        for c in mock_logger.process_request.call_args_list
        if c[0][1] == "reasoning" and c[0][2] == "store"
    ]
    assert len(reasoning_calls) == 3
    assert irm.reasoning_id == "test-reasoning-id"
    assert irm.associated_tasks[0].reasoning_id == "test-reasoning-id"


@pytest.mark.asyncio
async def test_process_intent_unmappable_notifies_uim_and_reraises(
    mock_llm, mock_logger, mock_registry
):
    mock_llm.responses.extend(
        [
            json.dumps(
                {
                    "needs_decomposition": False,
                    "sub_intents": [{"id": "si_1", "description": "weird task"}],
                    "reasoning": "single",
                }
            ),
            json.dumps(
                {
                    "tasks": [
                        {
                            "task_id": "t_1",
                            "description": "weird",
                            "is_reversible": False,
                            "rollback_description": None,
                        }
                    ],
                    "reasoning": "none",
                }
            ),
            json.dumps(
                {
                    "tool_mappings": [],
                    "unmappable_tasks": [
                        {"task_id": "t_1", "reason": "no matching tool"},
                    ],
                }
            ),
        ]
    )
    proc = _processor(mock_llm, mock_registry, mock_logger)
    mock_ui = MagicMock()
    with (
        patch("llm.output_parser.get_registry", return_value=mock_registry),
        patch(
            "modules.user_interaction.get_user_interaction",
            return_value=mock_ui,
        ),
    ):
        with pytest.raises(UnmappableTaskError) as exc_info:
            await proc.process_intent(
                "weird intent",
                "user_1",
                intent_id="test-intent-id",
            )
    mock_ui.notify_termination.assert_called_once_with(
        "test-intent-id",
        reason="Tool not found",
        phase="tool_mapping",
        unmappable_tasks=[{"task_id": "t_1", "reason": "no matching tool"}],
    )
    assert exc_info.value.intent_id == "test-intent-id"


def test_validate_task_scope_rejects_out_of_scope_paths():
    sub = "deny write for ubuntu on /home/ubuntu/test_folder/test1.txt"
    tasks = [
        {
            "task_id": "t_1",
            "description": "deny read for testuser on /home/ubuntu/test_folder/test2.txt",
            "is_reversible": True,
            "rollback_description": "restore",
        }
    ]
    scoped = validate_task_scope(sub, tasks)
    assert scoped == []


def test_validate_task_scope_accepts_wildcard_expanded_paths():
    sub = "deny write on /srv/data/*.txt"
    tasks = [
        {
            "task_id": "t_1",
            "description": "deny write on /srv/data/a.txt",
            "is_reversible": True,
            "rollback_description": "restore",
        }
    ]
    records = [
        {
            "path": "/srv/data/*.txt",
            "exists": True,
            "is_wildcard": True,
            "files_covered": ["/srv/data/a.txt", "/srv/data/b.txt"],
            "total_count": 2,
        }
    ]
    scoped = validate_task_scope(sub, tasks, records)
    assert len(scoped) == 1


def test_validate_task_scope_keeps_in_scope_paths():
    sub = "deny write for ubuntu on /home/ubuntu/test_folder/test1.txt"
    tasks = [
        {
            "task_id": "t_1",
            "description": "deny owner write on /home/ubuntu/test_folder/test1.txt",
            "is_reversible": True,
            "rollback_description": "restore",
        }
    ]
    scoped = validate_task_scope(sub, tasks)
    assert len(scoped) == 1


def test_validate_task_generation_requires_user_input_raises():
    with pytest.raises(ClarificationNeededError) as exc_info:
        validate_task_generation_response(
            {
                "requires_user_input": True,
                "clarification_question": "Which user?",
                "tasks": [
                    {
                        "task_id": "t_1",
                        "description": "x",
                        "is_reversible": True,
                        "rollback_description": None,
                    }
                ],
                "reasoning": "unclear",
            }
        )
    assert exc_info.value.question == "Which user?"


def test_validate_task_generation_accepts_empty_tasks():
    out = validate_task_generation_response(
        {
            "requires_user_input": False,
            "clarification_question": None,
            "tasks": [],
            "reasoning": "already satisfied",
        }
    )
    assert out["tasks"] == []


def test_validate_task_generation_rejects_invalid_tasks_type():
    with pytest.raises(LLMParseError):
        validate_task_generation_response(
            {
                "requires_user_input": False,
                "tasks": "not a list",
                "reasoning": "x",
            }
        )


def test_validate_task_generation_requires_user_input_with_empty_tasks():
    with pytest.raises(ClarificationNeededError) as exc_info:
        validate_task_generation_response(
            {
                "requires_user_input": True,
                "clarification_question": "Which path?",
                "tasks": [],
                "reasoning": "unclear",
            }
        )
    assert exc_info.value.question == "Which path?"


def test_validate_clarification_response_no_action_sentinel_still_checks_paths():
    out = validate_clarification_response(
        {
            "is_clear": True,
            "clarification_question": None,
            "understood_intent": "Do nothing",
            "missing_dimensions": [],
            "resolved_dimensions": {
                "who": "everyone",
                "what": "deny write",
                "where": "test1.txt",
            },
        },
        raw_intent="Deny write access on file test1.txt",
        conversation=[{"role": "user", "content": "to everyone"}],
    )
    assert out["is_clear"] is False
    assert "where" in out["missing_dimensions"]


def test_validate_tool_mappings_requires_user_input_raises():
    with pytest.raises(ClarificationNeededError):
        validate_tool_mappings(
            {
                "requires_user_input": True,
                "clarification_question": "Which path?",
                "tool_mappings": [],
                "unmappable_tasks": [],
            }
        )


def test_correct_owner_setfacl_to_chmod_acl_changes():
    mapping = {
        "task_id": "si_1_t_1",
        "tool_id": "setfacl",
        "arguments": {
            "path": "/home/ubuntu/test_folder/test1.txt",
            "acl_changes": [
                {
                    "subject_type": "user",
                    "subject": "ubuntu",
                    "permission": "write",
                    "action": "deny",
                }
            ],
        },
        "rollback_tool_id": "setfacl",
        "rollback_arguments": {"path": "/home/ubuntu/test_folder/test1.txt"},
        "reasoning": "wrong tool",
    }
    records = [
        {
            "path": "/home/ubuntu/test_folder/test1.txt",
            "exists": True,
            "owner": "ubuntu",
            "group": "ubuntu",
            "mode": "664",
        }
    ]
    result = correct_owner_setfacl_to_chmod(mapping, records)
    assert len(result) == 1
    mapping = result[0]
    assert mapping["tool_id"] == "chmod"
    assert mapping["arguments"]["permission_changes"] == [
        {"who": "owner", "permission": "write", "action": "deny"}
    ]
    assert mapping["rollback_tool_id"] == "chmod"
    assert mapping["rollback_arguments"]["mode"] == "664"


def test_correct_owner_setfacl_to_chmod_skips_mask_only():
    mapping = {
        "task_id": "si_1_t_1",
        "tool_id": "setfacl",
        "arguments": {
            "path": "/home/ubuntu/test_folder/test1.txt",
            "acl_changes": [
                {
                    "subject_type": "mask",
                    "subject": "",
                    "permission": "write",
                    "action": "deny",
                }
            ],
        },
        "rollback_tool_id": "setfacl",
        "rollback_arguments": {"path": "/home/ubuntu/test_folder/test1.txt"},
    }
    records = [
        {
            "path": "/home/ubuntu/test_folder/test1.txt",
            "exists": True,
            "owner": "ubuntu",
            "group": "ubuntu",
            "mode": "664",
        }
    ]
    result = correct_owner_setfacl_to_chmod(mapping, records)
    assert len(result) == 1
    assert result[0]["tool_id"] == "setfacl"


def test_correct_owner_setfacl_splits_mixed_owner_and_bob():
    mapping = {
        "task_id": "si_1_t_1",
        "tool_id": "setfacl",
        "arguments": {
            "path": "/home/ubuntu/test_folder/test1.txt",
            "acl_changes": [
                {
                    "subject_type": "user",
                    "subject": "ubuntu",
                    "permission": "write",
                    "action": "deny",
                },
                {
                    "subject_type": "user",
                    "subject": "bob",
                    "permission": "write",
                    "action": "deny",
                },
            ],
        },
        "rollback_tool_id": "setfacl",
        "rollback_arguments": {"path": "/home/ubuntu/test_folder/test1.txt"},
    }
    records = [
        {
            "path": "/home/ubuntu/test_folder/test1.txt",
            "exists": True,
            "owner": "ubuntu",
            "group": "ubuntu",
            "mode": "664",
        }
    ]
    result = correct_owner_setfacl_to_chmod(mapping, records)
    assert len(result) == 2
    chmod_map = next(m for m in result if m["tool_id"] == "chmod")
    setfacl_map = next(m for m in result if m["tool_id"] == "setfacl")
    assert chmod_map["arguments"]["permission_changes"] == [
        {"who": "owner", "permission": "write", "action": "deny"}
    ]
    assert setfacl_map["arguments"]["acl_changes"] == [
        {
            "subject_type": "user",
            "subject": "bob",
            "permission": "write",
            "action": "deny",
        }
    ]
    assert setfacl_map["depends_on"] == ["si_1_t_1"]


def test_correct_owner_setfacl_owning_group_to_chmod():
    mapping = {
        "task_id": "si_1_t_1",
        "tool_id": "setfacl",
        "arguments": {
            "path": "/home/ubuntu/test_folder/test1.txt",
            "acl_changes": [
                {
                    "subject_type": "group",
                    "subject": "ubuntu",
                    "permission": "write",
                    "action": "deny",
                }
            ],
        },
        "rollback_tool_id": "setfacl",
        "rollback_arguments": {"path": "/home/ubuntu/test_folder/test1.txt"},
    }
    records = [
        {
            "path": "/home/ubuntu/test_folder/test1.txt",
            "exists": True,
            "owner": "root",
            "group": "ubuntu",
            "mode": "664",
        }
    ]
    result = correct_owner_setfacl_to_chmod(mapping, records)
    assert len(result) == 1
    assert result[0]["tool_id"] == "chmod"
    assert result[0]["arguments"]["permission_changes"] == [
        {"who": "group", "permission": "write", "action": "deny"}
    ]


def test_assign_tasks_by_sub_intent_partitions_children():
    data = {
        "associated_tasks": [{"task_id": "wrong", "tool": "setfacl"}],
        "sub_intents": [
            {"metadata": {}, "associated_tasks": []},
            {"metadata": {}, "associated_tasks": []},
        ],
    }
    pipeline_tasks = [
        {"task_id": "si_1_t_1", "sub_intent_id": "si_1"},
        {"task_id": "si_2_t_1", "sub_intent_id": "si_2"},
    ]
    mappings = [
        {
            "task_id": "si_1_t_1",
            "tool_id": "chmod",
            "arguments": {"path": "/a/test1.txt", "mode": "464"},
        },
        {
            "task_id": "si_2_t_1",
            "tool_id": "setfacl",
            "arguments": {"path": "/a/test2.txt", "acl_spec": "u:testuser:---"},
        },
    ]
    sub_intents = [
        {"id": "si_1", "description": "deny ubuntu write on /a/test1.txt"},
        {"id": "si_2", "description": "deny testuser read on /a/test2.txt"},
    ]
    _assign_tasks_by_sub_intent(data, pipeline_tasks, mappings, sub_intents)
    assert data["associated_tasks"] == []
    assert len(data["sub_intents"][0]["associated_tasks"]) == 1
    assert data["sub_intents"][0]["associated_tasks"][0]["tool"] == "chmod"
    assert len(data["sub_intents"][1]["associated_tasks"]) == 1
    assert data["sub_intents"][1]["associated_tasks"][0]["tool"] == "setfacl"
    assert data["sub_intents"][0]["metadata"]["sub_intent_id"] == "si_1"


def test_should_flatten_atomic():
    assert _should_flatten_atomic(False, [{"id": "si_1", "description": "x"}])
    assert not _should_flatten_atomic(True, [{"id": "si_1", "description": "x"}])
    assert not _should_flatten_atomic(
        False,
        [
            {"id": "si_1", "description": "a"},
            {"id": "si_2", "description": "b"},
        ],
    )


def test_flatten_atomic_irm_hoists_nested_tasks():
    data = {
        "action": "deny",
        "scope": [],
        "conditions": {"combiner": "AND", "rules": []},
        "associated_tasks": [],
        "metadata": {},
        "sub_intents": [
            {
                "action": "deny",
                "scope": [{"type": "path", "value": "/a/file.txt"}],
                "conditions": {"combiner": "AND", "rules": []},
                "associated_tasks": [
                    {
                        "task_id": "si_1_t_1",
                        "tool": "setfacl",
                        "arguments": ["/a/file.txt", "g:devs:---", "False"],
                        "task_type": "primary",
                    }
                ],
            }
        ],
    }
    _flatten_atomic_irm(data, planning_sub_intent_id="si_1")
    assert data["sub_intents"] == []
    assert len(data["associated_tasks"]) == 1
    assert data["associated_tasks"][0]["task_id"] == "si_1_t_1"
    assert data["scope"] == [{"type": "path", "value": "/a/file.txt"}]
    assert data["metadata"]["sub_intent_id"] == "si_1"


def test_flatten_atomic_irm_dedupes_task_ids():
    task = {
        "task_id": "si_1_t_1",
        "tool": "chmod",
        "arguments": ["/a/file.txt", "644"],
        "task_type": "primary",
    }
    data = {
        "associated_tasks": [dict(task)],
        "sub_intents": [{"associated_tasks": [dict(task)]}],
        "metadata": {},
    }
    _flatten_atomic_irm(data, planning_sub_intent_id="si_1")
    assert len(data["associated_tasks"]) == 1


def test_flatten_atomic_irm_merges_child_scope_and_conditions():
    data = {
        "action": "",
        "scope": [],
        "conditions": {"combiner": "AND", "rules": []},
        "associated_tasks": [],
        "metadata": {},
        "sub_intents": [
            {
                "action": "deny",
                "scope": [{"type": "group", "value": "devs"}],
                "conditions": {
                    "combiner": "AND",
                    "rules": [
                        {"field": "x", "operator": "eq", "value": "y"},
                    ],
                },
                "associated_tasks": [
                    {
                        "task_id": "si_1_t_1",
                        "tool": "setfacl",
                        "arguments": [],
                        "task_type": "primary",
                    }
                ],
            }
        ],
    }
    _flatten_atomic_irm(data, planning_sub_intent_id="si_1")
    assert data["action"] == "deny"
    assert data["scope"] == [{"type": "group", "value": "devs"}]
    assert len(data["conditions"]["rules"]) == 1


@pytest.mark.asyncio
async def test_generate_irm_flattens_when_atomic(mock_llm, mock_logger, mock_registry):
    nested_irm = {
        "intent_id": "will-be-overwritten",
        "intent_status": "provisioning",
        "action": "allow",
        "scope": [{"type": "path", "value": "/srv/reports"}],
        "conditions": {"combiner": "AND", "rules": []},
        "owner": "user_1",
        "parent_id": None,
        "depends_on": [],
        "sub_intents": [
            {
                "intent_status": "provisioning",
                "action": "allow",
                "scope": [{"type": "path", "value": "/srv/reports"}],
                "conditions": {"combiner": "AND", "rules": []},
                "owner": "user_1",
                "metadata": {"raw_intent_in_NL": "nested", "version": "1.0", "timestamp": "2026-01-01T00:00:00+00:00"},
                "associated_tasks": [],
                "sub_intents": [],
            }
        ],
        "metadata": {
            "raw_intent_in_NL": "allow read",
            "version": "1.0",
            "timestamp": "2026-01-01T00:00:00+00:00",
        },
        "associated_tasks": [],
        "reasoning_id": None,
    }
    mock_llm.responses.append(json.dumps(nested_irm))
    proc = _processor(mock_llm, mock_registry, mock_logger)
    mappings = [
        {
            "task_id": "si_1_t_1",
            "tool_id": "chmod",
            "arguments": {"path": "/srv/reports", "mode": "755"},
        }
    ]
    irm = await proc.generate_irm(
        "allow user alice to read /srv/reports",
        [{"id": "si_1", "description": "allow read on /srv/reports"}],
        mappings,
        "user_1",
        "fixed-intent-id",
        pipeline_tasks=[
            {"task_id": "si_1_t_1", "sub_intent_id": "si_1", "reasoning_id": "plan-rid"}
        ],
        needs_decomposition=False,
    )
    assert irm.sub_intents == []
    assert len(irm.associated_tasks) == 1
    assert irm.associated_tasks[0].task_id == "si_1_t_1"


@pytest.mark.asyncio
async def test_reconcile_revised_irm_flattens_when_session_flag_false(
    mock_llm, mock_logger, mock_registry, tmp_path
):
    from django.test import override_settings

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    target = sandbox / "data.txt"
    target.write_text("x", encoding="utf-8")
    test_path = str(target)

    nested = {
        "intent_id": "rev-intent",
        "intent_status": "provisioning",
        "action": "allow",
        "scope": [{"type": "path", "value": test_path}],
        "conditions": {"combiner": "AND", "rules": []},
        "owner": "user_1",
        "parent_id": None,
        "depends_on": [],
        "sub_intents": [
            {
                "action": "allow",
                "scope": [{"type": "path", "value": test_path}],
                "conditions": {"combiner": "AND", "rules": []},
                "metadata": {
                    "raw_intent_in_NL": "nested revised",
                    "version": "1.0",
                    "timestamp": "2026-01-01T00:00:00+00:00",
                },
                "associated_tasks": [
                    {
                        "task_id": "si_1_t_1",
                        "tool": "chmod",
                        "arguments": [test_path, "755"],
                        "task_type": "primary",
                    }
                ],
                "sub_intents": [],
            }
        ],
        "metadata": {
            "raw_intent_in_NL": "allow read",
            "version": "1.0",
            "timestamp": "2026-01-01T00:00:00+00:00",
        },
        "associated_tasks": [],
    }
    mock_llm.responses.append(json.dumps(nested))
    mock_llm.responses.append(
        json.dumps(
            {
                "tool_mappings": [
                    {
                        "task_id": "si_1_t_1",
                        "tool_id": "chmod",
                        "arguments": {"path": test_path, "mode": "755"},
                        "rollback_tool_id": "chmod",
                        "rollback_arguments": {"path": test_path, "mode": "644"},
                        "reasoning": "map",
                    }
                ],
                "unmappable_tasks": [],
            }
        )
    )
    proc = _processor(mock_llm, mock_registry, mock_logger)
    flat_current = json.loads(_valid_irm_json(path=test_path))
    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=[str(sandbox)]):
        with patch("llm.output_parser.get_registry", return_value=mock_registry):
            irm = await proc.revise_irm(
                flat_current,
                "keep same intent",
                revision_count=0,
                intent_id="rev-intent",
                planning_intent=f"allow read on {test_path}",
                needs_decomposition=False,
            )
    assert irm.sub_intents == []
    primary = [t for t in irm.associated_tasks if t.task_type.value == "primary"]
    assert len(primary) == 1
    assert primary[0].task_id == "si_1_t_1"


def test_serialize_sub_intents_for_audit_includes_flat_root():
    irm = IRM(
        intent_id="flat-intent",
        intent_status=IntentStatus.provisioning,
        action=IntentAction.allow,
        scope=[],
        owner="user_1",
        metadata=IRMMetadata(raw_intent_in_NL="allow read"),
        associated_tasks=[
            AssociatedTask(
                task_id="si_1_t_1",
                tool="chmod",
                arguments=["/srv/data", "755"],
                task_type=TaskType.primary,
            )
        ],
    )
    rows = serialize_sub_intents_for_audit(irm)
    assert len(rows) == 1
    assert rows[0]["intent_id"] == "flat-intent"
    assert rows[0]["planning_sub_intent_id"] == "si_1"
    assert rows[0]["primary_task_count"] == 1


@pytest.mark.asyncio
async def test_generate_tasks_accepts_empty_when_paths_exist(
    mock_llm, mock_logger, mock_registry, tmp_path
):
    from django.test import override_settings

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    target = sandbox / "file.txt"
    target.write_text("x", encoding="utf-8")
    test_path = str(target)

    mock_llm.responses.append(
        json.dumps(
            {
                "requires_user_input": False,
                "clarification_question": None,
                "tasks": [],
                "reasoning": "already satisfied via group membership",
            }
        )
    )
    proc = _processor(mock_llm, mock_registry, mock_logger)
    sub_intents = [
        {
            "id": "si_1",
            "description": f"grant read to alice on {test_path}",
        }
    ]
    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=str(sandbox)):
        tasks, _ = await proc.generate_tasks(sub_intents, "intent-x")
    assert tasks == []


@pytest.mark.asyncio
async def test_generate_tasks_rejects_empty_for_relative_only_intent(
    mock_llm, mock_logger, mock_registry
):
    mock_llm.responses.append(
        json.dumps(
            {
                "requires_user_input": False,
                "clarification_question": None,
                "tasks": [],
                "reasoning": "nothing to do",
            }
        )
    )
    proc = _processor(mock_llm, mock_registry, mock_logger)
    sub_intents = [
        {
            "id": "si_1",
            "description": "Deny write access on file test1.txt",
        }
    ]
    with pytest.raises(ClarificationNeededError):
        await proc.generate_tasks(sub_intents, "intent-x")


@pytest.mark.asyncio
async def test_clarify_intent_includes_metadata_in_prompt(
    mock_llm, mock_logger, mock_registry, tmp_path
):
    from django.test import override_settings

    import llm.prompts as prompts_module

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    target = sandbox / "file.txt"
    target.write_text("x", encoding="utf-8")
    test_path = str(target)

    mock_llm.responses.append(
        json.dumps(
            {
                "is_clear": True,
                "clarification_question": None,
                "understood_intent": f"grant read to alice on {test_path}",
                "missing_dimensions": [],
                "resolved_dimensions": {
                    "who": "alice",
                    "what": "grant read",
                    "where": test_path,
                },
            }
        )
    )
    proc = _processor(mock_llm, mock_registry, mock_logger)
    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=str(sandbox)):
        with patch(
            "modules.intent_processing.build_clarification_prompt",
            wraps=prompts_module.build_clarification_prompt,
        ) as build_prompt:
            await proc.clarify_intent(
                "grant read to alice",
                [],
                round_number=1,
                resolved_dimensions={
                    "who": "alice",
                    "what": "grant read",
                    "where": test_path,
                },
            )
    kwargs = build_prompt.call_args.kwargs
    assert kwargs.get("path_metadata", "").strip()
    assert "Path metadata" in kwargs["path_metadata"]


def test_build_clarification_prompt_merges_eval_into_last_user():
    history = [
        {"role": "assistant", "content": "Which path?"},
        {"role": "user", "content": "/tmp/foo"},
    ]
    messages = prompts_module.build_clarification_prompt("grant read", history)
    roles = [m["role"] for m in messages]
    assert roles == ["system", "assistant", "user"]
    for i in range(len(roles) - 1):
        assert not (roles[i] == "user" and roles[i + 1] == "user")
    assert "--- SYSTEM EVALUATION INSTRUCTIONS ---" in messages[-1]["content"]
    assert "/tmp/foo" in messages[-1]["content"]
    assert 'Original Intent: "grant read"' in messages[-1]["content"]


def test_build_clarification_prompt_appends_eval_when_no_user_tail():
    empty_messages = prompts_module.build_clarification_prompt("grant read", [])
    assert [m["role"] for m in empty_messages] == ["system", "user"]
    assert "Evaluate whether this filesystem security intent" in empty_messages[-1]["content"]

    assistant_tail = prompts_module.build_clarification_prompt(
        "grant read",
        [{"role": "assistant", "content": "Which path?"}],
    )
    assert [m["role"] for m in assistant_tail] == ["system", "assistant", "user"]
    assert assistant_tail[-1]["content"].startswith("Evaluate whether")


def test_build_clarification_prompt_does_not_mutate_history():
    history = [{"role": "user", "content": "to everyone"}]
    original_content = history[0]["content"]
    prompts_module.build_clarification_prompt("deny write on test1.txt", history)
    assert history[0]["content"] == original_content


@pytest.mark.asyncio
async def test_clarify_intent_preserves_resolved_dimensions_on_llm_null(
    mock_llm, mock_logger, mock_registry, tmp_path
):
    from django.test import override_settings

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    target = sandbox / "file.txt"
    target.write_text("x", encoding="utf-8")
    test_path = str(target)

    mock_llm.responses.append(
        json.dumps(
            {
                "is_clear": False,
                "clarification_question": "Which permission level?",
                "understood_intent": None,
                "missing_dimensions": ["who", "what"],
                "resolved_dimensions": {
                    "who": None,
                    "what": None,
                    "where": test_path,
                },
            }
        )
    )
    proc = _processor(mock_llm, mock_registry, mock_logger)
    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=str(sandbox)):
        result = await proc.clarify_intent(
            "grant read to alice",
            [{"role": "user", "content": test_path}],
            round_number=2,
            resolved_dimensions={
                "who": "alice",
                "what": "grant read",
                "where": None,
            },
        )
    assert result["resolved_dimensions"]["who"] == "alice"
    assert result["resolved_dimensions"]["what"] == "grant read"
    assert result["resolved_dimensions"]["where"] == test_path
    assert "who" not in result["missing_dimensions"]


@pytest.mark.asyncio
async def test_generate_tasks_rejects_out_of_scope(mock_llm, mock_logger, mock_registry):
    mock_llm.responses.append(
        json.dumps(
            {
                "tasks": [
                    {
                        "task_id": "t_1",
                        "description": (
                            "deny read for testuser on "
                            "/home/ubuntu/test_folder/test2.txt"
                        ),
                        "is_reversible": True,
                        "rollback_description": "restore",
                    }
                ],
                "reasoning": "hallucinated",
            }
        )
    )
    proc = _processor(mock_llm, mock_registry, mock_logger)
    sub_intents = [
        {
            "id": "si_1",
            "description": (
                "deny write for ubuntu on /home/ubuntu/test_folder/test1.txt"
            ),
        }
    ]
    with pytest.raises(ClarificationNeededError):
        await proc.generate_tasks(sub_intents, "intent-x")
