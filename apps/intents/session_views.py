"""
Session-scoped intent orchestration for the HTML UI.

Routes workflow through IntentProcessingModule, TaskDeploymentModule, and
UserInteractionModule. Session state is ephemeral; durable data via LoggerRetriever.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import threading
import time
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable
from typing import Any, Iterator
from uuid import uuid4

from django.http import JsonResponse
from django.conf import settings
from django.core.exceptions import RequestDataTooBig

from datetime import datetime, timezone

from apps.core import container
from llm.debug_ndjson import dbg
from models.irm import IRM
from models.serialization import (
    serialize_execution_log,
    serialize_intent_for_api,
    serialize_interaction_log,
    serialize_reasoning_log,
    serialize_sub_intents_for_audit,
)
from helpers.exceptions import (
    ClarificationLimitError,
    ClarificationNeededError,
    LLMParseError,
    LLMSchemaError,
    LLMAPIError,
    LLMJSONError,
    RevisionLimitError,
    SecurityError,
    UnmappableTaskError,
)
from helpers.intent.readiness import readiness_candidate_text
from tools.path_metadata import authorized_paths_from_records, collect_path_metadata
from modules.intent_processing import (
    collect_paths_from_irm_dict,
    get_intent_processor,
)
from modules.logger_retriever import get_logger_retriever
from helpers.intent.satisfaction import infer_display_action, infer_display_scope
from modules.task_deployment import (
    execution_plan_digest,
    get_task_deployer,
    validate_execution_plan,
)
from modules.user_interaction import get_user_interaction

logger = logging.getLogger(__name__)


def _json_error(message: str, status: int, **extra: Any) -> JsonResponse:
    payload: dict[str, Any] = {"error": message}
    payload.update(extra)
    return JsonResponse(payload, status=status)


def _handle_intent_exception(exc: BaseException) -> JsonResponse | None:
    if isinstance(exc, ClarificationNeededError):
        return JsonResponse(
            {
                "requires_clarification": True,
                "clarification_question": exc.question,
            },
            status=200,
        )
    if isinstance(
        exc,
        (ClarificationLimitError, RevisionLimitError, SecurityError),
    ):
        return _json_error(str(exc), 400)
    if isinstance(exc, UnmappableTaskError):
        payload: dict[str, Any] = {
            "error": str(exc),
            "unmappable_tasks": exc.unmappable_tasks,
        }
        intent_id = getattr(exc, "intent_id", None)
        if intent_id:
            payload["intent_id"] = intent_id
        return JsonResponse(payload, status=422)
    if isinstance(exc, LLMParseError):
        logger.exception(
            "LLMParseError",
            extra={"raw_output_preview": (exc.raw_output or "")[:2000]},
        )
        return _json_error("Failed to parse LLM output", 500)
    if isinstance(exc, LLMSchemaError):
        logger.error("LLMSchemaError: %s", exc)
        try:
            return JsonResponse(
                {
                    "error": "IRM schema validation failed",
                    "errors": exc.errors,
                },
                status=500,
            )
        except TypeError:
            return _json_error("IRM schema validation failed", 500)
    if isinstance(exc, (LLMAPIError, LLMJSONError)):
        logger.exception("LLM API error: %s", exc)
        return _json_error("LLM service unavailable", 503)
    return None


def _require_post_json(request) -> tuple[dict[str, Any] | None, JsonResponse | None]:
    if request.method != "POST":
        return None, _json_error("Method not allowed", 405)
    try:
        body = request.body
    except RequestDataTooBig:
        return None, _json_error("Request body too large", 413)
    if len(body) > int(settings.MAX_JSON_BODY_BYTES):
        return None, _json_error("Request body too large", 413)
    try:
        data = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None, _json_error("Invalid JSON body", 400)
    if not isinstance(data, dict):
        return None, _json_error("JSON body must be an object", 400)
    return data, None


_session_async_locks: dict[str, asyncio.Lock] = {}
_background_tasks: set[asyncio.Task[Any]] = set()
_session_background_tasks: dict[str, set[asyncio.Task[Any]]] = defaultdict(set)
_pipeline_capacity_lock = threading.Lock()
_active_pipeline_count = 0
_rate_limit_lock = threading.Lock()
_rate_limit_events: dict[tuple[str, str], deque[float]] = defaultdict(deque)


def _cleanup_expired_runtime() -> None:
    for expired_id in container.cleanup_expired_sessions():
        _session_async_locks.pop(expired_id, None)
        for task in _session_background_tasks.pop(expired_id, set()):
            task.cancel()


def _client_key(request) -> str:
    return str(request.META.get("REMOTE_ADDR") or "unknown")


def _rate_limit_response(request, category: str, limit: int) -> JsonResponse | None:
    now = time.monotonic()
    key = (_client_key(request), category)
    with _rate_limit_lock:
        events = _rate_limit_events[key]
        while events and now - events[0] >= 60:
            events.popleft()
        if len(events) >= limit:
            response = _json_error("Rate limit exceeded", 429)
            response["Retry-After"] = "60"
            return response
        events.append(now)
    return None


def _spawn_background(
    session_id: str, factory: Callable[[], Awaitable[None]]
) -> bool:
    global _active_pipeline_count
    _cleanup_expired_runtime()
    with _pipeline_capacity_lock:
        limit = int(settings.MAX_CONCURRENT_PIPELINES)
        if _active_pipeline_count >= limit:
            return False
        _active_pipeline_count += 1

    async def runner() -> None:
        global _active_pipeline_count
        try:
            await factory()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Unhandled background pipeline error session_id=%s", session_id)
        finally:
            with _pipeline_capacity_lock:
                _active_pipeline_count = max(0, _active_pipeline_count - 1)

    task = asyncio.create_task(runner())
    _background_tasks.add(task)
    _session_background_tasks[session_id].add(task)

    def done(completed: asyncio.Task[Any]) -> None:
        _background_tasks.discard(completed)
        tasks = _session_background_tasks.get(session_id)
        if tasks is not None:
            tasks.discard(completed)
            if not tasks:
                _session_background_tasks.pop(session_id, None)

    task.add_done_callback(done)
    return True


async def cancel_background_tasks() -> None:
    """Cancel and drain in-process pipelines during ASGI shutdown."""
    tasks = list(_background_tasks)
    for task in tasks:
        task.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


def start_runtime_maintenance() -> None:
    if any(task.get_name() == "session-expiry-maintenance" for task in _background_tasks):
        return

    async def maintain() -> None:
        while True:
            await asyncio.sleep(60)
            _cleanup_expired_runtime()

    task = asyncio.create_task(maintain(), name="session-expiry-maintenance")
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)


def _lock_for(session_id: str) -> asyncio.Lock:
    _cleanup_expired_runtime()
    if session_id not in _session_async_locks:
        _session_async_locks[session_id] = asyncio.Lock()
    return _session_async_locks[session_id]


def _clarification_round_number(conversation: list[dict[str, Any]]) -> int:
    return len([m for m in conversation if m.get("role") == "user"]) + 1


def _iter_irm_dict_nodes(node: dict[str, Any]) -> Iterator[dict[str, Any]]:
    yield node
    for child in node.get("sub_intents") or []:
        if isinstance(child, dict):
            yield from _iter_irm_dict_nodes(child)


def _flatten_primary_tasks(irm: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for n in _iter_irm_dict_nodes(irm):
        for t in n.get("associated_tasks") or []:
            if t.get("task_type", "primary") != "primary":
                continue
            out.append(t)
    return out


def _collect_all_tasks_flat(irm: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for n in _iter_irm_dict_nodes(irm):
        for t in n.get("associated_tasks") or []:
            if isinstance(t, dict):
                out.append(t)
    return out


def _resolve_rollback_dict(
    primary: dict[str, Any], tasks_by_id: dict[str, dict[str, Any]]
) -> tuple[str | None, list[str]]:
    for rb_id in primary.get("rollback_tasks") or []:
        rb = tasks_by_id.get(rb_id)
        if rb and rb.get("task_type") == "rollback":
            tool = rb.get("tool") or rb.get("tool_id")
            args = list(rb.get("arguments") or [])
            return tool, args
    return None, []


def _flatten_primary_tasks_for_display(irm: dict[str, Any]) -> list[dict[str, Any]]:
    tasks_by_id = {t["task_id"]: t for t in _collect_all_tasks_flat(irm) if t.get("task_id")}
    out: list[dict[str, Any]] = []
    for t in _flatten_primary_tasks(irm):
        enriched = dict(t)
        rb_tool, rb_args = _resolve_rollback_dict(t, tasks_by_id)
        enriched["rollback_tool_id"] = rb_tool
        enriched["rollback_arguments"] = rb_args
        out.append(enriched)
    return out


def _irm_has_no_primary_tasks(irm: IRM | dict[str, Any]) -> bool:
    if isinstance(irm, dict):
        return not _flatten_primary_tasks(irm)
    return not any(
        t.task_type.value == "primary" for t in irm.get_all_tasks_flat()
    )


def _build_display_irm(
    *,
    intent_id: str,
    user_id: str,
    original_raw_intent: str,
) -> dict[str, Any]:
    return {
        "intent_id": intent_id,
        "intent_status": "provisioning",
        "action": infer_display_action(original_raw_intent),
        "owner": user_id,
        "scope": infer_display_scope(original_raw_intent),
        "conditions": {"combiner": "AND", "rules": []},
        "parent_id": None,
        "depends_on": [],
        "sub_intents": [],
        "metadata": {
            "raw_intent_in_NL": original_raw_intent,
            "version": "1.0",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
        "associated_tasks": [],
        "reasoning_id": None,
    }


def _complete_without_deployment(
    session_id: str,
    *,
    intent_id: str,
    user_id: str,
    original_raw_intent: str,
    message: str,
    completion_type: str,
    ui: Any,
    level: str = "info",
) -> None:
    ui.send_notification(intent_id, message, level=level)
    report = {
        "completion_type": completion_type,
        "completed_tasks": [],
        "failed_task": None,
        "error": None,
        "message": message,
        "satisfaction_message": message,
    }
    display_irm = _build_display_irm(
        intent_id=intent_id,
        user_id=user_id,
        original_raw_intent=original_raw_intent,
    )
    container.session_update(
        session_id,
        status="complete",
        completion_type=completion_type,
        execution_report=report,
        display_irm=display_irm,
        irm=None,
    )


def _status_payload(s: dict[str, Any]) -> dict[str, Any]:
    d: dict[str, Any] = {
        "status": s["status"],
        "revision_count": s.get("revision_count", 0),
        "intent_id": s.get("intent_id"),
    }
    if s["status"] == "clarifying":
        d["clarification_question"] = str(s.get("clarification_question") or "")
        try:
            rnd = int(s.get("clarification_round") or 1)
        except (TypeError, ValueError):
            rnd = 1
        d["clarification_round"] = max(1, rnd)
        ui = s.get("clarification_understood_intent")
        if ui is None or (isinstance(ui, str) and not ui.strip()):
            d["understood_intent"] = None
        elif isinstance(ui, str):
            d["understood_intent"] = ui.strip()
        else:
            d["understood_intent"] = str(ui).strip() or None
        d["missing_dimensions"] = list(s.get("clarification_missing_dimensions") or [])
        d["resolved_dimensions"] = dict(s.get("clarification_resolved_dimensions") or {})
        d["is_partially_satisfied"] = bool(s.get("is_partially_satisfied"))
        sm = s.get("satisfaction_message")
        d["satisfaction_message"] = str(sm).strip() if sm else None
    if s.get("display_irm") is not None:
        d["display_irm"] = s["display_irm"]
    if s.get("completion_type"):
        d["completion_type"] = s["completion_type"]
    if s.get("irm") is not None:
        d["irm"] = s["irm"]
        irm = s["irm"]
        if isinstance(irm, dict):
            d["irm_primary_tasks"] = _flatten_primary_tasks_for_display(irm)
    if s.get("execution_queue"):
        d["execution_queue"] = s["execution_queue"]
    if s.get("rollback_plan"):
        d["rollback_plan"] = s["rollback_plan"]
    if s.get("execution_report") is not None:
        d["execution_report"] = s["execution_report"]
    if s.get("path_metadata"):
        d["path_metadata"] = s["path_metadata"]
    return d


def _approval_security_state(
    irm: IRM, path_metadata: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[str], str]:
    approved_paths = sorted(authorized_paths_from_records(path_metadata))
    deployer = get_task_deployer()
    validate_execution_plan(
        irm, deployer.registry, authorized_paths=set(approved_paths)
    )
    queue = deployer.get_execution_queue(irm)
    return queue, approved_paths, execution_plan_digest(queue)


def _terminate_session(
    session_id: str,
    message: str,
    *,
    unmappable: list | None = None,
) -> None:
    report: dict[str, Any] = {
        "failed_task": "pipeline",
        "error": message,
        "completed_tasks": [],
    }
    if unmappable is not None:
        report["unmappable_tasks"] = unmappable
    container.session_update(
        session_id,
        status="failed",
        execution_report=report,
    )


def _fail_session(
    session_id: str,
    message: str,
    *,
    intent_id: str | None = None,
    unmappable: list | None = None,
    uim_already_notified: bool = False,
) -> None:
    if intent_id and not uim_already_notified:
        get_user_interaction().send_notification(
            intent_id, message, level="error"
        )
    _terminate_session(session_id, message, unmappable=unmappable)


async def _run_clarify_then_process(session_id: str) -> None:
    dbg("C", "session_views.py", "pipeline_enter", {"session_id": session_id})
    processor = get_intent_processor()
    ui = get_user_interaction()
    async with _lock_for(session_id):
        s = container.session_get(session_id)
        if not s or s.get("status") != "processing":
            return
        raw = s["raw_intent"]
        user_id = s["user_id"]
        intent_id = s["intent_id"]
        conversation = list(s.get("conversation") or [])
        round_number = _clarification_round_number(conversation)
        resolved_dimensions = dict(s.get("clarification_resolved_dimensions") or {})
        missing_dimensions = list(s.get("clarification_missing_dimensions") or [])
        partial_satisfaction_prompted = bool(s.get("partial_satisfaction_prompted"))
        original_raw_intent = str(s.get("original_raw_intent") or raw)

    try:
        clarify_result = await processor.clarify_intent(
            raw,
            conversation,
            round_number,
            resolved_dimensions=resolved_dimensions,
            missing_dimensions=missing_dimensions,
            partial_satisfaction_prompted=partial_satisfaction_prompted,
        )
    except Exception as exc:
        logger.exception("clarify_intent session_id=%s", session_id)
        resp = _handle_intent_exception(exc)
        msg = str(exc)
        extra: dict[str, Any] = {}
        if resp is not None:
            try:
                payload = json.loads(resp.content.decode())
                msg = payload.get("error", msg)
                if "unmappable_tasks" in payload:
                    extra["unmappable"] = payload["unmappable_tasks"]
            except (json.JSONDecodeError, TypeError, ValueError):
                pass
        async with _lock_for(session_id):
            _fail_session(
                session_id,
                msg,
                intent_id=intent_id,
                unmappable=extra.get("unmappable"),
            )
        return

    is_clear = clarify_result["is_clear"]
    question = clarify_result.get("clarification_question")
    conv = clarify_result["conversation"]
    understood = clarify_result.get("understood_intent")
    resolved = clarify_result["resolved_dimensions"]
    missing = clarify_result["missing_dimensions"]
    is_fully_satisfied = clarify_result.get("is_fully_satisfied")
    is_partially_satisfied = clarify_result.get("is_partially_satisfied")
    is_unsatisfiable = clarify_result.get("is_unsatisfiable")
    satisfaction_msg = clarify_result.get("satisfaction_message")

    if is_fully_satisfied:
        msg = satisfaction_msg or "Intent is already fully satisfied. No changes are required."
        if satisfaction_msg and "cancelled by user" in satisfaction_msg.lower():
            completion_type = "user_cancelled"
            notify_level = "info"
        elif is_unsatisfiable:
            completion_type = "unsatisfiable"
            notify_level = "warning"
        else:
            completion_type = "already_satisfied"
            notify_level = "info"
        async with _lock_for(session_id):
            _complete_without_deployment(
                session_id,
                intent_id=intent_id,
                user_id=user_id,
                original_raw_intent=original_raw_intent,
                message=msg,
                completion_type=completion_type,
                ui=ui,
                level=notify_level,
            )
        return

    if not is_clear:
        interaction_id = ui.request_clarification(
            intent_id,
            str(question or ""),
            round_number,
            processor.CLARIFICATION_LIMIT,
        )
        async with _lock_for(session_id):
            s2 = container.session_get(session_id)
            ids = dict((s2 or {}).get("interaction_ids") or {})
            ids["clarification"] = interaction_id
            updates: dict[str, Any] = {
                "status": "clarifying",
                "clarification_question": str(question or ""),
                "conversation": conv,
                "clarification_round": round_number,
                "clarification_understood_intent": understood,
                "clarification_resolved_dimensions": resolved,
                "clarification_missing_dimensions": missing,
                "interaction_ids": ids,
                "is_partially_satisfied": bool(is_partially_satisfied),
                "satisfaction_message": satisfaction_msg,
            }
            if is_partially_satisfied:
                updates["partial_satisfaction_prompted"] = True
                updates["satisfied_requirements_summary"] = satisfaction_msg or ""
            container.session_update(session_id, **updates)
        return

    planning_intent = readiness_candidate_text(understood, raw, conv, resolved)
    async with _lock_for(session_id):
        s_plan = container.session_get(session_id) or {}
        satisfied_summary = str(s_plan.get("satisfied_requirements_summary") or "")
        if is_partially_satisfied and satisfaction_msg:
            satisfied_summary = satisfaction_msg
        container.session_update(
            session_id,
            status="processing",
            conversation=conv,
            resolved_intent=planning_intent,
            planning_intent=planning_intent,
            clarification_question=None,
            clarification_round=round_number,
            clarification_understood_intent=None,
            clarification_resolved_dimensions=resolved,
            clarification_missing_dimensions=[],
            satisfied_requirements_summary=satisfied_summary,
            is_partially_satisfied=bool(is_partially_satisfied),
            satisfaction_message=satisfaction_msg,
        )

    try:
        irm, path_metadata, needs_decomposition = await processor.process_intent(
            planning_intent,
            user_id,
            intent_id=intent_id,
            original_raw_intent=original_raw_intent,
            satisfied_requirements_summary=satisfied_summary or None,
        )
    except ClarificationNeededError as exc:
        logger.info(
            "process_intent needs clarification session_id=%s intent_id=%s",
            session_id,
            intent_id,
        )
        conv = list(container.session_get(session_id).get("conversation") or [])
        round_number = _clarification_round_number(conv)
        interaction_id = ui.request_clarification(
            intent_id,
            exc.question,
            round_number,
            processor.CLARIFICATION_LIMIT,
        )
        async with _lock_for(session_id):
            s2 = container.session_get(session_id)
            ids = dict((s2 or {}).get("interaction_ids") or {})
            ids["clarification"] = interaction_id
            container.session_update(
                session_id,
                status="clarifying",
                clarification_question=exc.question,
                conversation=conv,
                clarification_round=round_number,
                clarification_understood_intent=None,
                clarification_resolved_dimensions=dict(
                    (container.session_get(session_id) or {}).get(
                        "clarification_resolved_dimensions"
                    )
                    or {}
                ),
                clarification_missing_dimensions=list(
                    (container.session_get(session_id) or {}).get(
                        "clarification_missing_dimensions"
                    )
                    or []
                ),
                interaction_ids=ids,
            )
        return
    except UnmappableTaskError as exc:
        logger.warning(
            "process_intent unmappable session_id=%s intent_id=%s",
            session_id,
            intent_id,
        )
        async with _lock_for(session_id):
            _fail_session(
                session_id,
                str(exc),
                intent_id=intent_id,
                unmappable=exc.unmappable_tasks,
                uim_already_notified=True,
            )
        return
    except Exception as exc:
        logger.exception("process_intent session_id=%s", session_id)
        resp = _handle_intent_exception(exc)
        msg = str(exc)
        unmappable = None
        if resp is not None:
            try:
                payload = json.loads(resp.content.decode())
                msg = payload.get("error", msg)
                unmappable = payload.get("unmappable_tasks")
            except (json.JSONDecodeError, TypeError, ValueError):
                pass
        async with _lock_for(session_id):
            _fail_session(
                session_id,
                msg,
                intent_id=intent_id,
                unmappable=unmappable,
            )
        return

    if _irm_has_no_primary_tasks(irm.to_full_dict()):
        msg = (
            satisfied_summary
            or "All requested requirements are already satisfied. No deployment is needed."
        )
        async with _lock_for(session_id):
            _complete_without_deployment(
                session_id,
                intent_id=intent_id,
                user_id=user_id,
                original_raw_intent=original_raw_intent,
                message=msg,
                completion_type="already_satisfied",
                ui=ui,
            )
        return

    irm_dict = irm.to_full_dict()
    try:
        _, approved_paths, approval_digest = _approval_security_state(
            irm, path_metadata
        )
    except Exception as exc:
        logger.exception("IRM security validation failed session_id=%s", session_id)
        async with _lock_for(session_id):
            _fail_session(session_id, str(exc), intent_id=intent_id)
        return
    interaction_id = ui.present_irm_for_approval(intent_id, irm, 0)
    async with _lock_for(session_id):
        s3 = container.session_get(session_id)
        ids = dict((s3 or {}).get("interaction_ids") or {})
        ids["irm_approval"] = interaction_id
        container.session_update(
            session_id,
            status="irm_ready",
            irm=irm_dict,
            intent_id=irm_dict.get("intent_id"),
            revision_count=0,
            interaction_ids=ids,
            path_metadata=path_metadata,
            authorized_paths=approved_paths,
            approval_plan_digest=approval_digest,
            needs_decomposition=needs_decomposition,
        )


async def start_intent(request):
    if request.method != "POST":
        return _json_error("Method not allowed", 405)
    limited = _rate_limit_response(
        request, "start", int(settings.START_RATE_LIMIT_PER_MINUTE)
    )
    if limited is not None:
        return limited
    data, err = _require_post_json(request)
    if err is not None:
        return err
    assert data is not None
    raw_intent = data.get("raw_intent")
    user_id = data.get("user_id")
    if not isinstance(raw_intent, str) or not raw_intent.strip():
        return _json_error("Field 'raw_intent' is required (non-empty string)", 400)
    if not isinstance(user_id, str) or not user_id.strip():
        return _json_error("Field 'user_id' is required (non-empty string)", 400)
    if len(raw_intent) > int(settings.MAX_INTENT_CHARS):
        return _json_error("Field 'raw_intent' is too long", 400)
    if len(user_id) > int(settings.MAX_USER_ID_CHARS):
        return _json_error("Field 'user_id' is too long", 400)

    session_id = str(uuid4())
    intent_id = str(uuid4())
    state: dict[str, Any] = {
        "session_id": session_id,
        "intent_id": intent_id,
        "raw_intent": raw_intent.strip(),
        "original_raw_intent": raw_intent.strip(),
        "user_id": user_id.strip(),
        "status": "processing",
        "conversation": [],
        "clarification_question": None,
        "clarification_understood_intent": None,
        "clarification_resolved_dimensions": {},
        "clarification_missing_dimensions": [],
        "resolved_intent": None,
        "planning_intent": None,
        "satisfied_requirements_summary": None,
        "partial_satisfaction_prompted": False,
        "is_partially_satisfied": False,
        "satisfaction_message": None,
        "completion_type": None,
        "display_irm": None,
        "clarification_round": 0,
        "revision_count": 0,
        "irm": None,
        "execution_queue": [],
        "rollback_plan": [],
        "execution_report": None,
        "path_metadata": [],
        "interaction_ids": {},
        "authorized_paths": [],
        "approval_plan_digest": None,
        "needs_decomposition": None,
    }
    container.session_put(session_id, state)
    if not _spawn_background(
        session_id, lambda: _run_clarify_then_process(session_id)
    ):
        container.session_delete(session_id)
        response = _json_error("Pipeline capacity exhausted", 429)
        response["Retry-After"] = "5"
        return response
    return JsonResponse({"session_id": session_id, "intent_id": intent_id})


async def session_status(request, session_id: str):
    if request.method != "GET":
        return _json_error("Method not allowed", 405)
    s = container.session_get(session_id)
    if not s:
        return _json_error("Session not found", 404)
    return JsonResponse(_status_payload(s))


async def session_clarify(request, session_id: str):
    if request.method != "POST":
        return _json_error("Method not allowed", 405)
    data, err = _require_post_json(request)
    if err is not None:
        return err
    assert data is not None
    user_response = data.get("user_response")
    if not isinstance(user_response, str) or not user_response.strip():
        return _json_error("Field 'user_response' is required (non-empty string)", 400)
    if len(user_response) > int(settings.MAX_INTENT_CHARS):
        return _json_error("Field 'user_response' is too long", 400)

    ui = get_user_interaction()
    async with _lock_for(session_id):
        s = container.session_get(session_id)
        if not s:
            return _json_error("Session not found", 404)
        if s["status"] != "clarifying":
            return _json_error("Not awaiting clarification", 400)
        ids = s.get("interaction_ids") or {}
        clar_id = ids.get("clarification")
        if clar_id:
            ui.record_clarification_response(clar_id, user_response.strip())
        if not _spawn_background(
            session_id, lambda: _run_clarify_then_process(session_id)
        ):
            response = _json_error("Pipeline capacity exhausted", 429)
            response["Retry-After"] = "5"
            return response
        conv = list(s.get("conversation") or [])
        conv.append({"role": "user", "content": user_response.strip()})
        container.session_update(
            session_id,
            conversation=conv,
            status="processing",
            clarification_question=None,
            clarification_understood_intent=None,
        )

    return JsonResponse({"ok": True})


async def _run_revise_irm(session_id: str) -> None:
    processor = get_intent_processor()
    ui = get_user_interaction()
    async with _lock_for(session_id):
        s = container.session_get(session_id)
        if not s or s.get("status") != "revising":
            return
        irm = s.get("irm")
        feedback = s.get("feedback")
        revision_count = int(s.get("revision_count") or 0)
        intent_id = str(irm.get("intent_id") or s.get("intent_id") or "")
        planning_intent = str(s.get("planning_intent") or "")
        satisfied_requirements_summary = str(
            s.get("satisfied_requirements_summary") or ""
        )
        user_id = str(s.get("user_id") or "")
        original_raw_intent = str(s.get("original_raw_intent") or "")
        ids = dict(s.get("interaction_ids") or {})
        raw_needs_decomp = s.get("needs_decomposition")
        needs_decomposition = (
            bool(raw_needs_decomp) if raw_needs_decomp is not None else None
        )

    try:
        new_irm = await processor.revise_irm(
            irm,
            feedback,
            revision_count,
            intent_id,
            planning_intent=planning_intent,
            satisfied_requirements_summary=satisfied_requirements_summary,
            needs_decomposition=needs_decomposition,
        )
    except Exception as exc:
        logger.exception("revise_irm session_id=%s", session_id)
        resp = _handle_intent_exception(exc)
        msg = str(exc)
        unmappable = None
        if resp is not None:
            try:
                payload = json.loads(resp.content.decode())
                msg = payload.get("error", msg)
                unmappable = payload.get("unmappable_tasks")
            except (json.JSONDecodeError, TypeError, ValueError):
                pass
        if unmappable:
            msg = (
                "Could not map revised tasks after your feedback. "
                "Try rephrasing with the target user and permission change. "
                f"Details: {msg}"
            )
        async with _lock_for(session_id):
            _fail_session(
                session_id,
                msg,
                intent_id=intent_id,
                unmappable=unmappable,
            )
        return

    new_dict = new_irm.to_full_dict()
    if _irm_has_no_primary_tasks(new_dict):
        msg = (
            satisfied_requirements_summary
            or "All requested requirements are already satisfied. No deployment is needed."
        )
        async with _lock_for(session_id):
            _complete_without_deployment(
                session_id,
                intent_id=intent_id,
                user_id=user_id,
                original_raw_intent=original_raw_intent,
                message=msg,
                completion_type="already_satisfied",
                ui=ui,
            )
        return

    paths = collect_paths_from_irm_dict(new_dict)
    path_metadata = await asyncio.to_thread(collect_path_metadata, paths)
    try:
        _, approved_paths, approval_digest = _approval_security_state(
            new_irm, path_metadata
        )
    except Exception as exc:
        logger.exception("Revised IRM security validation failed session_id=%s", session_id)
        async with _lock_for(session_id):
            _fail_session(session_id, str(exc), intent_id=intent_id)
        return
    new_interaction = ui.present_irm_for_approval(
        intent_id, new_irm, revision_count + 1
    )
    async with _lock_for(session_id):
        new_ids = dict(ids)
        new_ids["irm_approval"] = new_interaction
        container.session_update(
            session_id,
            status="irm_ready",
            irm=new_dict,
            intent_id=new_dict.get("intent_id"),
            revision_count=revision_count + 1,
            execution_queue=[],
            interaction_ids=new_ids,
            path_metadata=path_metadata,
            authorized_paths=approved_paths,
            approval_plan_digest=approval_digest,
        )


async def session_approve_irm(request, session_id: str):
    if request.method != "POST":
        return _json_error("Method not allowed", 405)
    limited = _rate_limit_response(
        request, "approval", int(settings.APPROVAL_RATE_LIMIT_PER_MINUTE)
    )
    if limited is not None:
        return limited
    data, err = _require_post_json(request)
    if err is not None:
        return err
    assert data is not None
    approved = data.get("approved")
    feedback = data.get("feedback")
    if not isinstance(approved, bool):
        return _json_error("Field 'approved' is required (boolean)", 400)

    ui = get_user_interaction()
    s: dict[str, Any] | None = None
    irm: dict[str, Any] | None = None

    async with _lock_for(session_id):
        s = container.session_get(session_id)
        if not s:
            return _json_error("Session not found", 404)
        if s["status"] != "irm_ready":
            return _json_error("IRM is not ready for approval", 400)
        irm = s.get("irm")
        if not isinstance(irm, dict):
            return _json_error("Missing IRM", 500)

    intent_id = str(irm.get("intent_id") or s.get("intent_id") or "")
    ids = s.get("interaction_ids") or {}
    irm_interaction = ids.get("irm_approval")
    if irm_interaction:
        ui.record_irm_approval(irm_interaction, approved)

    if approved:
        deployer = get_task_deployer()
        irm_obj = IRM.model_validate(irm)
        queue = deployer.get_execution_queue(irm_obj)
        approved_paths = set(s.get("authorized_paths") or [])
        expected_digest = s.get("approval_plan_digest")
        actual_digest = execution_plan_digest(queue)
        if not expected_digest or actual_digest != expected_digest:
            return _json_error("Approved execution plan changed; approval is invalid", 409)
        try:
            validate_execution_plan(
                irm_obj, deployer.registry, authorized_paths=approved_paths
            )
        except SecurityError as exc:
            return _json_error(str(exc), 400)
        queue_interaction = ui.present_execution_queue(intent_id, queue)
        ui.record_execution_queue_response(queue_interaction, True)

        try:
            exec_queue = deployer.prepare_for_execution(
                irm_obj, authorized_paths=approved_paths
            )
        except SecurityError as exc:
            return _json_error(str(exc), 400)
        irm_dict = irm_obj.to_full_dict()
        for t in _flatten_primary_tasks(irm_dict):
            t["task_status"] = "executing"
        async with _lock_for(session_id):
            new_ids = dict(ids)
            new_ids["queue_approval"] = queue_interaction
            container.session_update(
                session_id,
                status="executing",
                irm=irm_dict,
                execution_queue=exec_queue,
                interaction_ids=new_ids,
            )
        if not _spawn_background(
            session_id, lambda: _execute_and_finalize(session_id)
        ):
            container.session_update(session_id, status="irm_ready")
            response = _json_error("Pipeline capacity exhausted", 429)
            response["Retry-After"] = "5"
            return response
        s2 = container.session_get(session_id)
        assert s2 is not None
        return JsonResponse(_status_payload(s2))

    if not isinstance(feedback, str) or not feedback.strip():
        return _json_error(
            "Field 'feedback' is required (non-empty string) when not approved", 400
        )
    if len(feedback) > int(settings.MAX_INTENT_CHARS):
        return _json_error("Field 'feedback' is too long", 400)

    revision_count = int(s.get("revision_count") or 0)
    if irm_interaction:
        ui.record_irm_revision_request(
            intent_id, irm_interaction, feedback.strip(), revision_count
        )

    async with _lock_for(session_id):
        container.session_update(
            session_id,
            status="revising",
            feedback=feedback.strip(),
        )

    if not _spawn_background(session_id, lambda: _run_revise_irm(session_id)):
        container.session_update(session_id, status="irm_ready")
        response = _json_error("Pipeline capacity exhausted", 429)
        response["Retry-After"] = "5"
        return response

    s3 = container.session_get(session_id)
    assert s3 is not None
    return JsonResponse(_status_payload(s3))


async def session_approve_queue(request, session_id: str):
    if request.method != "POST":
        return _json_error("Method not allowed", 405)
    limited = _rate_limit_response(
        request, "approval", int(settings.APPROVAL_RATE_LIMIT_PER_MINUTE)
    )
    if limited is not None:
        return limited
    data, err = _require_post_json(request)
    if err is not None:
        return err
    assert data is not None
    approved = data.get("approved")
    if not isinstance(approved, bool):
        return _json_error("Field 'approved' is required (boolean)", 400)

    ui = get_user_interaction()
    deployer = get_task_deployer()

    async with _lock_for(session_id):
        s = container.session_get(session_id)
        if not s:
            return _json_error("Session not found", 404)
        if s["status"] != "queue_ready":
            return _json_error("Execution queue is not ready for approval", 400)
        ids = s.get("interaction_ids") or {}
        queue_interaction = ids.get("queue_approval")
        if queue_interaction:
            ui.record_execution_queue_response(queue_interaction, approved)

    if not approved:
        intent_id = s.get("intent_id")
        if intent_id:
            ui.send_notification(
                str(intent_id), "Execution cancelled by user.", level="info"
            )
        container.session_update(session_id, status="cancelled")
        return JsonResponse({"ok": True, "status": "cancelled"})

    irm_dict = copy.deepcopy(s.get("irm") or {})
    irm = IRM.model_validate(irm_dict)
    approved_paths = set(s.get("authorized_paths") or [])
    expected_digest = s.get("approval_plan_digest")
    current_queue = deployer.get_execution_queue(irm)
    if not expected_digest or execution_plan_digest(current_queue) != expected_digest:
        return _json_error("Approved execution plan changed; approval is invalid", 409)
    try:
        queue = deployer.prepare_for_execution(
            irm, authorized_paths=approved_paths
        )
    except SecurityError as exc:
        return _json_error(str(exc), 400)
    for t in _flatten_primary_tasks(irm.to_full_dict()):
        t["task_status"] = "executing"
    async with _lock_for(session_id):
        container.session_update(
            session_id,
            status="executing",
            irm=irm.to_full_dict(),
            execution_queue=queue,
        )

    if not _spawn_background(session_id, lambda: _execute_and_finalize(session_id)):
        container.session_update(session_id, status="queue_ready")
        response = _json_error("Pipeline capacity exhausted", 429)
        response["Retry-After"] = "5"
        return response
    return JsonResponse({"ok": True, "status": "executing"})


async def _execute_and_finalize(session_id: str) -> None:
    async with _lock_for(session_id):
        s = container.session_get(session_id)
        if not s or s.get("status") != "executing":
            return
        irm_dict = copy.deepcopy(s.get("irm") or {})
        intent_id = str(s.get("intent_id") or "")
        approved_paths = set(s.get("authorized_paths") or [])
        expected_digest = s.get("approval_plan_digest")

    irm = IRM.model_validate(irm_dict)
    ui = get_user_interaction()
    deployer = get_task_deployer()

    try:
        current_queue = deployer.get_execution_queue(irm)
        if not expected_digest or execution_plan_digest(current_queue) != expected_digest:
            raise SecurityError("Approved execution plan changed before execution")
        result = await deployer.execute_intent(
            irm, authorized_paths=approved_paths
        )
    except Exception as exc:
        logger.exception("execute_intent crashed session_id=%s", session_id)
        report: dict[str, Any] = {
            "completed_tasks": [],
            "failed_task": "execution",
            "error": str(exc),
            "rollback_plan": [],
            "rollback_succeeded": False,
            "requires_manual_intervention": [],
        }
        async with _lock_for(session_id):
            container.session_update(
                session_id,
                status="failed",
                execution_report=report,
            )
        ui.notify_execution_failed(intent_id, "execution", str(exc), False, [])
        return

    if result.get("status") == "pending_rollback":
        rollback_plan = result.get("rollback_plan") or []
        interaction_id = ui.present_rollback_plan(
            intent_id,
            rollback_plan,
            error=str(result.get("error") or "Task execution failed"),
        )
        report: dict[str, Any] = {
            "completed_tasks": result.get("completed_task_ids", []),
            "failed_task": result.get("failed_task"),
            "error": result.get("error"),
            "rollback_plan": rollback_plan,
            "rollback_succeeded": False,
            "requires_manual_intervention": [],
        }
        async with _lock_for(session_id):
            ids = dict(s.get("interaction_ids") or {})
            ids["rollback_approval"] = interaction_id
            container.session_update(
                session_id,
                status="pending_rollback",
                irm=irm.to_full_dict(),
                rollback_plan=rollback_plan,
                execution_report=report,
                interaction_ids=ids,
            )
        return

    success = result.get("status") == "success"
    report = {
        "completion_type": "executed" if success else None,
        "completed_tasks": result.get("completed_task_ids", []),
        "failed_task": result.get("failed_task"),
        "error": result.get("error"),
        "rollback_plan": [],
        "rollback_succeeded": False,
        "requires_manual_intervention": [],
    }
    async with _lock_for(session_id):
        container.session_update(
            session_id,
            status="complete" if success else "failed",
            completion_type="executed" if success else None,
            irm=irm.to_full_dict(),
            execution_report=report,
        )
    if success:
        ui.notify_execution_complete(intent_id, result.get("completed_task_ids", []))
    else:
        ui.notify_execution_failed(
            intent_id,
            str(result.get("failed_task") or "unknown"),
            str(result.get("error") or "Execution failed"),
            False,
            [],
        )


async def session_approve_rollback(request, session_id: str):
    if request.method != "POST":
        return _json_error("Method not allowed", 405)
    limited = _rate_limit_response(
        request, "approval", int(settings.APPROVAL_RATE_LIMIT_PER_MINUTE)
    )
    if limited is not None:
        return limited
    data, err = _require_post_json(request)
    if err is not None:
        return err
    assert data is not None
    approved = data.get("approved")
    if not isinstance(approved, bool):
        return _json_error("Field 'approved' is required (boolean)", 400)

    async with _lock_for(session_id):
        s = container.session_get(session_id)
        if not s:
            return _json_error("Session not found", 404)
        if s["status"] != "pending_rollback":
            return _json_error("Not awaiting rollback approval", 400)
        intent_id = str(s.get("intent_id") or "")
        ids = s.get("interaction_ids") or {}
        rb_interaction = ids.get("rollback_approval")
        rollback_plan = list(s.get("rollback_plan") or [])

    result = await get_task_deployer().confirm_rollback(
        intent_id, rb_interaction or "", approved, rollback_plan
    )

    if result.get("cancelled"):
        container.session_update(session_id, status="failed")
        return JsonResponse({"ok": True, "cancelled": True})

    report = dict(s.get("execution_report") or {})
    report["rollback_succeeded"] = result.get("rollback_succeeded", False)
    status = "failed"
    container.session_update(
        session_id,
        status=status,
        execution_report=report,
    )
    return JsonResponse({"ok": result.get("success", False), "result": result})


async def active_intents(request):
    if request.method != "GET":
        return _json_error("Method not allowed", 405)
    lrm = get_logger_retriever()
    intents = lrm.process_request("session_views", "irm", "list_active", {})
    return JsonResponse(
        [serialize_intent_for_api(i) for i in intents],
        safe=False,
    )


async def execution_logs(request, intent_id: str):
    if request.method != "GET":
        return _json_error("Method not allowed", 405)
    lrm = get_logger_retriever()
    logs = lrm.process_request(
        "session_views",
        "execution_log",
        "list_for_intent",
        {"intent_id": intent_id},
    )
    return JsonResponse(
        [serialize_execution_log(log) for log in logs],
        safe=False,
    )


async def delete_intent_entry(request, intent_id: str):
    if request.method != "DELETE":
        return _json_error("Method not allowed", 405)
    limited = _rate_limit_response(
        request, "approval", int(settings.APPROVAL_RATE_LIMIT_PER_MINUTE)
    )
    if limited is not None:
        return limited
    result = await get_task_deployer().propose_deletion(intent_id)
    if result.get("status") == "error":
        return JsonResponse(
            {"ok": False, "error": result.get("error")},
            status=500,
        )
    if result.get("status") == "deleted":
        return JsonResponse({"ok": True})
    return JsonResponse(
        {
            "ok": True,
            "status": result["status"],
            "interaction_id": result["interaction_id"],
            "deletion_plan": result["deletion_plan"],
        }
    )


async def confirm_delete_intent(request, intent_id: str):
    if request.method != "POST":
        return _json_error("Method not allowed", 405)
    limited = _rate_limit_response(
        request, "approval", int(settings.APPROVAL_RATE_LIMIT_PER_MINUTE)
    )
    if limited is not None:
        return limited
    data, err = _require_post_json(request)
    if err is not None:
        return err
    assert data is not None
    interaction_id = data.get("interaction_id")
    approved = data.get("approved")
    if not isinstance(interaction_id, str) or not interaction_id.strip():
        return _json_error("Field 'interaction_id' is required (string)", 400)
    if not isinstance(approved, bool):
        return _json_error("Field 'approved' is required (boolean)", 400)

    result = await get_task_deployer().confirm_deletion(
        intent_id, interaction_id.strip(), approved
    )
    if result.get("cancelled"):
        return JsonResponse({"ok": True, "cancelled": True})
    if result["success"]:
        return JsonResponse({"ok": True})
    return JsonResponse(
        {"ok": False, "error": result.get("error")},
        status=500,
    )


async def audit_logs(request, intent_id: str):
    if request.method != "GET":
        return _json_error("Method not allowed", 405)
    lrm = get_logger_retriever()

    tree = lrm.process_request(
        "session_views", "irm", "load_tree", {"intent_id": intent_id}
    )
    if tree is None:
        return _json_error("Intent not found", 404)

    reasoning = lrm.process_request(
        "session_views", "reasoning", "list_for_intent", {"intent_id": intent_id}
    )
    interactions = lrm.process_request(
        "session_views", "interaction", "list_for_intent", {"intent_id": intent_id}
    )
    executions = lrm.process_request(
        "session_views", "execution_log", "list_for_intent", {"intent_id": intent_id}
    )

    return JsonResponse({
        "intent": serialize_intent_for_api(tree.to_neo4j_dict()),
        "sub_intents": serialize_sub_intents_for_audit(tree),
        "reasoning": [serialize_reasoning_log(r) for r in (reasoning or [])],
        "interactions": [serialize_interaction_log(i) for i in (interactions or [])],
        "executions": [serialize_execution_log(e) for e in (executions or [])],
        "notes": {"reasoning_retention_days": 90},
    })
