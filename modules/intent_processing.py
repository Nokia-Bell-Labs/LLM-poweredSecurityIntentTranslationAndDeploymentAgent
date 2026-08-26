"""
IntentProcessingModule — all LLM orchestration.

Pipeline:
  raw_intent (NL string)
      ↓ clarify_intent()       — ensure intent is unambiguous
      ↓ decompose_intent()     — split into sub-intents if needed
      ↓ generate_tasks()       — generate tasks + rollback tasks per sub-intent
      ↓ map_tools()            — map each task to a whitelisted tool + arguments
      ↓ generate_irm()         — assemble final IRM object
  → IRM (Pydantic object)

All methods are async. Never import from datastores/ directly — use self.logger.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, Iterator
from uuid import uuid4

from models.irm import IRM
from tools.tool_docs import get_args_order
from models.serialization import (
    format_policies_block,
    format_tool_context_from_docs,
)
from tools.path_metadata import (
    authorized_paths_from_records,
    collect_path_metadata,
    extract_paths,
    format_out_of_sandbox_paths,
    format_path_metadata_block,
    per_file_records_from_metadata,
)
from tools.permission_utils import (
    consolidate_chmod_mappings,
    dedupe_identical_chmod_mappings,
)
from tools.user_metadata import collect_user_metadata, format_user_metadata_block
from helpers.intent.readiness import (
    can_accept_empty_tasks,
    consolidate_intent_text,
    missing_dimensions_from_resolved,
    readiness_candidate_text,
)
from helpers.intent.satisfaction import assess_satisfaction
from helpers.exceptions import (
    ClarificationLimitError,
    ClarificationNeededError,
    RevisionLimitError,
    SecurityError,
    UnmappableTaskError,
)
from llm.base import LLMClient
from llm.output_parser import (
    correct_owner_setfacl_to_chmod,
    filter_tasks_for_satisfied_requirements,
    parse_json_response,
    resolve_mapping_arguments,
    resolve_tool_arguments,
    sanitize_arguments,
    validate_clarification_response,
    validate_decomposition_response,
    validate_decomposition_scope,
    validate_irm_structure,
    validate_task_generation_response,
    validate_task_scope,
    validate_mapping_paths,
    validate_tool_arguments,
    validate_tool_mappings,
    _coerce_requires_user_input,
)
from llm.prompts import (
    build_clarification_prompt,
    build_decomposition_prompt,
    build_irm_generation_prompt,
    build_irm_revision_prompt,
    build_task_generation_prompt,
    build_tool_mapping_prompt,
    _revision_context_block,
)

logger = logging.getLogger(__name__)

_SUB_INTENT_ID_FROM_TASK_RE = re.compile(r"^(.+)_t_\d+$")


def _iter_irm_dict_nodes(node: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Depth-first preorder over IRM-shaped dict nodes."""
    yield node
    for child in node.get("sub_intents") or []:
        if isinstance(child, dict):
            yield from _iter_irm_dict_nodes(child)


def _infer_sub_intent_id_from_task_id(task_id: str) -> str | None:
    match = _SUB_INTENT_ID_FROM_TASK_RE.match(task_id)
    if match:
        return match.group(1)
    return None


def _sub_intent_description_from_node(node: dict[str, Any]) -> str:
    meta = node.get("metadata")
    if isinstance(meta, dict):
        nl = meta.get("raw_intent_in_NL")
        if isinstance(nl, str) and nl.strip():
            return nl.strip()
    action = str(node.get("action") or "").strip()
    scopes: list[str] = []
    for scope in node.get("scope") or []:
        if isinstance(scope, dict):
            value = str(scope.get("value") or "").strip()
            if value:
                scopes.append(value)
    parts = [part for part in (action, " ".join(scopes)) if part]
    return " ".join(parts).strip() or "root intent"


def _format_arg_fragment(value: Any) -> str:
    if isinstance(value, (dict, list)):
        return json.dumps(value, separators=(",", ":"))
    return str(value)


def _task_description_from_associated(
    at: dict[str, Any],
    *,
    node_nl: str = "",
) -> str:
    parts: list[str] = []
    if node_nl.strip():
        parts.append(node_nl.strip())
    tool = str(at.get("tool") or at.get("tool_id") or "").strip()
    args = at.get("arguments")
    if isinstance(args, list):
        arg_str = " ".join(str(value) for value in args)
    elif isinstance(args, dict):
        arg_str = " ".join(
            f"{key}={_format_arg_fragment(value)}"
            for key, value in sorted(args.items())
        )
    else:
        arg_str = ""
    if tool:
        parts.append(f"{tool} {arg_str}".strip())
    elif arg_str:
        parts.append(arg_str)
    return " ".join(parts).strip()


def _derive_revised_planning_nl(data: dict[str, Any], fallback: str = "") -> str:
    meta = data.get("metadata")
    if isinstance(meta, dict):
        nl = meta.get("raw_intent_in_NL")
        if isinstance(nl, str) and nl.strip():
            return nl.strip()
    children = data.get("sub_intents") or []
    if isinstance(children, list):
        for child in children:
            if not isinstance(child, dict):
                continue
            child_meta = child.get("metadata")
            if isinstance(child_meta, dict):
                nl = child_meta.get("raw_intent_in_NL")
                if isinstance(nl, str) and nl.strip():
                    return nl.strip()
    return fallback.strip()


def _node_sub_intent_id(
    node: dict[str, Any],
    *,
    is_root: bool,
    child_index: int | None = None,
) -> str:
    meta = node.get("metadata")
    if isinstance(meta, dict):
        sid = meta.get("sub_intent_id")
        if isinstance(sid, str) and sid.strip():
            return sid.strip()
    for at in node.get("associated_tasks") or []:
        if not isinstance(at, dict) or at.get("task_type") == "rollback":
            continue
        task_id = at.get("task_id")
        if isinstance(task_id, str):
            inferred = _infer_sub_intent_id_from_task_id(task_id)
            if inferred:
                return inferred
    if is_root:
        return "root"
    return f"si_{(child_index or 0) + 1}"


def _extract_sub_intents_from_irm(data: dict[str, Any]) -> list[dict]:
    result: list[dict] = []
    seen: set[str] = set()
    children = data.get("sub_intents") or []
    if not isinstance(children, list):
        children = []

    root_primary = [
        at
        for at in (data.get("associated_tasks") or [])
        if isinstance(at, dict) and at.get("task_type") != "rollback"
    ]
    if root_primary:
        sid = _node_sub_intent_id(data, is_root=True)
        if sid not in seen:
            seen.add(sid)
            result.append(
                {
                    "id": sid,
                    "description": _sub_intent_description_from_node(data),
                }
            )

    for index, child in enumerate(children):
        if not isinstance(child, dict):
            continue
        sid = _node_sub_intent_id(child, is_root=False, child_index=index)
        child_meta = child.get("metadata")
        if not isinstance(child_meta, dict):
            child_meta = {}
            child["metadata"] = child_meta
        if not child_meta.get("sub_intent_id"):
            child_meta["sub_intent_id"] = sid
        if sid in seen:
            continue
        seen.add(sid)
        result.append(
            {
                "id": sid,
                "description": _sub_intent_description_from_node(child),
            }
        )

    if not result:
        result.append(
            {
                "id": "root",
                "description": _sub_intent_description_from_node(data),
            }
        )
    return result


def _extract_pipeline_tasks_from_irm(
    data: dict[str, Any],
    sub_intents: list[dict],
) -> list[dict]:
    desc_by_id = {
        si["id"]: si.get("description", "")
        for si in sub_intents
        if isinstance(si.get("id"), str)
    }
    pipeline_tasks: list[dict] = []
    children = data.get("sub_intents") or []
    if not isinstance(children, list):
        children = []

    def _process_node(
        node: dict[str, Any],
        *,
        is_root: bool,
        child_index: int | None = None,
    ) -> None:
        sid = _node_sub_intent_id(
            node,
            is_root=is_root,
            child_index=child_index,
        )
        sub_desc = desc_by_id.get(sid, _sub_intent_description_from_node(node))
        node_nl = _sub_intent_description_from_node(node)
        for at in node.get("associated_tasks") or []:
            if not isinstance(at, dict) or at.get("task_type") == "rollback":
                continue
            task_id = at.get("task_id")
            if not isinstance(task_id, str) or not task_id:
                continue
            pipeline_tasks.append(
                {
                    "task_id": task_id,
                    "sub_intent_id": sid,
                    "sub_intent_description": sub_desc,
                    "description": _task_description_from_associated(
                        at,
                        node_nl=node_nl,
                    ),
                }
            )

    _process_node(data, is_root=True)
    for index, child in enumerate(children):
        if isinstance(child, dict):
            _process_node(child, is_root=False, child_index=index)
    return pipeline_tasks


def collect_paths_from_irm_dict(data: dict[str, Any]) -> list[str]:
    """Collect absolute paths referenced in an IRM dict (scope + task arguments)."""
    parts: list[str] = []
    for node in _iter_irm_dict_nodes(data):
        for scope in node.get("scope") or []:
            if isinstance(scope, dict):
                parts.append(str(scope.get("value") or ""))
        for at in node.get("associated_tasks") or []:
            if not isinstance(at, dict):
                continue
            tool = str(at.get("tool") or at.get("tool_id") or "")
            args_dict = _arguments_as_dict(tool, at.get("arguments"))
            parts.extend(str(value) for value in args_dict.values())
    return list(extract_paths(" ".join(parts)))


def _arguments_as_dict(tool: str, raw: Any) -> dict[str, Any]:
    """Normalize associated_task arguments to a dict for sanitize_arguments."""
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, list):
        order = get_args_order(tool)
        if order:
            return {
                order[i]: raw[i]
                for i in range(min(len(order), len(raw)))
            }
        return {f"arg_{i}": v for i, v in enumerate(raw)}
    return {}


def _apply_validated_task_mappings(
    data: dict[str, Any],
    task_mappings: list[dict],
) -> None:
    """Overwrite mapped tasks' tool/arguments with validated map_tools() values; re-sanitize all."""
    by_task_id = {
        m["task_id"]: m
        for m in task_mappings
        if isinstance(m.get("task_id"), str)
    }

    task_nodes: dict[str, dict[str, Any]] = {}
    for node in _iter_irm_dict_nodes(data):
        for at in node.get("associated_tasks") or []:
            if isinstance(at, dict) and isinstance(at.get("task_id"), str):
                task_nodes[at["task_id"]] = node

    # Mixed ACL/owner mappings may require multiple tools. Those extra primary
    # tasks are created by the server and placed beside their source task.
    for mapping in task_mappings:
        tid = mapping.get("task_id")
        source_tid = mapping.get("source_task_id")
        if not isinstance(tid, str) or tid in task_nodes:
            continue
        if not isinstance(source_tid, str) or source_tid not in task_nodes:
            raise SecurityError(f"Server-generated task '{tid}' has no valid source task")
        node = task_nodes[source_tid]
        tasks = node.setdefault("associated_tasks", [])
        generated = _mapping_to_associated_task(mapping)
        generated["depends_on"] = list(mapping.get("depends_on") or [source_tid])
        tasks.append(generated)
        task_nodes[tid] = node

    for node in _iter_irm_dict_nodes(data):
        for at in node.get("associated_tasks") or []:
            if not isinstance(at, dict):
                continue
            if at.get("task_type") == "rollback":
                continue
            tid = at.get("task_id")
            if isinstance(tid, str) and tid in by_task_id:
                mapping = by_task_id[tid]
                at["tool"] = mapping["tool_id"]
                at["arguments"] = dict(mapping["arguments"])
                at.pop("tool_id", None)
            tool = str(at.get("tool") or at.get("tool_id") or "")
            args_dict = _arguments_as_dict(tool, at.get("arguments"))
            args_dict = validate_tool_arguments(tool, args_dict)
            args_dict = sanitize_arguments(tool, args_dict)
            args_dict, _ = resolve_tool_arguments(tool, args_dict)
            args_dict = validate_tool_arguments(tool, args_dict)
            at["arguments"] = args_dict


def _ensure_rollback_associated_tasks(
    data: dict[str, Any],
    task_mappings: list[dict],
) -> None:
    """Materialize map_tools rollback decisions into rollback AssociatedTasks."""
    mappings_by_task = {
        m["task_id"]: m
        for m in task_mappings
        if isinstance(m.get("task_id"), str)
    }
    for node in _iter_irm_dict_nodes(data):
        tasks = node.get("associated_tasks") or []
        if not isinstance(tasks, list):
            continue
        by_id: dict[str, dict] = {}
        for at in tasks:
            if isinstance(at, dict) and isinstance(at.get("task_id"), str):
                by_id[at["task_id"]] = at

        for at in tasks:
            if not isinstance(at, dict):
                continue
            if at.get("task_type") == "rollback":
                continue
            tid = at.get("task_id")
            if not isinstance(tid, str):
                continue
            mapping = mappings_by_task.get(tid)
            if not mapping:
                continue
            rb_tool = mapping.get("rollback_tool_id")
            rb_args = mapping.get("rollback_arguments")
            if not rb_tool or rb_args is None:
                at["rollback_tasks"] = []
                continue

            rb_id: str | None = None
            linked = at.get("rollback_tasks") or []
            if isinstance(linked, list):
                for candidate in linked:
                    if (
                        isinstance(candidate, str)
                        and candidate in by_id
                        and by_id[candidate].get("task_type") == "rollback"
                    ):
                        rb_id = candidate
                        break

            if rb_id is None:
                rb_id = f"{tid}_rollback"
                while rb_id in by_id:
                    rb_id = f"{rb_id}_{uuid4().hex[:6]}"
                tasks.append(
                    {
                        "task_id": rb_id,
                        "tool": rb_tool,
                        "arguments": dict(rb_args),
                        "task_type": "rollback",
                        "task_status": "pending",
                        "depends_on": [],
                        "rollback_tasks": [],
                    }
                )
                by_id[rb_id] = tasks[-1]
            else:
                rb_task = by_id[rb_id]
                rb_task["tool"] = rb_tool
                rb_task["arguments"] = dict(rb_args)
                rb_task["task_type"] = "rollback"

            at["rollback_tasks"] = [rb_id]


def _mapping_to_associated_task(mapping: dict[str, Any]) -> dict[str, Any]:
    return {
        "task_id": mapping["task_id"],
        "tool": mapping["tool_id"],
        "arguments": dict(mapping["arguments"]),
        "task_status": "pending",
        "depends_on": [],
        "reasoning_id": None,
        "task_type": "primary",
        "rollback_tasks": [],
    }


def _should_flatten_atomic(
    needs_decomposition: bool,
    planning_sub_intents: list[dict],
) -> bool:
    return not needs_decomposition and len(planning_sub_intents) == 1


def _scope_list_empty(scope: Any) -> bool:
    return not scope or (isinstance(scope, list) and len(scope) == 0)


def _conditions_rules_empty(conditions: Any) -> bool:
    if not isinstance(conditions, dict):
        return True
    rules = conditions.get("rules")
    return not isinstance(rules, list) or len(rules) == 0


def _flatten_atomic_irm(
    data: dict[str, Any],
    *,
    planning_sub_intent_id: str,
) -> None:
    """Hoist nested tasks to root and clear sub_intents for atomic intents."""
    children = data.get("sub_intents") or []
    if not isinstance(children, list) or not children:
        return

    direct_children = [c for c in children if isinstance(c, dict)]
    if len(direct_children) > 1:
        logger.warning(
            "Flattening atomic IRM with %d nested children (expected at most 1)",
            len(direct_children),
        )
    else:
        logger.info("Flattening atomic IRM: discarding nested sub_intent node(s)")

    merge_source = direct_children[0] if len(direct_children) == 1 else None
    if merge_source is not None:
        if _scope_list_empty(data.get("scope")) and not _scope_list_empty(
            merge_source.get("scope")
        ):
            data["scope"] = list(merge_source.get("scope") or [])
        if not str(data.get("action") or "").strip() and str(
            merge_source.get("action") or ""
        ).strip():
            data["action"] = merge_source.get("action")
        if _conditions_rules_empty(data.get("conditions")) and not _conditions_rules_empty(
            merge_source.get("conditions")
        ):
            data["conditions"] = merge_source.get("conditions")

    collected: list[dict] = []
    seen_ids: set[str] = set()
    for node in _iter_irm_dict_nodes(data):
        for at in node.get("associated_tasks") or []:
            if not isinstance(at, dict):
                continue
            tid = at.get("task_id")
            if isinstance(tid, str) and tid in seen_ids:
                continue
            if isinstance(tid, str):
                seen_ids.add(tid)
            collected.append(at)

    meta = data.get("metadata")
    if not isinstance(meta, dict):
        meta = {}
        data["metadata"] = meta
    meta["sub_intent_id"] = planning_sub_intent_id

    data["associated_tasks"] = collected
    data["sub_intents"] = []


def _assign_tasks_by_sub_intent(
    data: dict[str, Any],
    pipeline_tasks: list[dict],
    task_mappings: list[dict],
    sub_intents: list[dict],
) -> None:
    """Place primary tasks on the correct sub-intent nodes using pipeline sub_intent_id."""
    task_to_sub: dict[str, str] = {}
    for t in pipeline_tasks:
        tid, sid = t.get("task_id"), t.get("sub_intent_id")
        if isinstance(tid, str) and isinstance(sid, str):
            task_to_sub[tid] = sid

    mapping_by_id = {
        m["task_id"]: m
        for m in task_mappings
        if isinstance(m.get("task_id"), str)
    }

    tasks_by_sub: dict[str, list[dict]] = {si["id"]: [] for si in sub_intents}
    for tid, sid in task_to_sub.items():
        mapping = mapping_by_id.get(tid)
        if mapping:
            tasks_by_sub.setdefault(sid, []).append(
                _mapping_to_associated_task(mapping)
            )

    children = data.get("sub_intents") or []
    if not isinstance(children, list):
        children = []

    if not children:
        if len(sub_intents) == 1:
            data["associated_tasks"] = tasks_by_sub.get(sub_intents[0]["id"], [])
        else:
            combined: list[dict] = []
            for si in sub_intents:
                combined.extend(tasks_by_sub.get(si["id"], []))
            data["associated_tasks"] = combined
        return

    data["associated_tasks"] = []
    for i, si in enumerate(sub_intents):
        sid = si["id"]
        assigned = tasks_by_sub.get(sid, [])
        if i >= len(children) or not isinstance(children[i], dict):
            continue
        child = children[i]
        meta = child.get("metadata")
        if not isinstance(meta, dict):
            meta = {}
            child["metadata"] = meta
        meta["sub_intent_id"] = sid
        child["associated_tasks"] = assigned


def _apply_pipeline_reasoning(
    irm: IRM,
    *,
    tasks: list[dict],
    decomposition_reasoning_id: str | None,
    tool_mapping_reasoning_id: str | None,
) -> IRM:
    """Fill reasoning_id on IRM nodes and AssociatedTasks from pipeline stores (LLM often omits)."""
    task_rid: dict[str, str] = {}
    for t in tasks:
        tid, rid = t.get("task_id"), t.get("reasoning_id")
        if isinstance(tid, str) and isinstance(rid, str) and rid.strip():
            task_rid[tid] = rid.strip()
    d = irm.model_dump(mode="json")
    nodes = list(_iter_irm_dict_nodes(d))
    for i, node in enumerate(nodes):
        is_root = i == 0
        cur = node.get("reasoning_id")
        if cur is None or (isinstance(cur, str) and not cur.strip()):
            if is_root and tool_mapping_reasoning_id:
                node["reasoning_id"] = tool_mapping_reasoning_id
            elif (not is_root) and decomposition_reasoning_id:
                node["reasoning_id"] = decomposition_reasoning_id
            elif tool_mapping_reasoning_id:
                node["reasoning_id"] = tool_mapping_reasoning_id
        for at in node.get("associated_tasks") or []:
            if not isinstance(at, dict):
                continue
            atr = at.get("reasoning_id")
            if atr is not None and isinstance(atr, str) and atr.strip():
                continue
            tid = at.get("task_id")
            if isinstance(tid, str) and tid in task_rid:
                at["reasoning_id"] = task_rid[tid]
            elif tool_mapping_reasoning_id:
                at["reasoning_id"] = tool_mapping_reasoning_id
    return IRM(**d)


class IntentProcessingModule:
    CLARIFICATION_LIMIT = 5
    REVISION_LIMIT = 3

    def __init__(self, llm: LLMClient, registry: Any, logger_retriever: Any) -> None:
        self.llm = llm
        self.registry = registry
        self.logger = logger_retriever

    async def _tools_context_for_query(self, query: str, n: int = 5) -> str:
        docs = await asyncio.to_thread(
            self.logger.process_request,
            "intent_processing",
            "context_enrichment",
            "query_tools",
            {"query": query, "n": n},
        )
        policies = await asyncio.to_thread(
            self.logger.process_request,
            "intent_processing",
            "context_enrichment",
            "query_policies",
            {"query": query, "n": 3},
        )
        allowed = set(self.registry.get_allowed_ids())
        docs = [doc for doc in (docs or []) if doc.get("tool_id") in allowed]
        block = format_tool_context_from_docs(docs)
        if not block.strip():
            from tools.tool_docs import get_all_tool_docs

            block = format_tool_context_from_docs(get_all_tool_docs())
        return block + format_policies_block(policies)

    async def process_intent(
        self,
        planning_intent: str,
        user_id: str,
        intent_id: str | None = None,
        *,
        original_raw_intent: str | None = None,
        satisfied_requirements_summary: str | None = None,
    ) -> tuple[IRM, list[dict[str, Any]]]:
        if intent_id is None:
            intent_id = str(uuid4())
        audit_text = original_raw_intent or planning_intent
        satisfied_summary = satisfied_requirements_summary or ""
        all_path_records: list[dict[str, Any]] = []
        try:
            sub_intents, decomposition_reasoning_id, needs_decomposition = (
                await self.decompose_intent(
                    planning_intent,
                    intent_id,
                    satisfied_requirements_summary=satisfied_summary,
                )
            )
            tasks, path_records_by_sub = await self.generate_tasks(
                sub_intents,
                intent_id,
                satisfied_requirements_summary=satisfied_summary,
            )
            from django.conf import settings

            if len(tasks) > int(settings.MAX_GENERATED_TASKS):
                raise SecurityError("Intent generated too many tasks")
            seen_paths: set[str] = set()
            for recs in path_records_by_sub.values():
                for rec in recs:
                    key = str(rec.get("path", ""))
                    if key and key not in seen_paths:
                        seen_paths.add(key)
                        all_path_records.append(rec)
            mappings, tool_mapping_reasoning_id = await self.map_tools(
                tasks,
                intent_id,
                sub_intents=sub_intents,
                planning_intent=planning_intent,
                satisfied_requirements_summary=satisfied_summary,
                path_records_by_sub_intent=path_records_by_sub,
            )
            irm = await self.generate_irm(
                planning_intent,
                sub_intents,
                mappings,
                user_id,
                intent_id,
                pipeline_tasks=tasks,
                decomposition_reasoning_id=decomposition_reasoning_id,
                tool_mapping_reasoning_id=tool_mapping_reasoning_id,
                original_raw_intent=audit_text,
                satisfied_requirements_summary=satisfied_summary,
                needs_decomposition=needs_decomposition,
            )
            return irm, all_path_records, needs_decomposition
        except UnmappableTaskError as exc:
            from modules.user_interaction import get_user_interaction

            get_user_interaction().notify_termination(
                intent_id,
                reason="Tool not found",
                phase="tool_mapping",
                unmappable_tasks=exc.unmappable_tasks,
            )
            exc.intent_id = intent_id
            raise
        except Exception:
            logger.exception("process_intent failed intent_id=%s", intent_id)
            raise

    async def clarify_intent(
        self,
        raw_intent: str,
        conversation: list[dict],
        round_number: int,
        *,
        resolved_dimensions: dict[str, str | None] | None = None,
        missing_dimensions: list[str] | None = None,
        partial_satisfaction_prompted: bool = False,
    ) -> dict[str, Any]:
        if round_number > self.CLARIFICATION_LIMIT:
            raise ClarificationLimitError(self.CLARIFICATION_LIMIT)
        candidate_text = consolidate_intent_text(
            raw_intent, conversation, resolved_dimensions
        )
        paths = extract_paths(candidate_text)
        path_records = await asyncio.to_thread(collect_path_metadata, paths)
        path_block = format_path_metadata_block(path_records)

        user_records = await asyncio.to_thread(collect_user_metadata, candidate_text)
        user_block = format_user_metadata_block(user_records)

        messages = build_clarification_prompt(
            raw_intent,
            conversation,
            resolved_dimensions=resolved_dimensions,
            missing_dimensions=missing_dimensions,
            path_metadata=path_block,
            user_metadata=user_block,
        )
        raw = await self.llm.chat(messages, expect_json=True)
        data = parse_json_response(raw)

        # Merge resolved dimensions to avoid losing previous context if the LLM drops them
        llm_resolved = data.get("resolved_dimensions") or {}
        merged_resolved = dict(resolved_dimensions or {})
        for k, v in llm_resolved.items():
            if v is not None:
                merged_resolved[k] = v
        data["resolved_dimensions"] = merged_resolved
        data["missing_dimensions"] = missing_dimensions_from_resolved(merged_resolved)

        assessment = assess_satisfaction(candidate_text, path_records, user_records)

        missing_dims = data.get("missing_dimensions") or []
        skip_satisfaction_override = (
            bool(data.get("is_unsatisfiable")) 
            or bool(data.get("is_partially_satisfied"))
            or not data.get("is_clear", True)  # <-- Trust the LLM if it explicitly wants to ask something
        )
        if not skip_satisfaction_override:
            if (
                assessment.partially_satisfied
                and not data.get("is_partially_satisfied")
                and not missing_dims
            ):
                data["is_partially_satisfied"] = True
                if not data.get("satisfaction_message"):
                    data["satisfaction_message"] = assessment.satisfied_summary
        data = validate_clarification_response(
            data,
            raw_intent=raw_intent,
            conversation=conversation,
            partial_satisfaction_prompted=partial_satisfaction_prompted,
        )
        conv = list(conversation)
        conv.append({"role": "assistant", "content": raw})

        return {
            "is_clear": data["is_clear"],
            "clarification_question": data.get("clarification_question"),
            "conversation": conv,
            "understood_intent": data.get("understood_intent"),
            "resolved_dimensions": data.get("resolved_dimensions") or {},
            "missing_dimensions": data.get("missing_dimensions") or [],
            "is_fully_satisfied": data.get("is_fully_satisfied", False),
            "is_partially_satisfied": data.get("is_partially_satisfied", False),
            "is_unsatisfiable": data.get("is_unsatisfiable", False),
            "satisfaction_message": data.get("satisfaction_message"),
        }

    async def decompose_intent(
        self,
        intent: str,
        intent_id: str,
        *,
        satisfied_requirements_summary: str = "",
    ) -> tuple[list[dict], str, bool]:
        similar = await asyncio.to_thread(
            self.logger.process_request,
            "intent_processing",
            "context_enrichment",
            "query_few_shots",
            {"query": intent, "n": 3},
        )
        messages = build_decomposition_prompt(
            intent,
            similar,
            satisfied_requirements_summary=satisfied_requirements_summary,
        )
        raw = await self.llm.chat(messages, expect_json=True)
        data = parse_json_response(raw)
        data = validate_decomposition_response(data)
        data["sub_intents"] = validate_decomposition_scope(
            data["sub_intents"],
            satisfied_requirements_summary=satisfied_requirements_summary,
        )
        reasoning_id = await asyncio.to_thread(
            self.logger.process_request,
            "intent_processing",
            "reasoning",
            "store",
            {
                "operation": "decompose_intent",
                "intent_id": intent_id,
                "summary": data["reasoning"],
            },
        )
        return (data["sub_intents"], reasoning_id, data["needs_decomposition"])

    async def generate_tasks(
        self,
        sub_intents: list[dict],
        intent_id: str,
        *,
        satisfied_requirements_summary: str = "",
    ) -> tuple[list[dict], dict[str, list[dict[str, Any]]]]:
        all_tasks: list[dict] = []
        path_records_by_sub: dict[str, list[dict[str, Any]]] = {}
        for sub_intent in sub_intents:
            description = sub_intent["description"]
            similar = await asyncio.to_thread(
                self.logger.process_request,
                "intent_processing",
                "context_enrichment",
                "query_few_shots",
                {"query": description, "n": 2},
            )
            tools_context = await self._tools_context_for_query(description)
            paths = extract_paths(description)
            records = await asyncio.to_thread(collect_path_metadata, paths)
            path_records_by_sub[sub_intent["id"]] = records
            out_of_sandbox = format_out_of_sandbox_paths(paths)
            if out_of_sandbox.strip():
                raise ClarificationNeededError(
                    "One or more paths are outside the execution sandbox. "
                    "Please provide an absolute path within the allowed sandbox."
                )
            for rec in records:
                if rec.get("is_wildcard"):
                    if int(rec.get("total_count") or 0) == 0:
                        pattern = str(rec.get("path", ""))
                        raise ClarificationNeededError(
                            f"The wildcard pattern '{pattern}' matched no files. "
                            "Please provide a valid pattern or explicit path."
                        )
                    continue
                if not rec.get("exists"):
                    path = str(rec.get("path", ""))
                    err = rec.get("error") or "no such file or directory"
                    raise ClarificationNeededError(
                        f"The path '{path}' does not exist ({err}). "
                        "Please provide the correct absolute path."
                    )
            metadata_block = format_path_metadata_block(records)

            user_records = await asyncio.to_thread(collect_user_metadata, description)
            user_metadata_block = format_user_metadata_block(user_records)

            messages = build_task_generation_prompt(
                description,
                tools_context,
                similar,
                path_metadata=metadata_block,
                user_metadata=user_metadata_block,
                sub_intent_id=sub_intent["id"],
                satisfied_requirements_summary=satisfied_requirements_summary,
            )
            raw = await self.llm.chat(messages, expect_json=True)
            data = parse_json_response(raw)
            data = validate_task_generation_response(data)
            scoped_tasks = validate_task_scope(
                description, data["tasks"], records
            )
            scoped_tasks = filter_tasks_for_satisfied_requirements(
                scoped_tasks,
                satisfied_requirements_summary=satisfied_requirements_summary,
            )
            if data["tasks"] and not scoped_tasks:
                raise ClarificationNeededError(
                    "Generated tasks referenced paths outside this sub-intent. "
                    "Please clarify which path and user each operation should apply to."
                )
            if not scoped_tasks and not can_accept_empty_tasks(
                description, records, data["tasks"], scoped_tasks
            ):
                raise ClarificationNeededError(
                    "No tasks were generated. Please provide the full absolute path "
                    "and confirm whether any permission changes are still required."
                )
            reasoning_id = await asyncio.to_thread(
                self.logger.process_request,
                "intent_processing",
                "reasoning",
                "store",
                {
                    "operation": "generate_tasks",
                    "intent_id": intent_id,
                    "summary": data["reasoning"],
                },
            )
            for task in scoped_tasks:
                raw_id = str(task.get("task_id", "t_1"))
                prefix = f"{sub_intent['id']}_"
                task["task_id"] = (
                    raw_id if raw_id.startswith(prefix) else f"{prefix}{raw_id}"
                )
                task["sub_intent_id"] = sub_intent["id"]
                task["sub_intent_description"] = description
                task["reasoning_id"] = reasoning_id
            all_tasks.extend(scoped_tasks)
        return all_tasks, path_records_by_sub

    async def map_tools(
        self,
        tasks: list[dict],
        intent_id: str,
        *,
        path_context: str = "",
        sub_intents: list[dict] | None = None,
        planning_intent: str = "",
        satisfied_requirements_summary: str = "",
        path_records_by_sub_intent: dict[str, list[dict[str, Any]]] | None = None,
        revision_context: str = "",
        allow_clarification: bool = True,
    ) -> tuple[list[dict], str]:
        groups: dict[str, list[dict]] = {}
        for task in tasks:
            sid = str(task.get("sub_intent_id", ""))
            groups.setdefault(sid, []).append(task)

        raw_mappings: list[dict] = []

        for sid, group_tasks in groups.items():
            query_string = ". ".join(
                t.get("description", "") for t in group_tasks
            )
            desc = ""
            if group_tasks:
                desc = str(group_tasks[0].get("sub_intent_description", ""))
            if not desc and sub_intents:
                for si in sub_intents:
                    if si.get("id") == sid:
                        desc = si.get("description", "")
                        break
            text = f"{desc or path_context} {query_string}".strip()
            records: list[dict[str, Any]] | None = None
            if path_records_by_sub_intent:
                records = path_records_by_sub_intent.get(sid)
            if records is None:
                paths = extract_paths(text)
                records = await asyncio.to_thread(collect_path_metadata, paths)
            lookup_records = per_file_records_from_metadata(records)
            metadata_block = format_path_metadata_block(records)
            metadata_block += format_out_of_sandbox_paths(extract_paths(text))
            tools_context = await self._tools_context_for_query(query_string)
            similar = await asyncio.to_thread(
                self.logger.process_request,
                "intent_processing",
                "context_enrichment",
                "query_few_shots",
                {"query": query_string, "n": 2},
            )

            user_records = await asyncio.to_thread(collect_user_metadata, text)
            user_metadata_block = format_user_metadata_block(user_records)

            messages = build_tool_mapping_prompt(
                group_tasks,
                tools_context,
                similar,
                path_metadata=metadata_block,
                user_metadata=user_metadata_block,
                satisfied_requirements_summary=satisfied_requirements_summary,
                planning_intent=planning_intent,
                revision_context=revision_context,
            )
            raw = await self.llm.chat(messages, expect_json=True)
            data = parse_json_response(raw)
            if not allow_clarification and _coerce_requires_user_input(data):
                unmappable = data.get("unmappable_tasks")
                if not isinstance(unmappable, list) or not unmappable:
                    question = str(data.get("clarification_question") or "").strip()
                    task_id = "unknown"
                    if group_tasks and isinstance(group_tasks[0].get("task_id"), str):
                        task_id = group_tasks[0]["task_id"]
                    unmappable = [
                        {
                            "task_id": task_id,
                            "reason": question
                            or "Task could not be mapped during revision",
                        }
                    ]
                raise UnmappableTaskError(unmappable)
            expected_task_ids = {
                str(task["task_id"])
                for task in group_tasks
                if isinstance(task.get("task_id"), str)
            }
            data = validate_tool_mappings(
                data, expected_task_ids=expected_task_ids
            )
            authorized_paths = authorized_paths_from_records(records)
            for mapping in data["tool_mappings"]:
                corrected_mappings = correct_owner_setfacl_to_chmod(
                    mapping, lookup_records
                )
                for part_index, corrected in enumerate(corrected_mappings):
                    if part_index:
                        source_id = str(mapping["task_id"])
                        corrected["source_task_id"] = source_id
                        corrected["task_id"] = f"{source_id}__part_{part_index + 1}"
                        corrected["depends_on"] = [source_id]
                    corrected["arguments"] = validate_tool_arguments(
                        corrected["tool_id"], corrected["arguments"]
                    )
                    corrected["arguments"] = sanitize_arguments(
                        corrected["tool_id"], corrected["arguments"]
                    )
                    if corrected.get("rollback_arguments") is not None:
                        corrected["rollback_arguments"] = validate_tool_arguments(
                            corrected["rollback_tool_id"],
                            corrected["rollback_arguments"],
                        )
                        corrected["rollback_arguments"] = sanitize_arguments(
                            corrected["rollback_tool_id"],
                            corrected["rollback_arguments"],
                        )
                    validate_mapping_paths(corrected, authorized_paths)
                    corrected["_authorized_paths"] = sorted(authorized_paths)
                    raw_mappings.append(corrected)

        survivors, absorbed = consolidate_chmod_mappings(raw_mappings)
        if absorbed:
            logger.info(
                "Consolidated %d duplicate chmod mapping(s) for intent %s",
                len(absorbed),
                intent_id,
            )
        for mapping in survivors:
            resolve_mapping_arguments(mapping)
            mapping["arguments"] = validate_tool_arguments(
                mapping["tool_id"], mapping["arguments"]
            )
            if mapping.get("rollback_arguments") is not None:
                mapping["rollback_arguments"] = validate_tool_arguments(
                    mapping["rollback_tool_id"], mapping["rollback_arguments"]
                )
            validate_mapping_paths(
                mapping, set(mapping.pop("_authorized_paths", []))
            )
        all_mappings = dedupe_identical_chmod_mappings(survivors)

        combined_reasoning = " | ".join(
            m["reasoning"] for m in all_mappings if m.get("reasoning")
        )
        reasoning_id = await asyncio.to_thread(
            self.logger.process_request,
            "intent_processing",
            "reasoning",
            "store",
            {
                "operation": "map_tools",
                "intent_id": intent_id,
                "summary": combined_reasoning,
            },
        )
        return all_mappings, reasoning_id

    async def generate_irm(
        self,
        intent: str,
        sub_intents: list[dict],
        task_mappings: list[dict],
        owner: str,
        intent_id: str,
        *,
        pipeline_tasks: list[dict] | None = None,
        decomposition_reasoning_id: str | None = None,
        tool_mapping_reasoning_id: str | None = None,
        original_raw_intent: str | None = None,
        satisfied_requirements_summary: str = "",
        needs_decomposition: bool = True,
    ) -> IRM:
        audit_text = original_raw_intent or intent
        messages = build_irm_generation_prompt(
            intent,
            sub_intents,
            task_mappings,
            owner,
            decomposition_reasoning_id=decomposition_reasoning_id,
            tool_mapping_reasoning_id=tool_mapping_reasoning_id,
            pipeline_tasks=pipeline_tasks,
            satisfied_requirements_summary=satisfied_requirements_summary,
            audit_raw_intent=audit_text,
        )
        raw = await self.llm.chat(messages, expect_json=True)
        data = parse_json_response(raw)
        data["intent_id"] = intent_id
        _assign_tasks_by_sub_intent(
            data, pipeline_tasks or [], task_mappings, sub_intents
        )
        _apply_validated_task_mappings(data, task_mappings)
        _ensure_rollback_associated_tasks(data, task_mappings)
        if _should_flatten_atomic(needs_decomposition, sub_intents):
            _flatten_atomic_irm(
                data, planning_sub_intent_id=sub_intents[0]["id"]
            )
        irm = validate_irm_structure(data)
        irm.metadata.raw_intent_in_NL = audit_text
        return _apply_pipeline_reasoning(
            irm,
            tasks=pipeline_tasks or [],
            decomposition_reasoning_id=decomposition_reasoning_id,
            tool_mapping_reasoning_id=tool_mapping_reasoning_id,
        )

    async def _reconcile_revised_irm_tools(
        self,
        data: dict[str, Any],
        intent_id: str,
        *,
        planning_intent: str,
        satisfied_requirements_summary: str,
        revision_feedback: str = "",
        needs_decomposition: bool | None = None,
    ) -> IRM:
        sub_intents = _extract_sub_intents_from_irm(data)
        pipeline_tasks = _extract_pipeline_tasks_from_irm(data, sub_intents)

        revised_nl = _derive_revised_planning_nl(data, planning_intent)
        effective_planning = revised_nl or planning_intent
        revision_block = _revision_context_block(revised_nl, revision_feedback)
        if revision_feedback.strip() and not revision_block:
            revision_block = _revision_context_block("", revision_feedback)

        tool_mapping_reasoning_id: str | None = None
        mappings: list[dict] = []
        if pipeline_tasks:
            mappings, tool_mapping_reasoning_id = await self.map_tools(
                pipeline_tasks,
                intent_id,
                sub_intents=sub_intents,
                planning_intent=effective_planning,
                satisfied_requirements_summary=satisfied_requirements_summary,
                path_records_by_sub_intent=None,
                revision_context=revision_block,
                allow_clarification=False,
            )

        _apply_validated_task_mappings(data, mappings)
        _ensure_rollback_associated_tasks(data, mappings)
        if needs_decomposition is not None and _should_flatten_atomic(
            needs_decomposition, sub_intents
        ):
            _flatten_atomic_irm(
                data, planning_sub_intent_id=sub_intents[0]["id"]
            )
        irm = validate_irm_structure(data)
        return _apply_pipeline_reasoning(
            irm,
            tasks=pipeline_tasks,
            decomposition_reasoning_id=None,
            tool_mapping_reasoning_id=tool_mapping_reasoning_id,
        )

    async def revise_irm(
        self,
        current_irm: dict[str, Any],
        feedback: str,
        revision_count: int,
        intent_id: str,
        *,
        planning_intent: str = "",
        satisfied_requirements_summary: str = "",
        needs_decomposition: bool | None = None,
    ) -> IRM:
        if revision_count >= self.REVISION_LIMIT:
            raise RevisionLimitError(self.REVISION_LIMIT)
        messages = build_irm_revision_prompt(
            current_irm,
            feedback,
            planning_intent=planning_intent,
            satisfied_requirements_summary=satisfied_requirements_summary,
        )
        raw = await self.llm.chat(messages, expect_json=True)
        data = parse_json_response(raw)
        data["intent_id"] = intent_id
        try:
            return await self._reconcile_revised_irm_tools(
                data,
                intent_id,
                planning_intent=planning_intent,
                satisfied_requirements_summary=satisfied_requirements_summary,
                revision_feedback=feedback,
                needs_decomposition=needs_decomposition,
            )
        except UnmappableTaskError as exc:
            from modules.user_interaction import get_user_interaction

            get_user_interaction().notify_termination(
                intent_id,
                reason="Tool not found",
                phase="tool_mapping",
                unmappable_tasks=exc.unmappable_tasks,
            )
            exc.intent_id = intent_id
            raise


_module: IntentProcessingModule | None = None


def get_intent_processor() -> IntentProcessingModule:
    global _module
    if _module is None:
        from llm.client import get_client
        from modules.logger_retriever import get_logger_retriever
        from tools.registry import get_registry

        _module = IntentProcessingModule(
            llm=get_client(),
            registry=get_registry(),
            logger_retriever=get_logger_retriever(),
        )
    return _module
