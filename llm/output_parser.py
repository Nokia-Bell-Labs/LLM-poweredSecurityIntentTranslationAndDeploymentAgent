"""
Parses, validates, and sanitizes LLM outputs.
All functions are synchronous.
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from django.conf import settings

from models.irm import IRM
from helpers.exceptions import (
    ClarificationNeededError,
    LLMParseError,
    LLMSchemaError,
    SecurityError,
    UnmappableTaskError,
)
from helpers.exceptions import SandboxViolationError
from tools.fs_tools import _validate_allowed_path, _validate_sandbox_path
from helpers.intent.readiness import (
    assess_intent_readiness,
    clarification_question_for_missing,
    consolidate_intent_text,
    intent_implies_filesystem_target,
    missing_dimensions_from_resolved,
    normalize_missing_dimensions,
    normalize_resolved_dimensions,
    readiness_candidate_text,
)
from tools.argument_resolvers import (
    inject_rollback_pre_state as _inject_rollback_pre_state,
    resolve_tool_arguments,
)
from tools.path_metadata import authorized_paths_from_records, extract_absolute_paths
from tools.permission_utils import parse_octal_mode
from tools.registry import get_registry

SHELL_METACHARACTERS = [";", "|", "&", "`", "$(", "\n", "\r", "\x00", "*", "?"]

MAX_PATH_CHARS = 4096
MAX_ACL_SPEC_CHARS = 65536
MAX_PERMISSION_CHANGES = 256


class _StrictArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class PermissionChange(_StrictArguments):
    who: Literal["owner", "group", "others", "all"]
    permission: Literal["read", "write", "execute"]
    action: Literal["grant", "deny"]


class ACLChange(_StrictArguments):
    subject_type: Literal["user", "group", "mask"]
    subject: str = Field(max_length=128)
    permission: Literal["read", "write", "execute"]
    action: Literal["grant", "deny"]


class ChmodArguments(_StrictArguments):
    path: str = Field(min_length=1, max_length=MAX_PATH_CHARS)
    mode: str | None = Field(default=None, min_length=1, max_length=128)
    permission_changes: list[PermissionChange] | None = Field(
        default=None, min_length=1, max_length=MAX_PERMISSION_CHANGES
    )

    @field_validator("mode")
    @classmethod
    def validate_mode(cls, value: str | None) -> str | None:
        if value is None:
            return value
        symbolic = r"([ugoa]+[-+=][rwxXst]+)(,[ugoa]+[-+=][rwxXst]+)*"
        if not re.fullmatch(r"[0-7]{3,4}", value) and not re.fullmatch(symbolic, value):
            raise ValueError("mode must be octal or a supported symbolic mode")
        return value

    @model_validator(mode="after")
    def exactly_one_change_form(self) -> "ChmodArguments":
        if (self.mode is None) == (self.permission_changes is None):
            raise ValueError("provide exactly one of mode or permission_changes")
        return self


class ChownArguments(_StrictArguments):
    path: str = Field(min_length=1, max_length=MAX_PATH_CHARS)
    owner: str = Field(default="", max_length=128)
    group: str = Field(default="", max_length=128)

    @model_validator(mode="after")
    def owner_or_group(self) -> "ChownArguments":
        if not self.owner and not self.group:
            raise ValueError("owner or group is required")
        return self


class SetfaclArguments(_StrictArguments):
    path: str = Field(min_length=1, max_length=MAX_PATH_CHARS)
    acl_spec: str | None = Field(default=None, min_length=1, max_length=MAX_ACL_SPEC_CHARS)
    acl_changes: list[ACLChange] | None = Field(
        default=None, min_length=1, max_length=MAX_PERMISSION_CHANGES
    )
    replace_entire_acl: bool | str = False

    @field_validator("replace_entire_acl")
    @classmethod
    def normalize_replace_flag(cls, value: bool | str) -> bool | str:
        if isinstance(value, bool):
            return value
        normalized = value.strip().lower()
        if normalized not in ("true", "false"):
            raise ValueError("replace_entire_acl must be true or false")
        return normalized

    @model_validator(mode="after")
    def exactly_one_change_form(self) -> "SetfaclArguments":
        if (self.acl_spec is None) == (self.acl_changes is None):
            raise ValueError("provide exactly one of acl_spec or acl_changes")
        if self.replace_entire_acl in (True, "true") and self.acl_spec is None:
            raise ValueError("replace_entire_acl requires acl_spec")
        return self


class GetfaclArguments(_StrictArguments):
    path: str = Field(min_length=1, max_length=MAX_PATH_CHARS)


_TOOL_ARGUMENT_MODELS: dict[str, type[_StrictArguments]] = {
    "chmod": ChmodArguments,
    "chown": ChownArguments,
    "setfacl": SetfaclArguments,
    "getfacl": GetfaclArguments,
}


def validate_tool_arguments(tool_id: str, arguments: Any) -> dict[str, Any]:
    """Apply a strict, closed schema to every LLM-produced tool invocation."""
    model = _TOOL_ARGUMENT_MODELS.get(tool_id)
    if model is None:
        raise SecurityError(f"Tool '{tool_id}' has no approved argument schema")
    if not isinstance(arguments, dict):
        raise SecurityError(f"Arguments for '{tool_id}' must be an object")
    try:
        validated = model.model_validate(arguments)
    except ValidationError as exc:
        raise SecurityError(f"Invalid arguments for '{tool_id}': {exc}") from exc
    return validated.model_dump(exclude_none=True)


def validate_mapping_paths(
    mapping: dict[str, Any], authorized_paths: set[str]
) -> None:
    """Bind an LLM mapping to the exact canonical paths approved for its intent."""
    canonical_allowed = {
        str(_validate_allowed_path(path)) for path in authorized_paths
    }
    if not canonical_allowed:
        raise SecurityError("No concrete filesystem paths are authorized for this task")

    primary_path: str | None = None
    for label, args in (
        ("primary", mapping.get("arguments")),
        ("rollback", mapping.get("rollback_arguments")),
    ):
        if args is None:
            continue
        if not isinstance(args, dict) or not isinstance(args.get("path"), str):
            raise SecurityError(f"{label.capitalize()} mapping must contain a path")
        canonical = str(_validate_allowed_path(args["path"]))
        if canonical not in canonical_allowed:
            raise SecurityError(
                f"{label.capitalize()} path was not authorized by the intent: {args['path']}"
            )
        args["path"] = canonical
        if label == "primary":
            primary_path = canonical
        elif primary_path is not None and canonical != primary_path:
            raise SecurityError("Rollback path must match its primary task path")


def strip_json_fences(raw: str) -> str:
    cleaned = re.sub(r"```(?:json)?\s*", "", raw)
    cleaned = cleaned.strip()
    if not cleaned.startswith("{") and not cleaned.startswith("["):
        for i, ch in enumerate(cleaned):
            if ch in "{[":
                return cleaned[i:]
        return cleaned
    return cleaned


def parse_json_response(raw: str) -> dict[str, Any]:
    if len(raw.encode("utf-8")) > int(settings.MAX_LLM_RESPONSE_BYTES):
        raise LLMParseError("LLM response exceeded the configured size limit")
    cleaned = strip_json_fences(raw)
    try:
        result = json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise LLMParseError(
            f"Could not parse LLM output as JSON. First 300 chars: {raw[:300]}",
            raw_output=raw,
        ) from e
    if not isinstance(result, dict):
        raise LLMParseError(
            "LLM output was valid JSON but not an object.",
            raw_output=raw,
        )
    return result


def validate_irm_structure(data: dict[str, Any]) -> IRM:
    total_tasks = 0
    total_sub_intents = 0

    def inspect(node: Any, depth: int) -> None:
        nonlocal total_tasks, total_sub_intents
        if not isinstance(node, dict):
            raise LLMSchemaError("IRM node must be an object")
        if depth > int(settings.MAX_IRM_DEPTH):
            raise LLMSchemaError("IRM nesting exceeds the configured limit")
        tasks = node.get("associated_tasks") or []
        if not isinstance(tasks, list):
            raise LLMSchemaError("associated_tasks must be a list")
        total_tasks += len(tasks)
        if total_tasks > int(settings.MAX_GENERATED_TASKS):
            raise LLMSchemaError("IRM contains too many tasks")
        children = node.get("sub_intents") or []
        if not isinstance(children, list):
            raise LLMSchemaError("sub_intents must be a list")
        total_sub_intents += len(children)
        if total_sub_intents > int(settings.MAX_SUB_INTENTS):
            raise LLMSchemaError("IRM contains too many sub-intents")
        for child in children:
            inspect(child, depth + 1)

    inspect(data, 1)
    try:
        return IRM(**data)
    except ValidationError as e:
        raise LLMSchemaError(
            f"IRM validation failed: {e.error_count()} error(s)",
            errors=e.errors(),
        ) from e


def _coerce_bool(value: Any, field: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.lower().strip()
        if low == "true":
            return True
        if low == "false":
            return False
    raise LLMParseError(f"Invalid boolean for {field}: {value!r}")


# Used when is_clear is false but the model omitted or blanked the question.
DEFAULT_CLARIFICATION_QUESTION = (
    "Please clarify your intent: specify the user or group, the path, and the desired access."
)

PARTIAL_SATISFACTION_PROCEED_SUFFIX = (
    " Do you want to proceed with implementing only the remaining unsatisfied requirements? "
    "Reply 'yes' to proceed or 'no' to cancel."
)


def _partial_satisfaction_discussed(conversation: list[dict[str, Any]] | None) -> bool:
    """True when the user has replied after a partial-satisfaction clarification."""
    if not conversation:
        return False
    saw_partial_question = False
    for message in conversation:
        role = message.get("role")
        content = str(message.get("content", "")).lower()
        if role == "assistant" and (
            "partial" in content
            or "already satisfied" in content
            or "proceed with" in content
            or "remaining unsatisfied" in content
            or "out of scope" in content
            or "not possible" in content
            or "cannot be implemented" in content
        ):
            saw_partial_question = True
        elif role == "user" and saw_partial_question:
            return True
    return False


_ACL_SPEC_ENTRY_RE = re.compile(r"^([ug]):([^:]*):([rwx-]{3})$")
_PERM_NAMES = ("read", "write", "execute")
_PERM_CHARS = ("r", "w", "x")


def _coerce_requires_user_input(data: dict[str, Any]) -> bool:
    value = data.get("requires_user_input", False)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower().strip() == "true"
    return False


def _raise_if_requires_user_input(
    data: dict[str, Any],
    *,
    question_key: str = "clarification_question",
) -> None:
    if not _coerce_requires_user_input(data):
        return
    raw_q = data.get(question_key)
    question = ""
    if raw_q is not None:
        question = str(raw_q).strip()
    if not question:
        question = DEFAULT_CLARIFICATION_QUESTION
    raise ClarificationNeededError(question)


def validate_task_scope(
    sub_intent_description: str,
    tasks: list[dict[str, Any]],
    path_records: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Keep only tasks whose mentioned paths are subset of the sub-intent paths."""
    allowed_paths = set(extract_absolute_paths(sub_intent_description))
    if path_records:
        allowed_paths |= authorized_paths_from_records(path_records)
    if not allowed_paths:
        if intent_implies_filesystem_target(sub_intent_description):
            return []
        return tasks
    valid: list[dict[str, Any]] = []
    for task in tasks:
        task_paths = set(extract_absolute_paths(str(task.get("description", ""))))
        if not task_paths or task_paths <= allowed_paths:
            valid.append(task)
    return valid


def _path_record_lookup(
    path: str, path_records: list[dict[str, Any]]
) -> dict[str, Any] | None:
    for rec in path_records:
        if not rec.get("exists"):
            continue
        rec_path = str(rec.get("path", ""))
        if path == rec_path:
            return rec
    for rec in path_records:
        if not rec.get("exists"):
            continue
        rec_path = str(rec.get("path", ""))
        if path.endswith(rec_path) or rec_path.endswith(path):
            return rec
    return None


def _rwx_to_permission_changes(
    who: str,
    current_triplet: int,
    target_rwx: str,
) -> list[dict[str, str]]:
    changes: list[dict[str, str]] = []
    for bit, perm, ch in zip((4, 2, 1), _PERM_NAMES, _PERM_CHARS):
        has_now = bool(current_triplet & bit)
        want = ch in target_rwx
        if has_now == want:
            continue
        changes.append(
            {
                "who": who,
                "permission": perm,
                "action": "grant" if want else "deny",
            }
        )
    return changes


def _parse_acl_spec_entries(acl_spec: str) -> list[tuple[str, str, str]]:
    entries: list[tuple[str, str, str]] = []
    for part in acl_spec.split(","):
        part = part.strip()
        if not part:
            continue
        match = _ACL_SPEC_ENTRY_RE.match(part)
        if match:
            kind, subject, rwx = match.groups()
            entries.append((kind, subject, rwx))
    return entries


def correct_owner_setfacl_to_chmod(
    mapping: dict[str, Any],
    path_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Rewrite setfacl owner/owning-group targets to chmod; split mixed mappings."""
    if mapping.get("tool_id") != "setfacl":
        return [mapping]
    args = mapping.get("arguments")
    if not isinstance(args, dict):
        return [mapping]
    path = args.get("path")
    if not isinstance(path, str) or not path.strip():
        return [mapping]
    rec = _path_record_lookup(path, path_records)
    if not rec:
        return [mapping]
    owner = str(rec.get("owner", ""))
    group = str(rec.get("group", ""))
    mode = str(rec.get("mode", ""))

    permission_changes: list[dict[str, str]] = []
    acl_remainder: list[dict[str, Any]] = []
    acl_changes = args.get("acl_changes")
    if isinstance(acl_changes, list) and acl_changes:
        for change in acl_changes:
            if not isinstance(change, dict):
                continue
            subject_type = str(change.get("subject_type", "")).lower()
            subject = str(change.get("subject", "")).strip()
            perm = str(change.get("permission", "")).lower()
            action = str(change.get("action", "")).lower()
            if subject_type == "user" and subject == owner:
                permission_changes.append(
                    {"who": "owner", "permission": perm, "action": action}
                )
            elif subject_type == "group" and subject == group:
                permission_changes.append(
                    {"who": "group", "permission": perm, "action": action}
                )
            else:
                acl_remainder.append(change)
    else:
        acl_spec = args.get("acl_spec")
        if not isinstance(acl_spec, str) or not acl_spec.strip():
            return [mapping]
        if not mode:
            return [mapping]
        owner_triplet, group_triplet, _ = parse_octal_mode(mode)
        entries = _parse_acl_spec_entries(acl_spec)
        if not entries:
            return [mapping]

        remainder_spec_parts: list[str] = []
        for kind, subject, rwx in entries:
            if kind == "u" and subject == owner:
                permission_changes.extend(
                    _rwx_to_permission_changes("owner", owner_triplet, rwx)
                )
            elif kind == "g" and subject == group:
                permission_changes.extend(
                    _rwx_to_permission_changes("group", group_triplet, rwx)
                )
            else:
                remainder_spec_parts.append(f"{kind}:{subject}:{rwx}")

        if not permission_changes:
            return [mapping]
        if not remainder_spec_parts:
            chmod_mapping = dict(mapping)
            chmod_mapping["tool_id"] = "chmod"
            chmod_mapping["arguments"] = {
                "path": path,
                "permission_changes": permission_changes,
            }
            chmod_mapping["rollback_tool_id"] = "chmod"
            chmod_mapping["rollback_arguments"] = {"path": path, "mode": mode}
            if "reasoning" in chmod_mapping:
                chmod_mapping["reasoning"] = (
                    f"{chmod_mapping['reasoning']} | corrected owner ACL to chmod"
                )
            return [chmod_mapping]

        chmod_mapping = dict(mapping)
        chmod_mapping["tool_id"] = "chmod"
        chmod_mapping["arguments"] = {
            "path": path,
            "permission_changes": permission_changes,
        }
        chmod_mapping["rollback_tool_id"] = "chmod"
        chmod_mapping["rollback_arguments"] = {"path": path, "mode": mode}
        if "reasoning" in chmod_mapping:
            chmod_mapping["reasoning"] = (
                f"{chmod_mapping['reasoning']} | corrected owner ACL to chmod"
            )

        setfacl_mapping = dict(mapping)
        setfacl_args = dict(args)
        setfacl_args["acl_spec"] = ",".join(remainder_spec_parts)
        setfacl_args.pop("acl_changes", None)
        setfacl_mapping["arguments"] = setfacl_args
        task_id = mapping.get("task_id")
        if isinstance(task_id, str) and task_id:
            setfacl_mapping["depends_on"] = [task_id]
        return [chmod_mapping, setfacl_mapping]

    if not permission_changes:
        return [mapping]

    if not acl_remainder:
        chmod_mapping = dict(mapping)
        chmod_mapping["tool_id"] = "chmod"
        chmod_mapping["arguments"] = {
            "path": path,
            "permission_changes": permission_changes,
        }
        chmod_mapping["rollback_tool_id"] = "chmod"
        chmod_mapping["rollback_arguments"] = {"path": path, "mode": mode}
        if "reasoning" in chmod_mapping:
            chmod_mapping["reasoning"] = (
                f"{chmod_mapping['reasoning']} | corrected owner ACL to chmod"
            )
        return [chmod_mapping]

    chmod_mapping = dict(mapping)
    chmod_mapping["tool_id"] = "chmod"
    chmod_mapping["arguments"] = {
        "path": path,
        "permission_changes": permission_changes,
    }
    chmod_mapping["rollback_tool_id"] = "chmod"
    chmod_mapping["rollback_arguments"] = {"path": path, "mode": mode}
    if "reasoning" in chmod_mapping:
        chmod_mapping["reasoning"] = (
            f"{chmod_mapping['reasoning']} | corrected owner ACL to chmod"
        )

    setfacl_mapping = dict(mapping)
    setfacl_args = dict(args)
    setfacl_args["acl_changes"] = acl_remainder
    setfacl_args.pop("acl_spec", None)
    setfacl_mapping["arguments"] = setfacl_args
    task_id = mapping.get("task_id")
    if isinstance(task_id, str) and task_id:
        setfacl_mapping["depends_on"] = [task_id]

    return [chmod_mapping, setfacl_mapping]


def validate_clarification_response(
    data: dict[str, Any],
    *,
    raw_intent: str = "",
    conversation: list[dict[str, Any]] | None = None,
    partial_satisfaction_prompted: bool = False,
) -> dict[str, Any]:
    if "is_clear" not in data:
        raise LLMParseError("Clarification response missing required key: 'is_clear'")

    data["is_clear"] = _coerce_bool(data.get("is_clear", False), "is_clear")
    data["is_fully_satisfied"] = _coerce_bool(
        data.get("is_fully_satisfied", False), "is_fully_satisfied"
    )
    data["is_partially_satisfied"] = _coerce_bool(
        data.get("is_partially_satisfied", False), "is_partially_satisfied"
    )
    data["is_unsatisfiable"] = _coerce_bool(
        data.get("is_unsatisfiable", False), "is_unsatisfiable"
    )

    if data["is_fully_satisfied"]:
        data["is_partially_satisfied"] = False
        data["is_clear"] = True
        data["understood_intent"] = None

    if data["is_unsatisfiable"]:
        data["is_partially_satisfied"] = False
        data["is_fully_satisfied"] = True
        data["is_clear"] = True
        data["understood_intent"] = None

    sm = data.get("satisfaction_message")
    if sm is None or (isinstance(sm, str) and not sm.strip()):
        data["satisfaction_message"] = None
    elif isinstance(sm, str):
        data["satisfaction_message"] = sm.strip()
    else:
        data["satisfaction_message"] = str(sm).strip() or None

    if data["is_unsatisfiable"] and not data["satisfaction_message"]:
        data["is_clear"] = False
        data["clarification_question"] = (
            "This request appears to be out of scope or technically impossible. "
            "Please clarify or rephrase your intent."
        )

    resolved = normalize_resolved_dimensions(data.get("resolved_dimensions"))
    data["resolved_dimensions"] = resolved

    missing = normalize_missing_dimensions(
        data.get("missing_dimensions"),
        resolved=resolved,
    )
    if not missing:
        missing = missing_dimensions_from_resolved(resolved)
    data["missing_dimensions"] = missing

    ui = data.get("understood_intent")
    if ui is None or (isinstance(ui, str) and not ui.strip()):
        data["understood_intent"] = None
    elif isinstance(ui, str):
        data["understood_intent"] = ui.strip()
    else:
        data["understood_intent"] = str(ui).strip() or None

    if data["is_clear"]:
        if data["is_fully_satisfied"]:
            pass
        else:
            if missing:
                data["is_clear"] = False
            elif any(not resolved.get(dim) for dim in ("who", "what", "where")):
                data["is_clear"] = False
                data["missing_dimensions"] = missing_dimensions_from_resolved(resolved)
            elif not data["understood_intent"]:
                data["is_clear"] = False

    if data["is_clear"] and not data["is_fully_satisfied"]:
        candidate = readiness_candidate_text(
            data["understood_intent"],
            raw_intent,
            conversation or [],
            resolved,
        )
        readiness = assess_intent_readiness(candidate)
        if not readiness.ready:
            data["is_clear"] = False
            for dim in readiness.missing_dimensions:
                if dim not in data["missing_dimensions"]:
                    data["missing_dimensions"].append(dim)

    if (
        data["is_partially_satisfied"]
        and data["is_clear"]
        and not data["is_fully_satisfied"]
    ):
        if not data["satisfaction_message"]:
            data["is_clear"] = False
        elif not partial_satisfaction_prompted and not _partial_satisfaction_discussed(
            conversation
        ):
            data["is_clear"] = False
            data["clarification_question"] = (
                data["satisfaction_message"] + PARTIAL_SATISFACTION_PROCEED_SUFFIX
            )
        elif not data["understood_intent"]:
            data["is_clear"] = False
        elif data["understood_intent"].strip().lower() == raw_intent.strip().lower():
            data["is_clear"] = False
            data["clarification_question"] = (
                (data["satisfaction_message"] or "")
                + PARTIAL_SATISFACTION_PROCEED_SUFFIX
            )

    if data["is_partially_satisfied"] and not data["is_clear"]:
        if not str(data.get("clarification_question") or "").strip():
            if data["satisfaction_message"]:
                data["clarification_question"] = (
                    data["satisfaction_message"] + PARTIAL_SATISFACTION_PROCEED_SUFFIX
                )

    cq = data.get("clarification_question")
    if data["is_clear"]:
        if cq is None:
            data["clarification_question"] = None
        elif isinstance(cq, str):
            data["clarification_question"] = cq.strip() or None
        else:
            data["clarification_question"] = str(cq).strip() or None
    else:
        q = "" if cq is None else str(cq).strip()
        if not q:
            readiness = assess_intent_readiness(
                readiness_candidate_text(
                    data["understood_intent"],
                    raw_intent,
                    conversation or [],
                    resolved,
                )
            )
            q = clarification_question_for_missing(
                data["missing_dimensions"],
                readiness=readiness,
            )
        data["clarification_question"] = q or DEFAULT_CLARIFICATION_QUESTION
    return data


def validate_decomposition_scope(
    sub_intents: list[dict[str, Any]],
    *,
    satisfied_requirements_summary: str = "",
) -> list[dict[str, Any]]:
    """Drop sub-intent descriptions that only repeat already-satisfied requirements."""
    summary = satisfied_requirements_summary.strip().lower()
    if not summary:
        return sub_intents
    kept: list[dict[str, Any]] = []
    for item in sub_intents:
        desc = str(item.get("description", "")).strip()
        if not desc:
            continue
        desc_low = desc.lower()
        if desc_low in summary and len(desc_low) < len(summary):
            continue
        kept.append(item)
    return kept if kept else sub_intents


def filter_tasks_for_satisfied_requirements(
    tasks: list[dict[str, Any]],
    *,
    satisfied_requirements_summary: str = "",
) -> list[dict[str, Any]]:
    """Remove tasks whose descriptions appear to target already-satisfied requirements."""
    summary = satisfied_requirements_summary.strip().lower()
    if not summary:
        return tasks
    kept: list[dict[str, Any]] = []
    for task in tasks:
        desc = str(task.get("description", "")).lower()
        if not desc:
            kept.append(task)
            continue
        paths = extract_absolute_paths(desc)
        skip = False
        for path in paths:
            snippet = f"on {path.lower()}"
            if snippet in summary and desc in summary:
                skip = True
                break
        if not skip:
            kept.append(task)
    return kept


def validate_decomposition_response(data: dict[str, Any]) -> dict[str, Any]:
    for key in ("needs_decomposition", "sub_intents", "reasoning"):
        if key not in data:
            raise LLMParseError(f"Decomposition response missing required key: '{key}'")
    data["needs_decomposition"] = _coerce_bool(
        data["needs_decomposition"], "needs_decomposition"
    )
    subs = data["sub_intents"]
    if not isinstance(subs, list):
        raise LLMParseError("sub_intents must be a list.")
    if len(subs) > int(settings.MAX_SUB_INTENTS):
        raise LLMParseError("Decomposition returned too many sub-intents.")
    for item in subs:
        if not isinstance(item, dict) or "id" not in item or "description" not in item:
            raise LLMParseError("Each sub_intent must be a dict with id and description.")
        if not isinstance(item["id"], str) or not isinstance(item["description"], str):
            raise LLMParseError("sub_intent id and description must be strings.")
    if not data["needs_decomposition"] and len(subs) == 0:
        raise LLMParseError("needs_decomposition is false but sub_intents is empty.")
    if not data["needs_decomposition"] and len(subs) != 1:
        raise LLMParseError(
            "needs_decomposition is false but sub_intents must contain exactly one entry."
        )
    if not isinstance(data["reasoning"], str):
        raise LLMParseError("reasoning must be a string.")
    _raise_if_requires_user_input(data)
    return data


def validate_task_generation_response(data: dict[str, Any]) -> dict[str, Any]:
    if "tasks" not in data or "reasoning" not in data:
        raise LLMParseError("Task generation response missing required keys.")
    _raise_if_requires_user_input(data)
    tasks = data["tasks"]
    if not isinstance(tasks, list):
        raise LLMParseError("Task generation returned invalid tasks list.")
    if len(tasks) > int(settings.MAX_GENERATED_TASKS):
        raise LLMParseError("Task generation returned too many tasks.")
    if not isinstance(data["reasoning"], str):
        raise LLMParseError("reasoning must be a string.")
    for t in tasks:
        if not isinstance(t, dict):
            raise LLMParseError("Each task must be a dict.")
        for key in ("task_id", "description", "is_reversible", "rollback_description"):
            if key not in t:
                raise LLMParseError(f"Task missing required key: '{key}'")
        t["is_reversible"] = _coerce_bool(t["is_reversible"], "is_reversible")
        rb = t["rollback_description"]
        if rb is not None and not isinstance(rb, str):
            raise LLMParseError("rollback_description must be str or null.")
    return data


def validate_tool_mappings(
    data: dict[str, Any], *, expected_task_ids: set[str] | None = None
) -> dict[str, Any]:
    if "tool_mappings" not in data or "unmappable_tasks" not in data:
        raise LLMParseError("Tool mapping response missing tool_mappings or unmappable_tasks.")
    _raise_if_requires_user_input(data)
    mappings = data["tool_mappings"]
    unmappable = data["unmappable_tasks"]
    if not isinstance(mappings, list) or not isinstance(unmappable, list):
        raise LLMParseError("tool_mappings and unmappable_tasks must be lists.")
    registry = get_registry()
    allowed = set(registry.get_allowed_ids())
    seen_task_ids: set[str] = set()
    for mapping in mappings:
        if not isinstance(mapping, dict):
            raise LLMParseError("Each tool_mapping must be a dict.")
        for key in ("task_id", "tool_id", "arguments"):
            if key not in mapping:
                raise LLMParseError(f"Tool mapping missing required key: '{key}'")
        task_id = mapping["task_id"]
        if not isinstance(task_id, str) or not task_id:
            raise LLMParseError("Tool mapping task_id must be a non-empty string.")
        if task_id in seen_task_ids:
            raise SecurityError(f"Duplicate tool mapping for task '{task_id}'")
        seen_task_ids.add(task_id)
        tid = mapping["tool_id"]
        if tid not in allowed:
            raise UnmappableTaskError(
                [
                    {
                        "task_id": mapping["task_id"],
                        "reason": f"Tool '{tid}' is not whitelisted",
                    }
                ]
            )
        rb_tool = mapping.get("rollback_tool_id")
        if rb_tool is not None and rb_tool not in allowed:
            raise UnmappableTaskError(
                [
                    {
                        "task_id": mapping["task_id"],
                        "reason": f"Rollback tool '{rb_tool}' is not whitelisted",
                    }
                ]
            )
    if len(unmappable) > 0:
        raise UnmappableTaskError(unmappable)
    if expected_task_ids is not None and seen_task_ids != expected_task_ids:
        missing = sorted(expected_task_ids - seen_task_ids)
        unexpected = sorted(seen_task_ids - expected_task_ids)
        details: list[str] = []
        if missing:
            details.append(f"missing={missing}")
        if unexpected:
            details.append(f"unexpected={unexpected}")
        raise SecurityError("Tool mappings do not match planned tasks: " + ", ".join(details))
    return data


def _validate_argument_string(
    value: str,
    tool_id: str,
    *,
    skip_shell_metachar: bool = False,
) -> None:
    if value.startswith("-"):
        raise SecurityError(
            f"Argument value '{value}' cannot start with a dash to prevent flag injection."
        )
    if value.startswith("/"):
        if ".." in value:
            raise SecurityError(f"Path traversal attempt: {value}")
        if "\x00" in value:
            raise SecurityError(f"Null byte in path: {value}")
        try:
            _validate_sandbox_path(value)
        except SandboxViolationError as exc:
            raise SecurityError(str(exc)) from exc
    if skip_shell_metachar:
        if "\x00" in value:
            raise SecurityError(f"Null byte in acl_spec for tool '{tool_id}'")
        return
    for meta in SHELL_METACHARACTERS:
        if meta in value:
            raise SecurityError(
                f"Shell metacharacter in argument for tool '{tool_id}': {value[:100]}"
            )


def _sanitize_nested(value: Any, tool_id: str, key: str | None = None) -> None:
    if isinstance(value, str):
        skip = tool_id == "setfacl" and key == "acl_spec"
        _validate_argument_string(value, tool_id, skip_shell_metachar=skip)
    elif isinstance(value, dict):
        for nested_key, nested_value in value.items():
            _sanitize_nested(nested_value, tool_id, key=nested_key)
    elif isinstance(value, list):
        for item in value:
            _sanitize_nested(item, tool_id, key=key)


def sanitize_arguments(tool_id: str, arguments: dict[str, Any]) -> dict[str, Any]:
    for key, value in arguments.items():
        _sanitize_nested(value, tool_id, key=key)
    return arguments


def resolve_mapping_arguments(mapping: dict[str, Any]) -> None:
    """Resolve and mutate tool_mapping arguments (and rollback pre-state) in place."""
    tool_id = mapping["tool_id"]
    args, original_mode = resolve_tool_arguments(tool_id, mapping["arguments"])
    mapping["arguments"] = args
    rb_tool = mapping.get("rollback_tool_id")
    if isinstance(rb_tool, str) and mapping.get("rollback_arguments") is not None:
        rb_args = _inject_rollback_pre_state(
            tool_id,
            args,
            rb_tool,
            dict(mapping["rollback_arguments"]),
            original_mode=original_mode,
        )
        mapping["rollback_arguments"] = rb_args
    if mapping.get("rollback_arguments") is not None:
        rb_tool = mapping.get("rollback_tool_id")
        if isinstance(rb_tool, str):
            rb_args, _ = resolve_tool_arguments(
                rb_tool, dict(mapping["rollback_arguments"])
            )
            mapping["rollback_arguments"] = rb_args
