"""Deterministic checks that an intent is actionable before pipeline execution."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from helpers.exceptions import SandboxViolationError
from tools.fs_tools import _validate_sandbox_path
from tools.path_metadata import collect_path_metadata, extract_absolute_paths, extract_paths

_DIMENSIONS = ("who", "what", "where")
_RELATIVE_FILE_RE = re.compile(
    r"(?<![/\w])([\w.-]+\.(?:txt|csv|json|xml|yaml|yml|log|conf|cfg|ini|sh|py|md|html|htm|pdf|doc|docx))\b",
    re.IGNORECASE,
)
_FS_TARGET_KEYWORDS = re.compile(
    r"\b(file|files|directory|directories|folder|folders|path|paths)\b",
    re.IGNORECASE,
)
_NO_ACTION_RE = re.compile(
    r"^(do\s+nothing|no\s+action\s+required|no\s+changes?\s+(needed|required))\.?$",
    re.IGNORECASE,
)


@dataclass
class ReadinessResult:
    ready: bool
    question: str | None = None
    missing_dimensions: list[str] = field(default_factory=list)


def empty_resolved_dimensions() -> dict[str, str | None]:
    return {dim: None for dim in _DIMENSIONS}


def normalize_resolved_dimensions(raw: Any) -> dict[str, str | None]:
    out = empty_resolved_dimensions()
    if not isinstance(raw, dict):
        return out
    for dim in _DIMENSIONS:
        value = raw.get(dim)
        if value is None:
            out[dim] = None
        elif isinstance(value, str):
            stripped = value.strip()
            out[dim] = stripped or None
        else:
            text = str(value).strip()
            out[dim] = text or None
    return out


def normalize_missing_dimensions(
    raw: Any,
    *,
    resolved: dict[str, str | None] | None = None,
) -> list[str]:
    missing: list[str] = []
    if isinstance(raw, list):
        for item in raw:
            dim = str(item).strip().lower()
            if dim in _DIMENSIONS and dim not in missing:
                missing.append(dim)
    if resolved:
        for dim in _DIMENSIONS:
            if not resolved.get(dim) and dim not in missing:
                missing.append(dim)
    return missing


def intent_implies_filesystem_target(text: str) -> bool:
    """Return True when the intent appears to target a filesystem resource."""
    if extract_paths(text):
        return True
    if _RELATIVE_FILE_RE.search(text):
        return True
    if _FS_TARGET_KEYWORDS.search(text):
        return True
    return False


def is_no_action_sentinel(text: str | None) -> bool:
    return bool(text and _NO_ACTION_RE.match(text.strip()))


def readiness_candidate_text(
    understood_intent: str | None,
    raw_intent: str,
    conversation: list[dict[str, Any]],
    resolved: dict[str, str | None] | None,
) -> str:
    """Full consolidated intent for readiness checks — never a bare no-action sentinel."""
    if is_no_action_sentinel(understood_intent):
        return consolidate_intent_text(raw_intent, conversation, resolved)
    return understood_intent or consolidate_intent_text(
        raw_intent, conversation, resolved
    )


def can_accept_empty_tasks(
    sub_intent_description: str,
    path_records: list[dict[str, Any]],
    llm_tasks: list[dict],
    scoped_tasks: list[dict],
) -> bool:
    """True only when an empty task list is trustworthy, not a missed error."""
    if scoped_tasks:
        return False
    if llm_tasks:
        return False
    paths = extract_paths(sub_intent_description)
    if not paths:
        if intent_implies_filesystem_target(sub_intent_description):
            return False
        return True
    if not path_records:
        return False
    for rec in path_records:
        if rec.get("is_wildcard"):
            if int(rec.get("total_count") or 0) == 0:
                return False
            continue
        if not rec.get("exists"):
            return False
    return True


def consolidate_intent_text(
    raw_intent: str,
    conversation: list[dict[str, Any]],
    resolved_dimensions: dict[str, str | None] | None = None,
) -> str:
    """Build a single candidate intent string from raw text, conversation, and state."""
    parts: list[str] = [raw_intent.strip()]
    for message in conversation:
        if message.get("role") == "user":
            content = str(message.get("content", "")).strip()
            if content:
                parts.append(content)
    if resolved_dimensions:
        resolved_bits = [
            f"{dim}={resolved_dimensions[dim]}"
            for dim in _DIMENSIONS
            if resolved_dimensions.get(dim)
        ]
        if resolved_bits:
            parts.append("Resolved: " + ", ".join(resolved_bits))
    return " ".join(parts)


def missing_dimensions_from_resolved(
    resolved: dict[str, str | None],
) -> list[str]:
    return [dim for dim in _DIMENSIONS if not resolved.get(dim)]


def clarification_question_for_missing(
    missing: list[str],
    *,
    readiness: ReadinessResult | None = None,
) -> str:
    if readiness and readiness.question:
        return readiness.question

    labels = {
        "who": "who this applies to (user, group, or everyone)",
        "what": "the permission change (read, write, execute, or combination)",
        "where": "the full absolute filesystem path (starting with /)",
    }
    if not missing:
        return (
            "Please clarify your intent: specify the user or group, the path, "
            "and the desired access."
        )
    if len(missing) == 1:
        dim = missing[0]
        return f"Please specify {labels.get(dim, dim)}."
    joined = ", ".join(labels.get(dim, dim) for dim in missing[:-1])
    last = labels.get(missing[-1], missing[-1])
    return f"Please specify {joined}, and {last}."


def _sandbox_hint() -> str:
    from django.conf import settings

    roots = getattr(settings, "SANDBOX_ROOT", "") or ""
    test_dir = getattr(settings, "TEST_SANDBOX_DIR", "")
    if test_dir:
        return f" Allowed sandbox roots: {roots}. Example: {test_dir}/test_file.txt"
    if roots:
        return f" Allowed sandbox roots: {roots}."
    return ""


def assess_intent_readiness(text: str) -> ReadinessResult:
    """Verify filesystem intents have sandboxed absolute paths that exist."""
    if not intent_implies_filesystem_target(text):
        return ReadinessResult(ready=True)

    paths = extract_paths(text)
    if not paths:
        hint = _sandbox_hint()
        return ReadinessResult(
            ready=False,
            missing_dimensions=["where"],
            question=(
                "What is the full absolute path to the file or directory"
                f" (e.g. starting with /)?{hint}"
            ),
        )

    for raw_path in paths:
        try:
            _validate_sandbox_path(raw_path)
        except SandboxViolationError:
            hint = _sandbox_hint()
            return ReadinessResult(
                ready=False,
                missing_dimensions=["where"],
                question=(
                    f"The path '{raw_path}' is outside the allowed execution sandbox."
                    f"{hint}"
                ),
            )

    records = collect_path_metadata(paths)
    checked = {str(rec.get("path", "")) for rec in records}
    for raw_path in paths:
        if any(ch in raw_path for ch in "*?["):
            continue
        try:
            resolved = str(_validate_sandbox_path(raw_path))
        except SandboxViolationError:
            continue
        if resolved not in checked:
            records.append(
                {
                    "path": resolved,
                    "exists": False,
                    "error": "path not accessible in sandbox",
                }
            )

    for rec in records:
        if rec.get("is_wildcard"):
            if int(rec.get("total_count") or 0) == 0:
                path = str(rec.get("path", ""))
                err = rec.get("error") or "wildcard matched no files"
                hint = _sandbox_hint()
                return ReadinessResult(
                    ready=False,
                    missing_dimensions=["where"],
                    question=(
                        f"The wildcard pattern '{path}' matched no files ({err}). "
                        f"Please provide a valid pattern or explicit path.{hint}"
                    ),
                )
            continue
        if rec.get("exists"):
            continue
        path = str(rec.get("path", ""))
        err = rec.get("error") or "no such file or directory"
        hint = _sandbox_hint()
        return ReadinessResult(
            ready=False,
            missing_dimensions=["where"],
            question=(
                f"The path '{path}' does not exist ({err}). "
                f"Please provide the correct absolute path.{hint}"
            ),
        )

    return ReadinessResult(ready=True)
