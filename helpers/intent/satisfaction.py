"""Deterministic helpers for intent satisfaction assessment."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from tools.path_metadata import (
    extract_absolute_paths,
    extract_paths,
    per_file_records_from_metadata,
)
from tools.permission_utils import user_has_effective_permission

_READ_RE = re.compile(r"\b(read|view)\b", re.IGNORECASE)
_WRITE_RE = re.compile(r"\b(write|modify|edit)\b", re.IGNORECASE)
_EXECUTE_RE = re.compile(r"\b(execute|run)\b", re.IGNORECASE)
_DENY_RE = re.compile(r"\b(deny|revoke|remove|disallow)\b", re.IGNORECASE)
_GRANT_RE = re.compile(r"\b(grant|allow|give|permit)\b", re.IGNORECASE)


@dataclass
class SatisfactionAssessment:
    fully_satisfied: bool
    partially_satisfied: bool
    satisfied_summary: str
    unsatisfied_summary: str


def _requested_permissions(text: str) -> list[str]:
    perms: list[str] = []
    if _READ_RE.search(text):
        perms.append("read")
    if _WRITE_RE.search(text):
        perms.append("write")
    if _EXECUTE_RE.search(text):
        perms.append("execute")
    if not perms:
        perms.append("read")
    return perms


def _is_deny_intent(text: str) -> bool:
    return bool(_DENY_RE.search(text)) and not _GRANT_RE.search(text)


def assess_satisfaction(
    text: str,
    path_records: list[dict[str, Any]],
    user_records: list[dict[str, Any]],
) -> SatisfactionAssessment:
    """Best-effort deterministic satisfaction check for common grant/deny cases."""
    # Default ACLs and future file permissions cannot be deterministically
    # verified against current directory permissions.
    if re.search(
        r"\b(default|new files?|new directories?|new folders?)\b",
        text,
        re.IGNORECASE,
    ):
        return SatisfactionAssessment(False, False, "", text.strip())

    if re.search(r"\b(only|just|exactly|except|other than)\b", text, re.IGNORECASE):
        return SatisfactionAssessment(False, False, "", text.strip())
    # Naive regex Cartesian product fails on compound intents with mixed allow/deny.
    has_grant = bool(_GRANT_RE.search(text))
    has_deny = bool(_DENY_RE.search(text))
    if has_grant and has_deny:
        return SatisfactionAssessment(False, False, "", text.strip())

    if any(rec.get("is_wildcard") for rec in path_records):
        return SatisfactionAssessment(False, False, "", text.strip())

    paths = extract_absolute_paths(text)
    if not paths or not path_records:
        return SatisfactionAssessment(False, False, "", text.strip())

    stat_records = per_file_records_from_metadata(path_records)

    users = {str(r.get("username", "")) for r in user_records if r.get("username")}
    user_groups: dict[str, set[str]] = {
        str(r["username"]): set(r.get("groups") or [])
        for r in user_records
        if r.get("username")
    }

    satisfied_parts: list[str] = []
    unsatisfied_parts: list[str] = []
    perms = _requested_permissions(text)
    deny = _is_deny_intent(text)

    for rec in stat_records:
        if not rec.get("exists"):
            unsatisfied_parts.append(
                f"Path {rec.get('path')} does not exist or is not accessible."
            )
            continue
        path = str(rec.get("path", ""))
        mode = str(rec.get("mode", ""))
        owner = str(rec.get("owner", ""))
        group = str(rec.get("group", ""))
        acl = str(rec.get("acl", ""))

        for user in users:
            groups = user_groups.get(user, set())
            for perm in perms:
                has_access = user_has_effective_permission(
                    user,
                    perm,
                    owner=owner,
                    group=group,
                    mode=mode,
                    acl=acl,
                    user_groups=groups,
                )
                label = f"{user} {perm} on {path}"
                if deny:
                    if not has_access:
                        satisfied_parts.append(f"{label} is already denied/absent.")
                    else:
                        unsatisfied_parts.append(f"{label} still needs to be denied.")
                else:
                    if has_access:
                        satisfied_parts.append(f"{label} is already granted.")
                    else:
                        unsatisfied_parts.append(f"{label} still needs to be granted.")

    if not satisfied_parts and not unsatisfied_parts:
        return SatisfactionAssessment(False, False, "", text.strip())

    fully = bool(satisfied_parts) and not unsatisfied_parts
    partial = bool(satisfied_parts) and bool(unsatisfied_parts)
    return SatisfactionAssessment(
        fully_satisfied=fully,
        partially_satisfied=partial,
        satisfied_summary="; ".join(satisfied_parts),
        unsatisfied_summary="; ".join(unsatisfied_parts) if unsatisfied_parts else "",
    )


def infer_display_action(text: str) -> str:
    """Infer a valid IntentAction string for display-only IRM snapshots."""
    low = text.lower()
    if _DENY_RE.search(low):
        return "deny"
    if re.search(r"\b(create|mkdir)\b", low):
        return "create"
    if re.search(r"\b(delete|remove)\b", low):
        return "delete"
    if re.search(r"\b(update|change|modify|chmod|chown|setfacl)\b", low):
        return "update"
    return "allow"


def infer_display_scope(text: str) -> list[dict[str, str]]:
    """Build valid scope entries from paths mentioned in text."""
    return [{"type": "path", "value": p} for p in extract_paths(text)]
