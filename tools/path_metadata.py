"""Extract paths from NL text and collect live filesystem metadata for LLM prompts."""

from __future__ import annotations

import glob
import os
import re
from collections.abc import Iterable
from typing import Any

from helpers.exceptions import SandboxViolationError
from tools.fs_tools import (
    _group_name,
    _mode_octal,
    _owner_name,
    _read_acl,
    _validate_allowed_path,
    _validate_sandbox_path,
)

_ABSOLUTE_PATH_RE = re.compile(r"/(?:[\w.-]+/)*[\w.-]+")
_WILDCARD_PATH_RE = re.compile(r"/(?:[\w.*?\[\]-]+/)*[\w.*?\[\]-]+")
_TRAILING_PUNCT = ".,;:!?)\"'"
_PERMISSION_TERMS = frozenset({
    "read", "write", "execute", "owner", "group", "user", "others",
    "r", "w", "x", "rw", "rwx", "rx", "wx",
})

WILDCARD_DISPLAY_LIMIT = 20

PathMetadata = dict[str, Any]


def _permission_slash_false_positive(text: str, start: int, path: str) -> bool:
    """True when *path* is permission shorthand like read/write, not a filesystem path."""
    if start <= 0:
        return False
    i = start - 1
    while i >= 0 and (text[i].isalnum() or text[i] in "_-"):
        i -= 1
    prefix = text[i + 1 : start].lower()
    if prefix not in _PERMISSION_TERMS:
        return False
    first_segment = path.lstrip("/").split("/")[0].lower()
    return first_segment in _PERMISSION_TERMS


def _drop_suffix_paths(paths: list[str]) -> list[str]:
    """Drop paths that are strict suffixes of another extracted path."""
    keep: list[str] = []
    for i, path in enumerate(paths):
        if any(
            j != i and other.endswith(path) and len(other) > len(path)
            for j, other in enumerate(paths)
        ):
            continue
        keep.append(path)
    return keep


def _is_glob_pattern(path: str) -> bool:
    return any(ch in path for ch in "*?[")


def _extract_paths_with_regex(
    text: str,
    pattern: re.Pattern[str],
    *,
    require_glob: bool = False,
) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for match in pattern.finditer(text):
        path = match.group(0).rstrip(_TRAILING_PUNCT)
        if not path:
            continue
        path = os.path.normpath(path)
        if require_glob and not _is_glob_pattern(path):
            continue
        if not require_glob and _is_glob_pattern(path):
            continue
        if path in seen:
            continue
        if _permission_slash_false_positive(text, match.start(), path):
            continue
        seen.add(path)
        out.append(path)
    return out


def extract_absolute_paths(text: str) -> list[str]:
    """Return deduplicated absolute paths found in *text*, in first-seen order."""
    return _drop_suffix_paths(_extract_paths_with_regex(text, _ABSOLUTE_PATH_RE))


def extract_paths(text: str) -> list[str]:
    """Return literal and wildcard absolute paths from *text*, in first-seen order."""
    candidates: list[tuple[int, str]] = []
    for pattern, require_glob in (
        (_ABSOLUTE_PATH_RE, False),
        (_WILDCARD_PATH_RE, True),
    ):
        for match in pattern.finditer(text):
            path = match.group(0).rstrip(_TRAILING_PUNCT)
            if not path:
                continue
            path = os.path.normpath(path)
            if require_glob and not _is_glob_pattern(path):
                continue
            if not require_glob and _is_glob_pattern(path):
                continue
            if _permission_slash_false_positive(text, match.start(), path):
                continue
            candidates.append((match.start(), path))
    candidates.sort(key=lambda item: item[0])
    wildcards = [p for _, p in candidates if _is_glob_pattern(p)]
    seen: set[str] = set()
    out: list[str] = []
    for _, path in candidates:
        if path in seen:
            continue
        if not _is_glob_pattern(path) and any(
            _is_glob_pattern(w) and w.startswith(path.rstrip("/"))
            for w in wildcards
        ):
            continue
        seen.add(path)
        out.append(path)
    return _drop_suffix_paths(out)


def _stat_path(resolved: str) -> PathMetadata:
    try:
        st = os.stat(resolved)
        acl_text = ""
        ok, acl_out, _, _ = _read_acl(resolved)
        if ok:
            acl_text = acl_out
        return {
            "path": resolved,
            "exists": True,
            "owner": _owner_name(st.st_uid),
            "group": _group_name(st.st_gid),
            "mode": _mode_octal(st.st_mode),
            "acl": acl_text,
            "error": None,
        }
    except OSError as exc:
        return {
            "path": resolved,
            "exists": False,
            "owner": "",
            "group": "",
            "mode": "",
            "acl": "",
            "error": str(exc),
        }


def _expand_glob_pattern(raw: str) -> PathMetadata:
    if ".." in raw:
        return {
            "path": raw,
            "exists": False,
            "is_wildcard": True,
            "files_covered": [],
            "total_count": 0,
            "error": "path traversal not allowed in wildcard patterns",
        }
    expanded: list[str] = []
    for match in sorted(glob.glob(raw)):
        try:
            expanded.append(str(_validate_allowed_path(match)))
        except SandboxViolationError:
            continue
    if not expanded:
        return {
            "path": raw,
            "exists": False,
            "is_wildcard": True,
            "files_covered": [],
            "total_count": 0,
            "error": "wildcard matched no files in sandbox",
        }
    return {
        "path": raw,
        "exists": True,
        "is_wildcard": True,
        "files_covered": expanded[:WILDCARD_DISPLAY_LIMIT],
        "total_count": len(expanded),
        "error": None,
    }


def collect_path_metadata(paths: Iterable[str]) -> list[PathMetadata]:
    """Stat sandboxed paths only; expand wildcards via glob; skip out-of-sandbox."""
    records: list[PathMetadata] = []
    seen: set[str] = set()
    for raw in paths:
        if raw in seen:
            continue
        seen.add(raw)
        if _is_glob_pattern(raw):
            try:
                _validate_allowed_path(raw)
            except SandboxViolationError:
                continue
            records.append(_expand_glob_pattern(raw))
            continue
        try:
            resolved = str(_validate_allowed_path(raw))
        except SandboxViolationError:
            continue
        records.append(_stat_path(resolved))
    return records


def authorized_paths_from_records(records: list[PathMetadata]) -> set[str]:
    """Concrete paths the LLM is authorised to target."""
    out: set[str] = set()
    for rec in records:
        if rec.get("is_wildcard"):
            out.update(str(p) for p in (rec.get("files_covered") or []))
        elif rec.get("exists"):
            out.add(str(rec.get("path", "")))
    return {p for p in out if p}


def per_file_records_from_metadata(records: list[PathMetadata]) -> list[PathMetadata]:
    """Flatten wildcard records into per-file stat records for lookups."""
    out: list[PathMetadata] = []
    for rec in records:
        if rec.get("is_wildcard"):
            for file_path in rec.get("files_covered") or []:
                out.append(_stat_path(str(file_path)))
        else:
            out.append(rec)
    return out


def format_out_of_sandbox_paths(all_paths: Iterable[str]) -> str:
    """Warn the LLM when intent paths fall outside SANDBOX_ROOT."""
    rejected: list[str] = []
    seen: set[str] = set()
    for raw in all_paths:
        if raw in seen:
            continue
        seen.add(raw)
        try:
            _validate_allowed_path(raw)
        except SandboxViolationError:
            rejected.append(raw)
    if not rejected:
        return ""

    from django.conf import settings

    roots = getattr(settings, "SANDBOX_ROOT", "") or ""
    test_dir = getattr(settings, "TEST_SANDBOX_DIR", "")
    lines = [
        "The following paths from the intent are OUTSIDE the execution sandbox — do NOT use them:",
    ]
    lines.extend(f"- {path} (rejected)" for path in rejected)
    lines.append(f"Allowed sandbox roots: {roots}")
    if test_dir:
        lines.append(f"Example valid test path: {test_dir}/test_file.txt")
    return "\n".join(lines) + "\n"


def _append_file_stat_lines(lines: list[str], rec: PathMetadata) -> None:
    lines.append(
        f"- {rec['path']}: exists=true, owner={rec['owner']}, "
        f"group={rec['group']}, mode={rec['mode']}"
    )
    acl = rec.get("acl") or ""
    if acl.strip():
        lines.append(f"  ACL (pre-change, for setfacl rollback):\n{acl.rstrip()}")


def format_path_metadata_block(records: list[PathMetadata]) -> str:
    """Render path metadata for injection into tool-mapping prompts."""
    if not records:
        return ""
    lines = [
        "Path metadata (live filesystem — use for tool selection):",
    ]
    has_wildcard = False
    for rec in records:
        if rec.get("is_wildcard"):
            has_wildcard = True
            total = int(rec.get("total_count") or 0)
            covered = rec.get("files_covered") or []
            if not rec.get("exists") or total == 0:
                err = rec.get("error") or "wildcard matched no files"
                lines.append(f"- {rec['path']}: wildcard, exists=false, error={err}")
                continue
            lines.append(
                f"Wildcard matched {total} files. "
                f"Only the first {WILDCARD_DISPLAY_LIMIT} are listed below: "
                f"{', '.join(covered)}"
            )
            if total > WILDCARD_DISPLAY_LIMIT:
                lines.append(
                    f"  NOTE: {total - WILDCARD_DISPLAY_LIMIT} additional match(es) "
                    f"are OUT OF SCOPE — do not generate tasks for them."
                )
            for file_path in covered:
                file_rec = _stat_path(str(file_path))
                if file_rec.get("exists"):
                    _append_file_stat_lines(lines, file_rec)
        elif rec.get("exists"):
            _append_file_stat_lines(lines, rec)
        else:
            err = rec.get("error") or "unknown error"
            lines.append(f"- {rec['path']}: exists=false, error={err}")
    if has_wildcard:
        lines.append(
            f"These {WILDCARD_DISPLAY_LIMIT} files (when listed above) are the EXACT files "
            "you are authorised to generate tasks for. "
            "Do not generate tasks for any files not in this list."
        )
    lines.append(
        "If the intent subject matches the EXACT owner name, use chmod (not setfacl u:subject:)."
    )
    lines.append(
        "If the intent subject matches the EXACT owning group name, use chmod who:group (not setfacl g:group:)."
    )
    lines.append(
        "CRITICAL: If the intent subject is a specifically named user or group (e.g., 'devs', 'alice') that differs from the owner/owning group, you MUST use setfacl. chmod CANNOT target specific non-owning users or groups."
    )
    lines.append(
        "When path metadata shows subject == owner, map permission changes to chmod."
    )
    lines.append(
        "Use setfacl mask only when named-entry changes alone cannot satisfy the intent."
    )
    lines.append(
        "For partial permission changes, use chmod or setfacl; do not guess a new octal mode."
    )
    lines.append(
        "Change only associated files and reverify the conditions are satisfied. "
    )
    lines.append(
        "Rollback must restore pre-change state using path metadata above: "
        "chmod rollback uses mode=<mode>; chown rollback uses owner=<owner>, group=<group>; "
        "setfacl rollback uses replace_entire_acl=true with acl_spec=<ACL text>."
    )
    return "\n".join(lines) + "\n"
