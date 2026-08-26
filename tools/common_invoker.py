"""YAML-manifest-driven common tool invoker with sandbox path enforcement."""

from __future__ import annotations

import grp
import os
import pwd
import re
from typing import Any

from helpers.exceptions import SandboxViolationError
from tools.fs_tools import (
    ToolResult,
    _group_name,
    _mode_octal,
    _open_allowed_fd,
    _owner_name,
    _read_acl_fd,
    _result,
    _run,
)
from tools.tool_docs import get_invoke_spec

_SYMBOLIC_MODE_RE = re.compile(r"^([ugoa]+[-+=][rwxXst]+)(,[ugoa]+[-+=][rwxXst]+)*$")


def _coerce_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).lower().strip() in ("true", "1", "yes")


def _build_snapshot(
    *,
    display_path: str,
    fd: int,
    snapshot_fields: list[str],
    acl_out: str = "",
) -> dict[str, Any]:
    snapshot: dict[str, Any] = {"path": display_path}
    if not snapshot_fields:
        return snapshot

    st = os.fstat(fd)
    for field in snapshot_fields:
        if field == "mode":
            snapshot["original_mode"] = _mode_octal(st.st_mode)
        elif field == "owner":
            snapshot["original_owner"] = _owner_name(st.st_uid)
        elif field == "group":
            snapshot["original_group"] = _group_name(st.st_gid)
        elif field == "acl":
            snapshot["original_acl"] = acl_out
    return snapshot


def _invoke_chmod(
    *, path: str, mode: str, snapshot_fields: list[str] | None = None
) -> ToolResult:
    fields = snapshot_fields or ["mode"]
    try:
        with _open_allowed_fd(path) as (fd, display_path):
            snapshot = _build_snapshot(
                display_path=display_path, fd=fd, snapshot_fields=fields
            )
            if _SYMBOLIC_MODE_RE.fullmatch(mode):
                return _result(
                    *_run(
                        ["chmod", mode, f"/proc/self/fd/{fd}"],
                        pass_fds=(fd,),
                    ),
                    snapshot,
                )
            try:
                numeric_mode = int(mode, 8)
            except ValueError:
                return _result(False, "", "", f"Invalid octal mode: {mode}", snapshot)
            if not 0 <= numeric_mode <= 0o7777 or not re.fullmatch(r"[0-7]{3,4}", mode):
                return _result(False, "", "", f"Invalid octal mode: {mode}", snapshot)
            os.fchmod(fd, numeric_mode)
            return _result(True, "", "", None, snapshot)
    except (OSError, SandboxViolationError) as exc:
        return _result(False, "", "", str(exc), {})


def _invoke_chown(
    *,
    path: str,
    owner: str = "",
    group: str = "",
    snapshot_fields: list[str] | None = None,
) -> ToolResult:
    fields = snapshot_fields or ["owner", "group"]
    try:
        with _open_allowed_fd(path) as (fd, display_path):
            snapshot = _build_snapshot(
                display_path=display_path, fd=fd, snapshot_fields=fields
            )
            uid = pwd.getpwnam(owner).pw_uid if owner else -1
            gid = grp.getgrnam(group).gr_gid if group else -1
            os.fchown(fd, uid, gid)
            return _result(True, "", "", None, snapshot)
    except (OSError, KeyError, SandboxViolationError) as exc:
        return _result(False, "", "", str(exc), {})


def _invoke_setfacl(
    *,
    path: str,
    acl_spec: str,
    replace_entire_acl: str = "false",
    snapshot_fields: list[str] | None = None,
) -> ToolResult:
    fields = snapshot_fields or ["acl"]
    try:
        with _open_allowed_fd(path) as (fd, display_path):
            fd_path = f"/proc/self/fd/{fd}"
            ok, acl_out, acl_err, acl_error = _read_acl_fd(fd)
            snapshot = _build_snapshot(
                display_path=display_path,
                fd=fd,
                snapshot_fields=fields,
                acl_out=acl_out,
            )
            if not ok:
                return _result(False, acl_out, acl_err, acl_error, snapshot)
            if _coerce_bool(replace_entire_acl):
                result = _run(
                    ["setfacl", "--set-file=-", fd_path],
                    input_text=acl_spec,
                    pass_fds=(fd,),
                )
            else:
                result = _run(
                    ["setfacl", "-m", acl_spec, fd_path], pass_fds=(fd,)
                )
            return _result(*result, snapshot)
    except (OSError, SandboxViolationError) as exc:
        return _result(False, "", "", str(exc), {})


def _invoke_getfacl(
    *, path: str, snapshot_fields: list[str] | None = None
) -> ToolResult:
    _ = snapshot_fields
    try:
        with _open_allowed_fd(path) as (fd, _):
            success, stdout, stderr, error = _read_acl_fd(fd)
            return _result(success, stdout, stderr, error, {})
    except (OSError, SandboxViolationError) as exc:
        return _result(False, "", "", str(exc), {})


_INVOKE_BY_KIND = {
    "chmod": _invoke_chmod,
    "chown": _invoke_chown,
    "setfacl": _invoke_setfacl,
    "getfacl": _invoke_getfacl,
}


def invoke(tool_id: str, **kwargs: Any) -> ToolResult:
    """Dispatch a whitelisted tool by manifest invoke.kind."""
    spec = get_invoke_spec(tool_id)
    if spec is None:
        return _result(False, "", "", f"Unknown tool: {tool_id}", {})
    kind = spec.get("kind")
    handler = _INVOKE_BY_KIND.get(kind or "")
    if handler is None:
        return _result(False, "", "", f"Unknown invoke kind: {kind!r}", {})
    snapshot_fields = list(spec.get("snapshot") or [])
    return handler(snapshot_fields=snapshot_fields, **kwargs)
