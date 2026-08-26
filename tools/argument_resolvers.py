"""Named argument resolvers and rollback injectors driven by the tool manifest."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from helpers.exceptions import LLMParseError
from tools.permission_utils import (
    apply_acl_changes,
    apply_chmod_changes,
    apply_chmod_changes_symbolic,
    prune_unnecessary_mask_changes,
    read_current_acl,
    read_current_mode,
    read_current_owner_group,
)
from tools.tool_docs import get_preprocess_resolver, get_rollback_injector

ResolverFn = Callable[[dict[str, Any]], tuple[dict[str, Any], str | None]]
RollbackInjectorFn = Callable[
    [dict[str, Any], dict[str, Any], str | None], dict[str, Any]
]


def _validate_change_list(changes: Any, field: str) -> list[dict[str, Any]]:
    if not isinstance(changes, list) or len(changes) == 0:
        raise LLMParseError(f"{field} must be a non-empty list.")
    out: list[dict[str, Any]] = []
    for item in changes:
        if not isinstance(item, dict):
            raise LLMParseError(f"Each {field} entry must be an object.")
        out.append(item)
    return out


def _resolve_chmod_permission_changes(
    arguments: dict[str, Any],
) -> tuple[dict[str, Any], str | None]:
    args = dict(arguments)
    changes = args.get("permission_changes")
    if not changes:
        return args, None

    path = args.get("path")
    if not isinstance(path, str) or not path.strip():
        raise LLMParseError("chmod permission_changes requires a path.")
    validated = _validate_change_list(changes, "permission_changes")
    current = read_current_mode(path)
    original_mode = current

    symbolic_mode = apply_chmod_changes_symbolic(validated)
    if symbolic_mode:
        args["mode"] = symbolic_mode
    else:
        args["mode"] = apply_chmod_changes(current, validated)

    args.pop("permission_changes", None)
    return args, original_mode


def _resolve_setfacl_acl_changes(
    arguments: dict[str, Any],
) -> tuple[dict[str, Any], str | None]:
    args = dict(arguments)
    changes = args.get("acl_changes")
    if not changes:
        return args, None

    path = args.get("path")
    if not isinstance(path, str) or not path.strip():
        raise LLMParseError("setfacl acl_changes requires a path.")
    validated = _validate_change_list(changes, "acl_changes")
    validated = prune_unnecessary_mask_changes(path, validated)
    if not validated:
        raise LLMParseError("setfacl acl_changes produced no changes after pruning.")
    args["acl_spec"] = apply_acl_changes(path, validated)
    args.pop("acl_changes", None)
    return args, None


def _inject_chmod_rollback(
    primary_args: dict[str, Any],
    rb_args: dict[str, Any],
    *,
    original_mode: str | None,
) -> dict[str, Any]:
    path = primary_args.get("path")
    if not isinstance(path, str) or not path.strip():
        return rb_args
    out = dict(rb_args)
    out["path"] = path
    mode = original_mode
    if mode is None:
        try:
            mode = read_current_mode(path)
        except OSError:
            mode = out.get("mode")
    if mode:
        out["mode"] = mode
    return out


def _inject_chown_rollback(
    primary_args: dict[str, Any],
    rb_args: dict[str, Any],
    *,
    original_mode: str | None,
) -> dict[str, Any]:
    _ = original_mode
    path = primary_args.get("path")
    if not isinstance(path, str) or not path.strip():
        return rb_args
    out = dict(rb_args)
    out["path"] = path
    try:
        owner, group = read_current_owner_group(path)
        out["owner"] = owner
        out["group"] = group
    except OSError:
        pass
    return out


def _inject_setfacl_rollback(
    primary_args: dict[str, Any],
    rb_args: dict[str, Any],
    *,
    original_mode: str | None,
) -> dict[str, Any]:
    _ = original_mode
    path = primary_args.get("path")
    if not isinstance(path, str) or not path.strip():
        return rb_args
    out = dict(rb_args)
    out["path"] = path
    try:
        out["acl_spec"] = read_current_acl(path)
        out["replace_entire_acl"] = "true"
    except OSError:
        pass
    return out


RESOLVERS: dict[str, ResolverFn] = {
    "chmod_permission_changes": _resolve_chmod_permission_changes,
    "setfacl_acl_changes": _resolve_setfacl_acl_changes,
}

ROLLBACK_INJECTORS: dict[str, RollbackInjectorFn] = {
    "chmod_rollback": _inject_chmod_rollback,
    "chown_rollback": _inject_chown_rollback,
    "setfacl_rollback": _inject_setfacl_rollback,
}


def resolve_tool_arguments(
    tool_id: str, arguments: dict[str, Any]
) -> tuple[dict[str, Any], str | None]:
    """Resolve LLM delta arguments into executable tool arguments."""
    resolver_name = get_preprocess_resolver(tool_id)
    if resolver_name is None:
        return dict(arguments), None
    resolver = RESOLVERS.get(resolver_name)
    if resolver is None:
        raise LLMParseError(f"Unknown preprocess resolver for '{tool_id}': {resolver_name}")
    return resolver(arguments)


def inject_rollback_pre_state(
    primary_tool: str,
    primary_args: dict[str, Any],
    rb_tool: str,
    rb_args: dict[str, Any],
    *,
    original_mode: str | None = None,
) -> dict[str, Any]:
    """Fill rollback arguments with authoritative pre-change filesystem state."""
    injector_name = get_rollback_injector(rb_tool)
    if injector_name is None:
        path = primary_args.get("path")
        if isinstance(path, str) and path.strip():
            out = dict(rb_args)
            out["path"] = path
            return out
        return rb_args
    injector = ROLLBACK_INJECTORS.get(injector_name)
    if injector is None:
        raise LLMParseError(
            f"Unknown rollback injector for '{rb_tool}': {injector_name}"
        )
    if primary_tool != rb_tool:
        path = primary_args.get("path")
        if isinstance(path, str) and path.strip():
            out = dict(rb_args)
            out["path"] = path
            return out
        return rb_args
    return injector(primary_args, rb_args, original_mode=original_mode)
