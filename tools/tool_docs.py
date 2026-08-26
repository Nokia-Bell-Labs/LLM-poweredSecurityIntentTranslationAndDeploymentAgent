"""Canonical tool manifest — loaded from YAML and seeded into ChromaDB."""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypedDict

import yaml
from django.core.exceptions import ImproperlyConfigured

_DOCS_PATH = Path(__file__).resolve().parent / "tool_docs.yaml"
_manifest_cache: dict[str, dict[str, Any]] | None = None
_docs_cache: dict[str, str] | None = None

KNOWN_INVOKE_KINDS = frozenset({"chmod", "chown", "setfacl", "getfacl"})

_ROLLBACK_PAIRING_GUIDE = (
    "Rollback pairing: chmod→chmod (mode = pre-change octal), "
    "chown→chown (owner/group = pre-change values), "
    "setfacl→setfacl (replace_entire_acl=true, acl_spec = pre-change ACL text)."
)


class InvokeSpec(TypedDict, total=False):
    kind: str
    snapshot: list[str]


class PreprocessSpec(TypedDict, total=False):
    resolver: str


class RollbackSpec(TypedDict, total=False):
    injector: str


class ToolManifestEntry(TypedDict):
    description: str
    selection_guide: str
    args_order: list[str]
    llm_only_args: list[str]
    preprocess: PreprocessSpec
    rollback: RollbackSpec
    invoke: InvokeSpec


def _parse_string_list(value: Any, *, field: str, tool_id: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"Tool {tool_id!r} {field} must be a list of strings")
    return list(value)


def _parse_manifest_entry(tool_id: str, raw: Any) -> ToolManifestEntry:
    if not isinstance(raw, dict):
        raise ValueError(
            f"Tool {tool_id!r} in {_DOCS_PATH} must be a mapping with "
            "description, args_order, and invoke"
        )
    description = raw.get("description")
    selection_guide = raw.get("selection_guide")
    args_order = raw.get("args_order")
    invoke = raw.get("invoke")
    if not isinstance(description, str) or not description.strip():
        raise ValueError(f"Tool {tool_id!r} missing non-empty description")
    if not isinstance(selection_guide, str) or not selection_guide.strip():
        raise ValueError(f"Tool {tool_id!r} missing non-empty selection_guide")
    if not isinstance(args_order, list) or not args_order:
        raise ValueError(f"Tool {tool_id!r} missing non-empty args_order")
    if not all(isinstance(name, str) and name for name in args_order):
        raise ValueError(f"Tool {tool_id!r} args_order must be non-empty strings")
    if not isinstance(invoke, dict):
        raise ValueError(f"Tool {tool_id!r} missing invoke mapping")
    kind = invoke.get("kind")
    if not isinstance(kind, str) or kind not in KNOWN_INVOKE_KINDS:
        raise ValueError(
            f"Tool {tool_id!r} invoke.kind must be one of "
            f"{sorted(KNOWN_INVOKE_KINDS)}"
        )
    snapshot = _parse_string_list(
        invoke.get("snapshot", []), field="invoke.snapshot", tool_id=tool_id
    )

    preprocess_raw = raw.get("preprocess") or {}
    if not isinstance(preprocess_raw, dict):
        raise ValueError(f"Tool {tool_id!r} preprocess must be a mapping")
    resolver = preprocess_raw.get("resolver")
    if resolver is not None and not isinstance(resolver, str):
        raise ValueError(f"Tool {tool_id!r} preprocess.resolver must be a string")

    rollback_raw = raw.get("rollback") or {}
    if not isinstance(rollback_raw, dict):
        raise ValueError(f"Tool {tool_id!r} rollback must be a mapping")
    injector = rollback_raw.get("injector")
    if injector is not None and not isinstance(injector, str):
        raise ValueError(f"Tool {tool_id!r} rollback.injector must be a string")

    llm_only_args = _parse_string_list(
        raw.get("llm_only_args"), field="llm_only_args", tool_id=tool_id
    )
    for arg_name in llm_only_args:
        if arg_name in args_order:
            raise ValueError(
                f"Tool {tool_id!r} llm_only_args must not overlap args_order"
            )

    entry: ToolManifestEntry = {
        "description": description.rstrip("\n"),
        "selection_guide": selection_guide.rstrip("\n"),
        "args_order": list(args_order),
        "llm_only_args": llm_only_args,
        "preprocess": {},
        "rollback": {},
        "invoke": {"kind": kind, "snapshot": snapshot},
    }
    if resolver:
        entry["preprocess"] = {"resolver": resolver}
    if injector:
        entry["rollback"] = {"injector": injector}
    return entry


def load_tool_manifest(*, reload: bool = False) -> dict[str, ToolManifestEntry]:
    """Load the full tool manifest from YAML, with in-process caching."""
    global _manifest_cache, _docs_cache
    if _manifest_cache is not None and not reload:
        return _manifest_cache

    with _DOCS_PATH.open(encoding="utf-8") as f:
        raw: Any = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in {_DOCS_PATH}")

    manifest: dict[str, ToolManifestEntry] = {}
    for tool_id, entry in raw.items():
        if not isinstance(tool_id, str):
            raise ValueError(f"Invalid tool id {tool_id!r} in {_DOCS_PATH}")
        manifest[tool_id] = _parse_manifest_entry(tool_id, entry)

    _manifest_cache = manifest
    _docs_cache = None
    return manifest


def load_tool_docs(*, reload: bool = False) -> dict[str, str]:
    """Load LLM-facing description text only (for RAG and prompts)."""
    global _docs_cache
    if _docs_cache is not None and not reload:
        return _docs_cache

    manifest = load_tool_manifest(reload=reload)
    _docs_cache = {tool_id: entry["description"] for tool_id, entry in manifest.items()}
    return _docs_cache


def get_args_order(tool_id: str) -> tuple[str, ...] | None:
    entry = load_tool_manifest().get(tool_id)
    if entry is None:
        return None
    return tuple(entry["args_order"])


def get_invoke_spec(tool_id: str) -> InvokeSpec | None:
    entry = load_tool_manifest().get(tool_id)
    if entry is None:
        return None
    return dict(entry["invoke"])


def get_preprocess_resolver(tool_id: str) -> str | None:
    entry = load_tool_manifest().get(tool_id)
    if entry is None:
        return None
    return entry.get("preprocess", {}).get("resolver")


def get_rollback_injector(tool_id: str) -> str | None:
    entry = load_tool_manifest().get(tool_id)
    if entry is None:
        return None
    return entry.get("rollback", {}).get("injector")


def get_selection_guide(tool_id: str) -> str | None:
    entry = load_tool_manifest().get(tool_id)
    if entry is None:
        return None
    return entry["selection_guide"]


def build_tool_selection_guide() -> str:
    """Build the tool-selection prompt block from manifest selection guides."""
    manifest = load_tool_manifest()
    lines = [
        "Tool selection rules (follow when planning tasks and mapping tools):",
        "",
    ]
    for index, tool_id in enumerate(DEFAULT_ALLOWED, start=1):
        guide = manifest[tool_id]["selection_guide"].strip()
        lines.append(f"{index}. {guide}")
        lines.append("")
    lines.append(_ROLLBACK_PAIRING_GUIDE)
    return "\n".join(lines).rstrip() + "\n"


def validate_tool_manifest() -> None:
    """Fail startup when the manifest is missing required fields or unknown kinds."""
    from tools.argument_resolvers import RESOLVERS, ROLLBACK_INJECTORS

    manifest = load_tool_manifest(reload=True)
    if not manifest:
        raise ImproperlyConfigured("tool_docs.yaml must define at least one tool")
    for tool_id, entry in manifest.items():
        if not entry["description"].startswith(f"[{tool_id}]:"):
            raise ImproperlyConfigured(
                f"Tool {tool_id!r} description must start with '[{tool_id}]:'"
            )
        if not entry["selection_guide"].strip():
            raise ImproperlyConfigured(f"Tool {tool_id!r} must declare selection_guide")
        if not entry["args_order"]:
            raise ImproperlyConfigured(f"Tool {tool_id!r} must declare args_order")
        kind = entry["invoke"].get("kind")
        if kind not in KNOWN_INVOKE_KINDS:
            raise ImproperlyConfigured(
                f"Tool {tool_id!r} has unknown invoke.kind: {kind!r}"
            )
        resolver = entry.get("preprocess", {}).get("resolver")
        if resolver and resolver not in RESOLVERS:
            raise ImproperlyConfigured(
                f"Tool {tool_id!r} has unknown preprocess.resolver: {resolver!r}"
            )
        injector = entry.get("rollback", {}).get("injector")
        if injector and injector not in ROLLBACK_INJECTORS:
            raise ImproperlyConfigured(
                f"Tool {tool_id!r} has unknown rollback.injector: {injector!r}"
            )


def get_tool_doc(tool_id: str) -> str | None:
    return load_tool_docs().get(tool_id)


def get_all_tool_docs() -> list[dict[str, str]]:
    """Return all tool docs in the shape used by vector-store query results."""
    return [
        {"tool_id": tool_id, "content": content}
        for tool_id, content in load_tool_docs().items()
    ]


def _tool_docs_proxy() -> dict[str, str]:
    return load_tool_docs()


class _ToolDocsProxy:
    """Backward-compatible dict-like access to loaded tool docs."""

    def keys(self):
        return _tool_docs_proxy().keys()

    def values(self):
        return _tool_docs_proxy().values()

    def items(self):
        return _tool_docs_proxy().items()

    def __getitem__(self, key: str) -> str:
        return _tool_docs_proxy()[key]

    def __iter__(self):
        return iter(_tool_docs_proxy())

    def __len__(self) -> int:
        return len(_tool_docs_proxy())

    def get(self, key: str, default: str | None = None) -> str | None:
        return _tool_docs_proxy().get(key, default)


TOOL_DOCS = _ToolDocsProxy()
DEFAULT_ALLOWED = sorted(load_tool_manifest().keys())
