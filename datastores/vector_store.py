from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any

import chromadb
from django.conf import settings

logger = logging.getLogger(__name__)

_client: Any = None

COLLECTION_TOOLS = "tools"
COLLECTION_FEW_SHOTS = "few_shots"
COLLECTION_POLICIES = "fs_policies"

OBSOLETE_TOOL_IDS = (
    "chmod_restore",
    "chown_restore",
    "setfacl_restore",
    "groupadd",
    "groupdel",
    "usermod_addgroup",
    "usermod_removegroup",
)


@dataclass
class ToolSyncResult:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)


def _content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def get_chroma_client() -> Any:
    global _client
    if _client is None:
        _client = chromadb.HttpClient(
            host=settings.CHROMA_HOST,
            port=int(settings.CHROMA_PORT),
        )
        logger.info("ChromaDB client initialized.")
    return _client


def add_tool_document(tool_id: str, content: str, metadata: dict) -> None:
    col = get_chroma_client().get_or_create_collection(COLLECTION_TOOLS)
    col.upsert(ids=[tool_id], documents=[content], metadatas=[metadata])


def _existing_tool_state(col: Any) -> dict[str, dict[str, Any]]:
    """Map tool_id -> {content, content_hash} for all rows in the tools collection."""
    existing = col.get(include=["documents", "metadatas"])
    ids = existing.get("ids") or []
    documents = existing.get("documents") or []
    metadatas = existing.get("metadatas") or []

    state: dict[str, dict[str, Any]] = {}
    for i, tool_id in enumerate(ids):
        doc = documents[i] if i < len(documents) else ""
        meta = metadatas[i] if i < len(metadatas) else {}
        meta = meta or {}
        old_hash = meta.get("content_hash")
        if not old_hash and doc:
            old_hash = _content_hash(doc)
        state[tool_id] = {"content": doc, "content_hash": old_hash}
    return state


def sync_tool_documents(
    tool_docs: dict[str, str],
    *,
    obsolete_tool_ids: tuple[str, ...] = OBSOLETE_TOOL_IDS,
) -> ToolSyncResult:
    """Sync YAML tool docs into Chroma: add new, update changed, skip unchanged, delete orphans."""
    col = get_chroma_client().get_or_create_collection(COLLECTION_TOOLS)
    desired_ids = set(tool_docs.keys())
    existing = _existing_tool_state(col)
    existing_ids = set(existing.keys())

    result = ToolSyncResult()
    for tool_id, content in tool_docs.items():
        new_hash = _content_hash(content)
        metadata = {"tool_id": tool_id, "content_hash": new_hash}

        if tool_id not in existing_ids:
            col.upsert(ids=[tool_id], documents=[content], metadatas=[metadata])
            result.added.append(tool_id)
            continue

        old_hash = existing[tool_id].get("content_hash")
        if old_hash == new_hash:
            result.unchanged.append(tool_id)
            continue

        col.upsert(ids=[tool_id], documents=[content], metadatas=[metadata])
        result.updated.append(tool_id)

    to_delete = sorted((existing_ids - desired_ids) | (set(obsolete_tool_ids) & existing_ids))
    if to_delete:
        col.delete(ids=to_delete)
        result.deleted = to_delete

    return result


def get_tools_for_query(query: str, n_results: int = 5) -> list[dict]:
    col = get_chroma_client().get_or_create_collection(COLLECTION_TOOLS)
    results = col.query(query_texts=[query], n_results=n_results)
    ids = results.get("ids") or []
    if not ids or not ids[0]:
        return []
    docs = results.get("documents") or [[]]
    metas = results.get("metadatas") or [[]]
    row_docs = docs[0] if docs else []
    row_metas = metas[0] if metas else []
    out: list[dict] = []
    seen_ids: set[str] = set()
    for i in range(len(ids[0])):
        tool_id = ids[0][i]
        if tool_id in seen_ids:
            continue
        seen_ids.add(tool_id)
        doc = row_docs[i] if i < len(row_docs) else ""
        meta = row_metas[i] if i < len(row_metas) else {}
        out.append({"tool_id": tool_id, "content": doc, "metadata": meta or {}})
    return out


def add_few_shot(example_id: str, intent_nl: str, irm_json: str) -> None:
    col = get_chroma_client().get_or_create_collection(COLLECTION_FEW_SHOTS)
    col.upsert(
        ids=[example_id],
        documents=[intent_nl],
        metadatas=[{"irm_json": irm_json, "intent_nl": intent_nl}],
    )


def get_similar_few_shots(intent_nl: str, n_results: int = 3) -> list[dict]:
    col = get_chroma_client().get_or_create_collection(COLLECTION_FEW_SHOTS)
    results = col.query(query_texts=[intent_nl], n_results=n_results)
    ids = results.get("ids") or []
    if not ids or not ids[0]:
        return []
    metas = results.get("metadatas") or [[]]
    out: list[dict] = []
    for i in range(len(ids[0])):
        m = metas[0][i] or {}
        out.append(
            {
                "intent_nl": m.get("intent_nl", ""),
                "irm_json": m.get("irm_json", ""),
            }
        )
    return out


def get_relevant_policies(query: str, n_results: int = 3) -> list[str]:
    col = get_chroma_client().get_or_create_collection(COLLECTION_POLICIES)
    results = col.query(query_texts=[query], n_results=n_results)
    docs = results.get("documents")
    if docs and docs[0]:
        return list(docs[0])
    return []
