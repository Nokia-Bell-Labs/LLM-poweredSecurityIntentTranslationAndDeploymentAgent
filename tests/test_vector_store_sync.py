"""Tests for idempotent ChromaDB tool document sync."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from datastores.vector_store import (
    _content_hash,
    get_tools_for_query,
    sync_tool_documents,
)


@pytest.fixture
def mock_collection():
    col = MagicMock()
    col.get.return_value = {"ids": [], "documents": [], "metadatas": []}
    return col


@pytest.fixture
def mock_client(mock_collection):
    client = MagicMock()
    client.get_or_create_collection.return_value = mock_collection
    return client

@patch("datastores.vector_store.get_chroma_client")
def test_sync_adds_new_tool(mock_get_client, mock_client, mock_collection):
    mock_get_client.return_value = mock_client
    tool_docs = {"chmod": "[chmod]: change file mode bits"}

    result = sync_tool_documents(tool_docs)

    assert result.added == ["chmod"]
    assert result.updated == []
    assert result.unchanged == []
    assert result.deleted == []
    mock_collection.upsert.assert_called_once()
    args = mock_collection.upsert.call_args.kwargs
    assert args["ids"] == ["chmod"]
    assert args["documents"] == ["[chmod]: change file mode bits"]
    assert args["metadatas"][0]["content_hash"] == _content_hash("[chmod]: change file mode bits")


@patch("datastores.vector_store.get_chroma_client")
def test_sync_skips_unchanged_tool(mock_get_client, mock_client, mock_collection):
    mock_get_client.return_value = mock_client
    content = "[chmod]: change file mode bits"
    mock_collection.get.return_value = {
        "ids": ["chmod"],
        "documents": [content],
        "metadatas": [{"tool_id": "chmod", "content_hash": _content_hash(content)}],
    }

    result = sync_tool_documents({"chmod": content})

    assert result.added == []
    assert result.updated == []
    assert result.unchanged == ["chmod"]
    assert result.deleted == []
    mock_collection.upsert.assert_not_called()


@patch("datastores.vector_store.get_chroma_client")
def test_sync_updates_changed_content(mock_get_client, mock_client, mock_collection):
    mock_get_client.return_value = mock_client
    old_content = "[chmod]: old"
    new_content = "[chmod]: new"
    mock_collection.get.return_value = {
        "ids": ["chmod"],
        "documents": [old_content],
        "metadatas": [{"tool_id": "chmod", "content_hash": _content_hash(old_content)}],
    }

    result = sync_tool_documents({"chmod": new_content})

    assert result.added == []
    assert result.updated == ["chmod"]
    assert result.unchanged == []
    mock_collection.upsert.assert_called_once_with(
        ids=["chmod"],
        documents=[new_content],
        metadatas=[{"tool_id": "chmod", "content_hash": _content_hash(new_content)}],
    )


@patch("datastores.vector_store.get_chroma_client")
def test_sync_deletes_orphan_tools(mock_get_client, mock_client, mock_collection):
    mock_get_client.return_value = mock_client
    mock_collection.get.return_value = {
        "ids": ["chmod", "removed_tool"],
        "documents": ["[chmod]: doc", "[removed_tool]: doc"],
        "metadatas": [
            {"tool_id": "chmod", "content_hash": _content_hash("[chmod]: doc")},
            {"tool_id": "removed_tool", "content_hash": _content_hash("[removed_tool]: doc")},
        ],
    }

    result = sync_tool_documents({"chmod": "[chmod]: doc"})

    assert result.unchanged == ["chmod"]
    assert result.deleted == ["removed_tool"]
    mock_collection.delete.assert_called_once_with(ids=["removed_tool"])


@patch("datastores.vector_store.get_chroma_client")
def test_sync_deletes_obsolete_tools(mock_get_client, mock_client, mock_collection):
    mock_get_client.return_value = mock_client
    mock_collection.get.return_value = {
        "ids": ["chmod_restore", "chmod"],
        "documents": ["old restore doc", "[chmod]: doc"],
        "metadatas": [
            {"tool_id": "chmod_restore"},
            {"tool_id": "chmod", "content_hash": _content_hash("[chmod]: doc")},
        ],
    }

    result = sync_tool_documents({"chmod": "[chmod]: doc"})

    assert result.unchanged == ["chmod"]
    assert "chmod_restore" in result.deleted
    mock_collection.delete.assert_called_once()
    assert mock_collection.delete.call_args.kwargs["ids"] == ["chmod_restore"]


@patch("datastores.vector_store.get_chroma_client")
def test_sync_second_run_all_unchanged(mock_get_client, mock_client, mock_collection):
    mock_get_client.return_value = mock_client
    tool_docs = {
        "chmod": "[chmod]: doc",
        "chown": "[chown]: doc",
    }

    def get_side_effect(*, include=None):
        return {
            "ids": list(tool_docs.keys()),
            "documents": list(tool_docs.values()),
            "metadatas": [
                {"tool_id": tid, "content_hash": _content_hash(content)}
                for tid, content in tool_docs.items()
            ],
        }

    mock_collection.get.side_effect = get_side_effect

    result = sync_tool_documents(tool_docs)

    assert result.added == []
    assert result.updated == []
    assert set(result.unchanged) == {"chmod", "chown"}
    mock_collection.upsert.assert_not_called()
    mock_collection.delete.assert_not_called()


@patch("datastores.vector_store.get_chroma_client")
def test_sync_hashes_document_when_metadata_missing(mock_get_client, mock_client, mock_collection):
    mock_get_client.return_value = mock_client
    content = "[chmod]: doc"
    mock_collection.get.return_value = {
        "ids": ["chmod"],
        "documents": [content],
        "metadatas": [{"tool_id": "chmod"}],
    }

    result = sync_tool_documents({"chmod": content})

    assert result.unchanged == ["chmod"]
    mock_collection.upsert.assert_not_called()


@patch("datastores.vector_store.get_chroma_client")
def test_get_tools_for_query_dedupes_tool_ids(mock_get_client, mock_client, mock_collection):
    mock_get_client.return_value = mock_client
    mock_collection.query.return_value = {
        "ids": [["chmod", "chmod", "chown"]],
        "documents": [["doc1", "doc1-dup", "doc2"]],
        "metadatas": [[{"tool_id": "chmod"}, {"tool_id": "chmod"}, {"tool_id": "chown"}]],
    }

    results = get_tools_for_query("change permissions")

    assert len(results) == 2
    assert results[0]["tool_id"] == "chmod"
    assert results[0]["content"] == "doc1"
    assert results[1]["tool_id"] == "chown"
