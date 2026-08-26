"""Tests for YAML-backed tool manifest loader."""

from llm.output_parser import _TOOL_ARGUMENT_MODELS
from llm.prompts import TOOL_SELECTION_GUIDE
from tools.tool_docs import (
    DEFAULT_ALLOWED,
    TOOL_DOCS,
    build_tool_selection_guide,
    get_all_tool_docs,
    get_args_order,
    get_invoke_spec,
    get_preprocess_resolver,
    get_rollback_injector,
    get_selection_guide,
    get_tool_doc,
    load_tool_docs,
    load_tool_manifest,
    validate_tool_manifest,
)


def test_load_tool_manifest_returns_four_sandboxed_tools():
    manifest = load_tool_manifest()
    assert len(manifest) == 4


def test_load_tool_docs_returns_four_sandboxed_tools():
    docs = load_tool_docs()
    assert len(docs) == 4


def test_manifest_keys_match_argument_models():
    manifest = load_tool_manifest()
    assert set(manifest.keys()) == set(_TOOL_ARGUMENT_MODELS.keys())


def test_default_allowed_matches_manifest():
    assert set(DEFAULT_ALLOWED) == set(load_tool_manifest().keys())


def test_each_manifest_entry_has_required_fields():
    for tool_id, entry in load_tool_manifest().items():
        assert entry["description"].strip()
        assert entry["description"].startswith(f"[{tool_id}]:")
        assert entry["selection_guide"].strip()
        assert entry["args_order"]
        assert entry["invoke"]["kind"]
        assert get_invoke_spec(tool_id) is not None


def test_preprocess_and_rollback_metadata():
    assert get_preprocess_resolver("chmod") == "chmod_permission_changes"
    assert get_preprocess_resolver("setfacl") == "setfacl_acl_changes"
    assert get_preprocess_resolver("chown") is None
    assert get_rollback_injector("chmod") == "chmod_rollback"
    assert get_rollback_injector("chown") == "chown_rollback"
    assert get_rollback_injector("setfacl") == "setfacl_rollback"
    assert get_rollback_injector("getfacl") is None


def test_build_tool_selection_guide_matches_prompt_constant():
    assert build_tool_selection_guide() == TOOL_SELECTION_GUIDE
    assert "chmod" in TOOL_SELECTION_GUIDE
    assert "Rollback pairing" in TOOL_SELECTION_GUIDE
    assert get_selection_guide("chmod") in TOOL_SELECTION_GUIDE


def test_args_order_matches_legacy_order():
    assert get_args_order("chmod") == ("path", "mode")
    assert get_args_order("chown") == ("path", "owner", "group")
    assert get_args_order("setfacl") == ("path", "acl_spec", "replace_entire_acl")
    assert get_args_order("getfacl") == ("path",)


def test_load_tool_docs_returns_description_only():
    manifest = load_tool_manifest()
    docs = load_tool_docs()
    for tool_id, entry in manifest.items():
        assert docs[tool_id] == entry["description"]
        assert "args_order" not in docs[tool_id]
        assert "invoke:" not in docs[tool_id]


def test_get_tool_doc_returns_content():
    doc = get_tool_doc("chmod")
    assert doc is not None
    assert doc.startswith("[chmod]:")


def test_get_all_tool_docs_shape():
    docs = get_all_tool_docs()
    assert len(docs) == 4
    for entry in docs:
        assert set(entry.keys()) == {"tool_id", "content"}
        assert entry["content"].startswith(f"[{entry['tool_id']}]:")


def test_tool_docs_proxy_behaves_like_mapping():
    docs = load_tool_docs()
    assert len(TOOL_DOCS) == len(docs)
    assert set(TOOL_DOCS.keys()) == set(docs.keys())
    assert TOOL_DOCS["chmod"] == docs["chmod"]
    assert TOOL_DOCS.get("missing") is None


def test_validate_tool_manifest_accepts_current_manifest():
    validate_tool_manifest()
