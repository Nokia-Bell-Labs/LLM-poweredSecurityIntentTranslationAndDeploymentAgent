"""Idempotent ChromaDB seeding for tools, few-shots, and policies."""

from __future__ import annotations

import logging

from django.core.management.base import BaseCommand

from datastores.vector_store import (
    add_few_shot,
    get_chroma_client,
    sync_tool_documents,
)
from tools.tool_docs import load_tool_docs

logger = logging.getLogger(__name__)

FEW_SHOTS = [
    {
        "id": "fs_allow_read",
        "intent_nl": "Allow user alice to read /srv/data/reports",
        "irm_json": '{"action":"allow","scope":[{"type":"user","value":"alice"}]}',
    },
    {
        "id": "fs_deny_write",
        "intent_nl": "Deny write access for user bob on /srv/data/private",
        "irm_json": '{"action":"deny","scope":[{"type":"user","value":"bob"}]}',
    },
]

POLICIES = [
    {
        "id": "policy_sandbox",
        "text": "All filesystem paths must be under configured ALLOWED_PATHS and SANDBOX_ROOT.",
    },
    {
        "id": "policy_owner_vs_acl",
        "text": "Use chmod for file owner and owning-group permissions; use setfacl for non-owner users and groups. Use mask only when required.",
    },
    {
        "id": "policy_preserve_permissions",
        "text": "Partial permission changes must preserve unspecified bits via permission_changes (chmod) or acl_changes (setfacl).",
    },
]


def seed_vector_store() -> None:
    client = get_chroma_client()
    client.heartbeat()

    tool_docs = load_tool_docs()
    sync_result = sync_tool_documents(tool_docs)
    logger.info(
        "Tool sync: added=%s updated=%s unchanged=%s deleted=%s",
        sync_result.added,
        sync_result.updated,
        sync_result.unchanged,
        sync_result.deleted,
    )

    for ex in FEW_SHOTS:
        add_few_shot(ex["id"], ex["intent_nl"], ex["irm_json"])

    col = client.get_or_create_collection("fs_policies")
    for p in POLICIES:
        col.upsert(ids=[p["id"]], documents=[p["text"]], metadatas=[{"policy_id": p["id"]}])

    logger.info(
        "Seeded ChromaDB: %s tools (%s added, %s updated, %s unchanged, %s deleted), "
        "%s few-shots, %s policies",
        len(tool_docs),
        len(sync_result.added),
        len(sync_result.updated),
        len(sync_result.unchanged),
        len(sync_result.deleted),
        len(FEW_SHOTS),
        len(POLICIES),
    )


class Command(BaseCommand):
    help = "Seed ChromaDB with tool docs, few-shot examples, and domain policies."

    def handle(self, *args, **options):
        seed_vector_store()
        self.stdout.write(self.style.SUCCESS("Vector store seeded successfully."))
