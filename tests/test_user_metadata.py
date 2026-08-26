"""Tests for user metadata extraction and formatting."""

from __future__ import annotations

import pwd

from tools.user_metadata import collect_user_metadata, format_user_metadata_block


def test_collect_user_metadata_finds_current_user():
    me = pwd.getpwuid(__import__("os").getuid()).pw_name
    records = collect_user_metadata(f"grant read to user {me} on /srv/data")
    usernames = [r["username"] for r in records]
    assert me in usernames
    rec = next(r for r in records if r["username"] == me)
    assert isinstance(rec["groups"], list)
    assert len(rec["groups"]) >= 1


def test_format_user_metadata_block_empty():
    assert format_user_metadata_block([]) == ""


def test_format_user_metadata_block_includes_groups():
    block = format_user_metadata_block(
        [{"username": "alice", "groups": ["alice", "devs"]}]
    )
    assert "User metadata" in block
    assert "alice" in block
    assert "devs" in block
    assert "ALREADY SATISFIED" in block
