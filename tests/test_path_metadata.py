"""Tests for path metadata extraction and collection."""

from __future__ import annotations

from pathlib import Path

import pytest
from django.conf import settings

from tools.path_metadata import (
    WILDCARD_DISPLAY_LIMIT,
    authorized_paths_from_records,
    collect_path_metadata,
    extract_absolute_paths,
    extract_paths,
    format_path_metadata_block,
)


def test_extract_absolute_paths_finds_and_dedupes():
    text = (
        "deny write for /home/ubuntu/ibss/test_folder/test_file.txt "
        "and /home/ubuntu/ibss/test_folder/test_file.txt."
    )
    paths = extract_absolute_paths(text)
    assert paths == ["/home/ubuntu/ibss/test_folder/test_file.txt"]


def test_extract_absolute_paths_strips_trailing_punctuation():
    text = "file at /srv/data/report.csv, then done."
    assert extract_absolute_paths(text) == ["/srv/data/report.csv"]


def test_extract_absolute_paths_ignores_read_write_shorthand():
    text = (
        "Allow read/write access to everyone on folder "
        "/home/ubuntu/ibss_copy29/test_folder/subfolder"
    )
    assert extract_absolute_paths(text) == [
        "/home/ubuntu/ibss_copy29/test_folder/subfolder"
    ]


def test_extract_absolute_paths_ignores_owner_group_others():
    text = "owner/group/others permissions on /srv/data/file.txt"
    assert extract_absolute_paths(text) == ["/srv/data/file.txt"]


def test_extract_absolute_paths_ignores_resolved_read_write_dimension():
    text = (
        "Allow read and write access on /home/ubuntu/foo/subfolder "
        "Resolved: who=everyone, what=read/write access, where=/home/ubuntu/foo/subfolder"
    )
    assert extract_absolute_paths(text) == ["/home/ubuntu/foo/subfolder"]


def test_extract_absolute_paths_keeps_real_group_paths():
    assert extract_absolute_paths("setfacl on /group/share/data") == [
        "/group/share/data"
    ]
    assert extract_absolute_paths("set ACL on /home/group/share") == [
        "/home/group/share"
    ]


def test_collect_path_metadata_for_test_folder_file():
    test_path = str(settings.TEST_SANDBOX_DIR / "test_file.txt")
    if not Path(test_path).exists():
        pytest.skip("test_folder/test_file.txt not present")
    records = collect_path_metadata([test_path])
    assert len(records) == 1
    rec = records[0]
    assert rec["path"] == str(Path(test_path).resolve())
    assert rec["exists"] is True
    assert rec["owner"]
    assert rec["group"]
    assert rec["mode"]


def test_collect_path_metadata_skips_outside_sandbox():
    records = collect_path_metadata(["/etc/passwd"])
    assert records == []


def test_collect_path_metadata_missing_sandbox_file(tmp_path):
    from django.test import override_settings

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    missing = sandbox / "no_such_file.txt"
    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=str(sandbox)):
        records = collect_path_metadata([str(missing)])
    assert len(records) == 1
    assert records[0]["exists"] is False
    assert records[0]["error"]


def test_format_path_metadata_block_empty():
    assert format_path_metadata_block([]) == ""


def test_format_path_metadata_block_includes_owner_and_rule():
    block = format_path_metadata_block(
        [
            {
                "path": "/home/ubuntu/ibss/test_folder/test_file.txt",
                "exists": True,
                "owner": "ubuntu",
                "group": "ubuntu",
                "mode": "664",
                "error": None,
            }
        ]
    )
    assert "Path metadata" in block
    assert "owner=ubuntu" in block
    assert "mode=664" in block
    assert "subject == owner" in block
    assert "CRITICAL" in block
    assert "chmod CANNOT target" in block


def test_extract_paths_includes_wildcard_patterns():
    text = "deny write on /srv/data/*.txt and /srv/data/file.txt"
    assert extract_paths(text) == ["/srv/data/*.txt", "/srv/data/file.txt"]


def test_collect_path_metadata_expands_wildcard(tmp_path):
    from django.test import override_settings

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    (sandbox / "a.txt").write_text("a")
    (sandbox / "b.txt").write_text("b")
    (sandbox / "c.log").write_text("c")
    pattern = str(sandbox / "*.txt")
    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=str(sandbox)):
        records = collect_path_metadata([pattern])
    assert len(records) == 1
    rec = records[0]
    assert rec["is_wildcard"] is True
    assert rec["total_count"] == 2
    assert len(rec["files_covered"]) == 2
    assert all(p.endswith(".txt") for p in rec["files_covered"])


def test_collect_path_metadata_empty_wildcard(tmp_path):
    from django.test import override_settings

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    pattern = str(sandbox / "*.missing")
    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=str(sandbox)):
        records = collect_path_metadata([pattern])
    assert records[0]["is_wildcard"] is True
    assert records[0]["total_count"] == 0
    assert records[0]["exists"] is False


def test_format_path_metadata_block_wildcard_authorization_text():
    block = format_path_metadata_block(
        [
            {
                "path": "/srv/*.txt",
                "exists": True,
                "is_wildcard": True,
                "files_covered": ["/srv/a.txt", "/srv/b.txt"],
                "total_count": 2,
            }
        ]
    )
    assert "Wildcard matched 2 files" in block
    assert "EXACT files you are authorised" in block


def test_authorized_paths_from_records_wildcard():
    records = [
        {
            "path": "/srv/*.txt",
            "exists": True,
            "is_wildcard": True,
            "files_covered": ["/srv/a.txt", "/srv/b.txt"],
            "total_count": 2,
        }
    ]
    assert authorized_paths_from_records(records) == {"/srv/a.txt", "/srv/b.txt"}


def test_wildcard_truncation_at_display_limit(tmp_path):
    from django.test import override_settings

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    for i in range(25):
        (sandbox / f"f{i}.txt").write_text("x")
    pattern = str(sandbox / "f*.txt")
    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=str(sandbox)):
        records = collect_path_metadata([pattern])
    rec = records[0]
    assert rec["total_count"] == 25
    assert len(rec["files_covered"]) == WILDCARD_DISPLAY_LIMIT
