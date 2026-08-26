"""Tests for deterministic permission merging."""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from tools.permission_utils import (
    apply_acl_changes,
    apply_chmod_changes,
    apply_chmod_changes_symbolic,
    consolidate_chmod_mappings,
    dedupe_identical_chmod_mappings,
    format_octal_mode,
    parse_octal_mode,
    prune_unnecessary_mask_changes,
    user_has_effective_permission,
)


class TestChmodMerge:
    def test_parse_and_format_octal_mode(self):
        assert parse_octal_mode("755") == (7, 5, 5)
        assert format_octal_mode(7, 5, 5) == "755"

    def test_deny_owner_write_on_755(self):
        result = apply_chmod_changes(
            "755",
            [{"who": "owner", "permission": "write", "action": "deny"}],
        )
        assert result == "555"

    def test_deny_owner_write_on_644(self):
        result = apply_chmod_changes(
            "644",
            [{"who": "owner", "permission": "write", "action": "deny"}],
        )
        assert result == "444"

    def test_grant_read_to_group_on_600(self):
        result = apply_chmod_changes(
            "600",
            [{"who": "group", "permission": "read", "action": "grant"}],
        )
        assert result == "640"

    def test_deny_write_for_all_on_777(self):
        result = apply_chmod_changes(
            "777",
            [{"who": "all", "permission": "write", "action": "deny"}],
        )
        assert result == "555"

    def test_invalid_who_raises(self):
        with pytest.raises(ValueError, match="Invalid who"):
            apply_chmod_changes(
                "644",
                [{"who": "world", "permission": "write", "action": "deny"}],
            )


class TestChmodSymbolic:
    def test_deny_owner_write(self):
        result = apply_chmod_changes_symbolic(
            [{"who": "owner", "permission": "write", "action": "deny"}],
        )
        assert result == "u-w"

    def test_grant_group_execute(self):
        result = apply_chmod_changes_symbolic(
            [{"who": "group", "permission": "execute", "action": "grant"}],
        )
        assert result == "g+x"

    def test_deny_write_for_all(self):
        result = apply_chmod_changes_symbolic(
            [{"who": "all", "permission": "write", "action": "deny"}],
        )
        assert result == "a-w"

    def test_multiple_changes_sorted(self):
        result = apply_chmod_changes_symbolic(
            [
                {"who": "owner", "permission": "write", "action": "deny"},
                {"who": "group", "permission": "write", "action": "deny"},
            ],
        )
        assert result == "g-w,u-w"

    def test_order_independent_output(self):
        first = apply_chmod_changes_symbolic(
            [
                {"who": "owner", "permission": "write", "action": "deny"},
                {"who": "group", "permission": "write", "action": "deny"},
            ],
        )
        second = apply_chmod_changes_symbolic(
            [
                {"who": "group", "permission": "write", "action": "deny"},
                {"who": "owner", "permission": "write", "action": "deny"},
            ],
        )
        assert first == second == "g-w,u-w"

    def test_duplicate_changes_deduped(self):
        result = apply_chmod_changes_symbolic(
            [
                {"who": "owner", "permission": "write", "action": "deny"},
                {"who": "owner", "permission": "write", "action": "deny"},
            ],
        )
        assert result == "u-w"

    def test_invalid_entries_skipped(self):
        result = apply_chmod_changes_symbolic(
            [{"who": "world", "permission": "write", "action": "deny"}],
        )
        assert result == ""

    def test_partial_invalid_entries(self):
        result = apply_chmod_changes_symbolic(
            [
                {"who": "owner", "permission": "write", "action": "deny"},
                {"who": "group", "permission": "magic", "action": "grant"},
            ],
        )
        assert result == "u-w"


class TestAclMerge:
    def test_deny_write_preserves_read_execute_on_named_user(self):
        acl_text = """# file: /srv/data/file.txt
# owner: root
# group: root
user::rw-
user:bob:rwx
group::r--
mask::rwx
other::r--
"""
        with patch("tools.permission_utils._read_acl", return_value=(True, acl_text, "", None)):
            spec = apply_acl_changes(
                "/srv/data/file.txt",
                [
                    {
                        "subject_type": "user",
                        "subject": "bob",
                        "permission": "write",
                        "action": "deny",
                    }
                ],
            )
        assert spec == "u:bob:r-x"

    def test_deny_write_uses_other_baseline_when_no_named_entry(self):
        acl_text = """# file: /srv/data/file.txt
# owner: root
# group: root
user::rw-
group::r--
mask::rwx
other::r-x
"""
        with patch("tools.permission_utils._read_acl", return_value=(True, acl_text, "", None)):
            spec = apply_acl_changes(
                "/srv/data/file.txt",
                [
                    {
                        "subject_type": "user",
                        "subject": "bob",
                        "permission": "write",
                        "action": "deny",
                    }
                ],
            )
        assert spec == "u:bob:r-x"

    def test_deny_write_on_mask(self):
        acl_text = """# file: /srv/data/file.txt
# owner: root
# group: root
user::rw-
group::r--
mask::rwx
other::r--
"""
        with patch("tools.permission_utils._read_acl", return_value=(True, acl_text, "", None)):
            spec = apply_acl_changes(
                "/srv/data/file.txt",
                [
                    {
                        "subject_type": "mask",
                        "subject": "",
                        "permission": "write",
                        "action": "deny",
                    }
                ],
            )
        assert spec == "m::r-x"

    def test_mask_baseline_falls_back_to_group(self):
        acl_text = """# file: /srv/data/file.txt
# owner: root
# group: root
user::rw-
group::r-x
other::r--
"""
        with patch("tools.permission_utils._read_acl", return_value=(True, acl_text, "", None)):
            spec = apply_acl_changes(
                "/srv/data/file.txt",
                [
                    {
                        "subject_type": "mask",
                        "subject": "",
                        "permission": "write",
                        "action": "grant",
                    }
                ],
            )
        assert spec == "m::rwx"


class TestMaskPruning:
    def test_prune_mask_when_entry_change_suffices(self):
        acl_text = """# file: /srv/data/file.txt
# owner: root
# group: root
user::rw-
user:bob:rwx
group::r--
mask::rwx
other::r--
"""
        changes = [
            {
                "subject_type": "user",
                "subject": "bob",
                "permission": "write",
                "action": "deny",
            },
            {
                "subject_type": "mask",
                "subject": "",
                "permission": "write",
                "action": "deny",
            },
        ]
        with patch("tools.permission_utils._read_acl", return_value=(True, acl_text, "", None)):
            pruned = prune_unnecessary_mask_changes("/srv/data/file.txt", changes)
        assert len(pruned) == 1
        assert pruned[0]["subject_type"] == "user"

    def test_keep_mask_when_entry_change_insufficient(self):
        acl_text = """# file: /srv/data/file.txt
# owner: root
# group: root
user::rw-
user:bob:r--
group::r--
mask::r--
other::r--
"""
        changes = [
            {
                "subject_type": "user",
                "subject": "bob",
                "permission": "write",
                "action": "grant",
            },
            {
                "subject_type": "mask",
                "subject": "",
                "permission": "write",
                "action": "grant",
            },
        ]
        with patch("tools.permission_utils._read_acl", return_value=(True, acl_text, "", None)):
            pruned = prune_unnecessary_mask_changes("/srv/data/file.txt", changes)
        assert len(pruned) == 2

    def test_prune_mask_on_chmod_only_file(self):
        acl_text = """# file: /srv/data/file.txt
# owner: root
# group: root
user::rw-
group::r--
other::r--
"""
        changes = [
            {
                "subject_type": "mask",
                "subject": "",
                "permission": "write",
                "action": "deny",
            }
        ]
        with patch("tools.permission_utils._read_acl", return_value=(True, acl_text, "", None)):
            pruned = prune_unnecessary_mask_changes("/srv/data/file.txt", changes)
        assert pruned == []


class TestEffectivePermission:
    def test_read_via_others_when_not_owner_or_group_member(self):
        assert user_has_effective_permission(
            "ubuntu",
            "read",
            owner="admin1",
            group="admin1",
            mode="664",
            acl="",
            user_groups={"ubuntu"},
        )

    def test_no_read_via_others_when_mode_restricts(self):
        assert not user_has_effective_permission(
            "ubuntu",
            "read",
            owner="admin1",
            group="admin1",
            mode="660",
            acl="",
            user_groups={"ubuntu"},
        )

    def test_read_via_owner_triplet(self):
        assert user_has_effective_permission(
            "alice",
            "read",
            owner="alice",
            group="devs",
            mode="640",
            acl="",
            user_groups={"users"},
        )

    def test_read_via_group_triplet(self):
        assert user_has_effective_permission(
            "alice",
            "read",
            owner="root",
            group="devs",
            mode="640",
            acl="",
            user_groups={"devs"},
        )

    def test_named_user_acl_overrides_baseline(self):
        acl_text = """# file: /srv/data/file.txt
# owner: root
# group: root
user::rw-
user:bob:---
group::r--
other::r--
"""
        assert not user_has_effective_permission(
            "bob",
            "read",
            owner="root",
            group="root",
            mode="644",
            acl=acl_text,
        )

    def test_read_via_others_from_acl_baseline(self):
        acl_text = """# file: /srv/data/file.txt
# owner: root
# group: root
user::rw-
group::r--
other::r-x
"""
        assert user_has_effective_permission(
            "bob",
            "read",
            owner="root",
            group="root",
            mode="600",
            acl=acl_text,
        )

    def test_mask_limits_named_user(self):
        acl_text = """# file: /srv/data/file.txt
# owner: root
# group: root
user::rw-
user:bob:rwx
group::r--
mask::r--
other::r--
"""
        assert user_has_effective_permission(
            "bob", "read", owner="root", group="root", mode="644", acl=acl_text
        )
        assert not user_has_effective_permission(
            "bob", "write", owner="root", group="root", mode="644", acl=acl_text
        )

    def test_mask_does_not_limit_owner(self):
        acl_text = """# file: /srv/data/file.txt
# owner: alice
# group: root
user::rw-
group::r--
mask::r--
other::r--
"""
        assert user_has_effective_permission(
            "alice", "write", owner="alice", group="root", mode="600", acl=acl_text
        )

    def test_mask_limits_file_group_member(self):
        acl_text = """# file: /srv/data/file.txt
# owner: root
# group: devs
user::rw-
group::rwx
mask::r--
other::---
"""
        assert user_has_effective_permission(
            "bob",
            "read",
            owner="root",
            group="devs",
            mode="770",
            acl=acl_text,
            user_groups={"devs"},
        )
        assert not user_has_effective_permission(
            "bob",
            "write",
            owner="root",
            group="devs",
            mode="770",
            acl=acl_text,
            user_groups={"devs"},
        )

    def test_mask_does_not_limit_others(self):
        acl_text = """# file: /srv/data/file.txt
# owner: root
# group: root
user::rw-
group::r--
mask::r--
other::rwx
"""
        assert user_has_effective_permission(
            "bob", "write", owner="root", group="root", mode="607", acl=acl_text
        )

    def test_named_group_acl_grants_access(self):
        acl_text = """# file: /srv/data/file.txt
# owner: root
# group: root
user::rw-
group:devs:r-x
group::---
mask::r-x
other::---
"""
        assert user_has_effective_permission(
            "bob",
            "read",
            owner="root",
            group="root",
            mode="600",
            acl=acl_text,
            user_groups={"devs"},
        )

    def test_named_group_or_with_file_group(self):
        acl_text = """# file: /srv/data/file.txt
# owner: root
# group: devs
user::rw-
group:devs:r--
group:extra:rwx
mask::rwx
other::---
"""
        assert user_has_effective_permission(
            "bob",
            "write",
            owner="root",
            group="devs",
            mode="760",
            acl=acl_text,
            user_groups={"devs", "extra"},
        )

    def test_inferred_mask_when_mask_line_missing(self):
        acl_text = """# file: /srv/data/file.txt
# owner: root
# group: root
user::rw-
user:bob:r--
group::rwx
other::r--
"""
        assert user_has_effective_permission(
            "bob", "read", owner="root", group="root", mode="644", acl=acl_text
        )
        assert not user_has_effective_permission(
            "bob", "write", owner="root", group="root", mode="644", acl=acl_text
        )

    def test_no_mask_on_chmod_only_file(self):
        assert user_has_effective_permission(
            "bob",
            "read",
            owner="root",
            group="root",
            mode="644",
            acl="",
        )


class TestChmodConsolidation:
    def test_consolidate_chmod_merges_permission_changes(self):
        path = "/tmp/shared.txt"
        mappings = [
            {
                "task_id": "t_1",
                "tool_id": "chmod",
                "arguments": {
                    "path": path,
                    "permission_changes": [
                        {"who": "owner", "permission": "write", "action": "deny"}
                    ],
                },
                "reasoning": "deny owner write",
            },
            {
                "task_id": "t_2",
                "tool_id": "chmod",
                "arguments": {
                    "path": path,
                    "permission_changes": [
                        {"who": "group", "permission": "write", "action": "deny"}
                    ],
                },
                "reasoning": "deny group write",
            },
        ]
        survivors, absorbed = consolidate_chmod_mappings(mappings)
        assert len(survivors) == 1
        assert survivors[0]["task_id"] == "t_1"
        changes = survivors[0]["arguments"]["permission_changes"]
        assert len(changes) == 2
        assert absorbed == {"t_2": "t_1"}
        assert survivors[0]["absorbed_task_ids"] == ["t_2"]
        assert "deny owner write" in survivors[0]["reasoning"]
        assert "deny group write" in survivors[0]["reasoning"]

    def test_consolidate_chmod_skips_mode_mix(self):
        path = "/tmp/shared.txt"
        mappings = [
            {
                "task_id": "t_1",
                "tool_id": "chmod",
                "arguments": {"path": path, "mode": "750"},
            },
            {
                "task_id": "t_2",
                "tool_id": "chmod",
                "arguments": {
                    "path": path,
                    "permission_changes": [
                        {"who": "owner", "permission": "write", "action": "deny"}
                    ],
                },
            },
        ]
        survivors, absorbed = consolidate_chmod_mappings(mappings)
        assert len(survivors) == 2
        assert absorbed == {}

    def test_consolidate_chmod_rewires_depends_on(self):
        path = "/tmp/shared.txt"
        mappings = [
            {
                "task_id": "t_1",
                "tool_id": "chmod",
                "arguments": {
                    "path": path,
                    "permission_changes": [
                        {"who": "owner", "permission": "write", "action": "deny"}
                    ],
                },
            },
            {
                "task_id": "t_2",
                "tool_id": "chmod",
                "arguments": {
                    "path": path,
                    "permission_changes": [
                        {"who": "group", "permission": "write", "action": "deny"}
                    ],
                },
            },
            {
                "task_id": "t_3",
                "tool_id": "chown",
                "arguments": {"path": path, "owner": "alice", "group": ""},
                "depends_on": ["t_2"],
            },
        ]
        survivors, absorbed = consolidate_chmod_mappings(mappings)
        assert len(survivors) == 2
        chown = next(m for m in survivors if m["tool_id"] == "chown")
        assert chown["depends_on"] == ["t_1"]

    def test_dedupe_identical_chmod_post_resolve(self):
        path = "/tmp/shared.txt"
        mappings = [
            {
                "task_id": "t_1",
                "tool_id": "chmod",
                "arguments": {"path": path, "mode": "555"},
            },
            {
                "task_id": "t_2",
                "tool_id": "chmod",
                "arguments": {"path": path, "mode": "555"},
            },
        ]
        survivors = dedupe_identical_chmod_mappings(mappings)
        assert len(survivors) == 1
        assert survivors[0]["task_id"] == "t_1"
        assert survivors[0]["absorbed_task_ids"] == ["t_2"]
