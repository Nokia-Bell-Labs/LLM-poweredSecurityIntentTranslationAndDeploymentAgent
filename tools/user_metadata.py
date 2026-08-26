"""Extract usernames from NL text and collect their group memberships."""

from __future__ import annotations

import grp
import pwd
import re
from typing import Any

UserMetadata = dict[str, Any]


def collect_user_metadata(text: str) -> list[UserMetadata]:
    """
    Find words in text that match real system users (including service accounts).
    Returns their primary and supplementary groups.
    """
    from tools.path_metadata import extract_absolute_paths

    clean_text = text
    for p in extract_absolute_paths(text):
        clean_text = clean_text.replace(p, " ")

    words = set(re.findall(r"[a-zA-Z0-9_-]+", clean_text))
    records: list[UserMetadata] = []

    try:
        all_users = pwd.getpwall()
        all_groups = grp.getgrall()
    except Exception:
        return []

    for p in all_users:
        if p.pw_name in words:
            primary_grp = ""
            try:
                primary_grp = grp.getgrgid(p.pw_gid).gr_name
            except KeyError:
                pass

            supp_groups = [g.gr_name for g in all_groups if p.pw_name in g.gr_mem]

            all_user_groups = set(supp_groups)
            if primary_grp:
                all_user_groups.add(primary_grp)

            records.append(
                {
                    "username": p.pw_name,
                    "groups": sorted(list(all_user_groups)),
                }
            )

    return records


def format_user_metadata_block(records: list[UserMetadata]) -> str:
    """Render user group memberships for LLM prompt injection."""
    if not records:
        return ""

    lines = ["User metadata (live system — use to check group memberships):"]
    for rec in records:
        groups_str = ", ".join(rec["groups"])
        lines.append(
            f"- User '{rec['username']}' belongs to groups: [{groups_str}]"
        )

    lines.append(
        "Note: A user inherits group permissions ONLY if they belong to the file's owning group "
        "(shown as 'group=...' in Path metadata) OR a group with an explicit ACL entry "
        "(shown as 'group:name:...' in the ACL). Do NOT assume a user has access just because "
        "they belong to an arbitrary group, unless that specific group is explicitly granted access in the Path metadata. "
        "Group membership alone never means the requested access is ALREADY SATISFIED."
    )
    return "\n".join(lines) + "\n"
