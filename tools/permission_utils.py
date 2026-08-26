"""Deterministic permission merging for chmod and setfacl argument resolution."""

from __future__ import annotations

import os
import pwd
import re
import grp
from typing import Any

from tools.fs_tools import _mode_octal, _read_acl

_PERM_BIT = {"read": 4, "write": 2, "execute": 1}
_WHO_INDEX = {"owner": 0, "group": 1, "others": 2}
_ACL_LINE_RE = re.compile(r"^(user|group):([^:]+):([rwx-]{3})$")


def parse_octal_mode(mode: str) -> tuple[int, int, int]:
    """Split a 3-digit octal mode into owner, group, and other triplets."""
    cleaned = mode.strip()
    if len(cleaned) != 3 or not cleaned.isdigit():
        raise ValueError(f"Invalid octal mode: {mode!r}")
    return int(cleaned[0]), int(cleaned[1]), int(cleaned[2])


def format_octal_mode(owner: int, group: int, other: int) -> str:
    return f"{owner}{group}{other}"


def _triplet_has(triplet: int, perm: Perm) -> bool:
    return bool(triplet & _PERM_BIT[perm])


def _set_triplet_bit(triplet: int, perm: Perm, enabled: bool) -> int:
    bit = _PERM_BIT[perm]
    if enabled:
        return triplet | bit
    return triplet & ~bit


def _apply_change_to_triplet(triplet: int, perm: Perm, action: Action) -> int:
    if action == "grant":
        return _set_triplet_bit(triplet, perm, True)
    return _set_triplet_bit(triplet, perm, False)


def apply_chmod_changes(current_mode: str, changes: list[dict[str, Any]]) -> str:
    """Merge permission_changes into *current_mode*, preserving unspecified bits."""
    owner, group, other = parse_octal_mode(current_mode)
    triplets = [owner, group, other]
    for change in changes:
        who = str(change.get("who", "")).lower()
        perm = str(change.get("permission", "")).lower()
        action = str(change.get("action", "")).lower()
        if who not in _WHO_INDEX and who != "all":
            raise ValueError(f"Invalid who in permission_changes: {who!r}")
        if perm not in _PERM_BIT:
            raise ValueError(f"Invalid permission in permission_changes: {perm!r}")
        if action not in ("grant", "deny"):
            raise ValueError(f"Invalid action in permission_changes: {action!r}")
        targets = list(_WHO_INDEX.values()) if who == "all" else [_WHO_INDEX[who]]
        for idx in targets:
            triplets[idx] = _apply_change_to_triplet(
                triplets[idx], perm, action  # type: ignore[arg-type]
            )
    return format_octal_mode(*triplets)


def _rwx_string_to_triplet(perms: str) -> int:
    if len(perms) != 3 or any(c not in "rwx-" for c in perms):
        raise ValueError(f"Invalid rwx string: {perms!r}")
    triplet = 0
    if perms[0] == "r":
        triplet |= 4
    if perms[1] == "w":
        triplet |= 2
    if perms[2] == "x":
        triplet |= 1
    return triplet


def _triplet_to_rwx_string(triplet: int) -> str:
    return (
        ("r" if _triplet_has(triplet, "read") else "-")
        + ("w" if _triplet_has(triplet, "write") else "-")
        + ("x" if _triplet_has(triplet, "execute") else "-")
    )


def _parse_acl_entries(acl_text: str) -> dict[tuple[str, str], int]:
    """Return {(subject_type, subject_name): triplet} from getfacl output."""
    entries: dict[tuple[str, str], int] = {}
    for line in acl_text.splitlines():
        match = _ACL_LINE_RE.match(line.strip())
        if not match:
            continue
        subject_type, subject, perms = match.groups()
        if subject == "":
            continue
        entries[(subject_type, subject)] = _rwx_string_to_triplet(perms)
    return entries


def _base_acl_triplets(acl_text: str) -> dict[str, int]:
    """Parse owner/group/other/mask base entries from getfacl output."""
    base: dict[str, int] = {}
    for line in acl_text.splitlines():
        line = line.strip()
        if line.startswith("user::"):
            base["owner"] = _rwx_string_to_triplet(line.split(":", 2)[2])
        elif line.startswith("group::"):
            base["group"] = _rwx_string_to_triplet(line.split(":", 2)[2])
        elif line.startswith("other::"):
            base["others"] = _rwx_string_to_triplet(line.split(":", 2)[2])
        elif line.startswith("mask::"):
            base["mask"] = _rwx_string_to_triplet(line.split(":", 2)[2])
    return base


def _file_group_name(acl_text: str) -> str:
    for line in acl_text.splitlines():
        line = line.strip()
        if line.startswith("# group:"):
            return line.split(":", 1)[1].strip()
    return ""


def _file_owner_name(acl_text: str) -> str:
    for line in acl_text.splitlines():
        line = line.strip()
        if line.startswith("# owner:"):
            return line.split(":", 1)[1].strip()
    return ""


def _resolve_base_triplets(acl_text: str, mode: str) -> dict[str, int]:
    """Merge ACL base triplets with mode bits when ACL lines are missing."""
    base = _base_acl_triplets(acl_text)
    mode_clean = mode[-3:] if len(mode) >= 3 else mode
    if len(mode_clean) == 3 and mode_clean.isdigit():
        owner_t, group_t, other_t = parse_octal_mode(mode_clean)
        base.setdefault("owner", owner_t)
        base.setdefault("group", group_t)
        base.setdefault("others", other_t)
    return base


def _user_in_named_group(
    username: str,
    group_name: str,
    user_groups: set[str] | None = None,
) -> bool:
    if not group_name:
        return False
    if user_groups is not None:
        return group_name in user_groups
    try:
        user_pw = pwd.getpwnam(username)
        if grp.getgrgid(user_pw.pw_gid).gr_name == group_name:
            return True
        supp_groups = [g.gr_name for g in grp.getgrall() if username in g.gr_mem]
        return group_name in supp_groups
    except KeyError:
        return False


def _user_in_file_group(
    username: str,
    file_group: str,
    acl_text: str,
    user_groups: set[str] | None = None,
) -> bool:
    return _user_in_named_group(username, file_group, user_groups)


def _matching_named_group_triplet(
    username: str,
    entries: dict[tuple[str, str], int],
    user_groups: set[str] | None = None,
) -> int:
    triplet = 0
    for (subject_type, subject), entry_triplet in entries.items():
        if subject_type != "group":
            continue
        if _user_in_named_group(username, subject, user_groups):
            triplet |= entry_triplet
    return triplet


def _effective_mask(
    base: dict[str, int],
    entries: dict[tuple[str, str], int],
) -> int | None:
    if "mask" in base:
        return base["mask"]
    if not entries:
        return None
    mask = base.get("group", 0)
    for triplet in entries.values():
        mask |= triplet
    return mask


def _effective_triplet_for_user(
    username: str,
    *,
    owner: str,
    file_group: str,
    entries: dict[tuple[str, str], int],
    base: dict[str, int],
    acl_text: str,
    user_groups: set[str] | None = None,
) -> int:
    """Resolve the pre-mask permission triplet for a user; mask applied by caller."""
    key = ("user", username)
    if key in entries:
        return entries[key]
    if owner and username == owner:
        return base.get("owner", 0)

    named_group_triplet = _matching_named_group_triplet(
        username, entries, user_groups
    )
    in_file_group = _user_in_file_group(
        username, file_group, acl_text, user_groups
    )
    if in_file_group or named_group_triplet:
        class_triplet = base.get("group", 0) if in_file_group else 0
        return class_triplet | named_group_triplet

    return base.get("others", 0)


def user_has_effective_permission(
    username: str,
    perm: str,
    *,
    owner: str,
    group: str,
    mode: str,
    acl: str,
    user_groups: set[str] | None = None,
) -> bool:
    """Return whether *username* has *perm* on a path with the given metadata.

    Evaluation order: named user ACL, owner triplet, file-group / named-group
    class, others. POSIX mask is applied to named users and group-class matches.
    """
    if perm not in _PERM_BIT:
        return False
    entries = _parse_acl_entries(acl)
    base = _resolve_base_triplets(acl, mode)
    file_group = group or _file_group_name(acl)
    file_owner = owner or _file_owner_name(acl)
    triplet = _effective_triplet_for_user(
        username,
        owner=file_owner,
        file_group=file_group,
        entries=entries,
        base=base,
        acl_text=acl,
        user_groups=user_groups,
    )

    effective_mask = _effective_mask(base, entries)
    if effective_mask is not None:
        matched_as_owner = bool(
            file_owner
            and username == file_owner
            and ("user", username) not in entries
        )
        matched_via_named_user = ("user", username) in entries
        matched_via_group_class = bool(
            _user_in_file_group(username, file_group, acl, user_groups)
            or _matching_named_group_triplet(username, entries, user_groups)
        )
        matched_as_others = not (
            matched_as_owner
            or matched_via_named_user
            or matched_via_group_class
        )

        if not matched_as_owner and not matched_as_others:
            triplet &= effective_mask

    return _triplet_has(triplet, perm)  # type: ignore[arg-type]


def _baseline_for_subject(
    subject_type: str,
    subject: str,
    entries: dict[tuple[str, str], int],
    base: dict[str, int],
    acl_text: str,
) -> int:
    key = (subject_type, subject)
    if key in entries:
        return entries[key]
    
    file_group = _file_group_name(acl_text)
    file_owner = _file_owner_name(acl_text)
    
    if subject_type == "group":
        if file_group and subject == file_group:
            return base.get("group", 0)
        return base.get("others", 0)
        
    # subject_type == "user"
    if file_owner and subject == file_owner:
        return base.get("owner", 0)

    try:
        user_pw = pwd.getpwnam(subject)
        
        if file_group:
            # Check primary group
            if grp.getgrgid(user_pw.pw_gid).gr_name == file_group:
                return base.get("group", 0)
            # Check supplementary groups
            supp_groups = [g.gr_name for g in grp.getgrall() if subject in g.gr_mem]
            if file_group in supp_groups:
                return base.get("group", 0)
    except KeyError:
        pass
        
    return base.get("others", 0)


def _acl_spec_prefix(subject_type: str) -> str:
    if subject_type == "mask":
        return "m"
    return "u" if subject_type == "user" else "g"


def _simulate_non_mask_acl_changes(
    changes: list[dict[str, Any]],
    entries: dict[tuple[str, str], int],
    base: dict[str, int],
    acl_text: str,
) -> dict[tuple[str, str], int]:
    simulated = dict(entries)
    for change in changes:
        subject_type = str(change.get("subject_type", "")).lower()
        if subject_type == "mask":
            continue
        subject = str(change.get("subject", "")).strip()
        perm = str(change.get("permission", "")).lower()
        action = str(change.get("action", "")).lower()
        if subject_type not in ("user", "group") or not subject:
            continue
        if perm not in _PERM_BIT or action not in ("grant", "deny"):
            continue
        triplet = _baseline_for_subject(
            subject_type, subject, simulated, base, acl_text
        )
        triplet = _apply_change_to_triplet(triplet, perm, action)  # type: ignore[arg-type]
        simulated[(subject_type, subject)] = triplet
    return simulated


def _simulate_mask_triplet(
    mask_changes: list[dict[str, Any]],
    base: dict[str, int],
) -> int:
    triplet = base.get("mask", base.get("group", 0))
    for change in mask_changes:
        perm = str(change.get("permission", "")).lower()
        action = str(change.get("action", "")).lower()
        if perm not in _PERM_BIT or action not in ("grant", "deny"):
            continue
        triplet = _apply_change_to_triplet(triplet, perm, action)  # type: ignore[arg-type]
    return triplet


def _masked_triplet(triplet: int, mask: int | None) -> int:
    if mask is None:
        return triplet
    return triplet & mask


def _mask_change_alters_effective_permissions(
    entries: dict[tuple[str, str], int],
    base: dict[str, int],
    old_mask: int | None,
    new_mask: int,
) -> bool:
    if old_mask == new_mask:
        return False
    subjects: list[int] = list(entries.values())
    group_triplet = base.get("group")
    if group_triplet is not None:
        subjects.append(group_triplet)
    if not subjects:
        return old_mask is None
    for triplet in subjects:
        if _masked_triplet(triplet, old_mask) != _masked_triplet(triplet, new_mask):
            return True
    return False


def prune_unnecessary_mask_changes(
    path: str, changes: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Drop mask acl_changes that do not alter effective permissions after other changes."""
    mask_changes = [
        c
        for c in changes
        if str(c.get("subject_type", "")).lower() == "mask"
    ]
    if not mask_changes:
        return changes

    ok, acl_text, _, error = _read_acl(path)
    if not ok:
        raise ValueError(error or "Failed to read ACL")

    entries = _parse_acl_entries(acl_text)
    base = _base_acl_triplets(acl_text)
    non_mask = [c for c in changes if c not in mask_changes]

    if not entries:
        return non_mask

    simulated_entries = _simulate_non_mask_acl_changes(
        changes, entries, base, acl_text
    )
    old_mask = _effective_mask(base, simulated_entries)
    new_mask = _simulate_mask_triplet(mask_changes, base)

    if not _mask_change_alters_effective_permissions(
        simulated_entries, base, old_mask, new_mask
    ):
        return non_mask
    return changes


def apply_acl_changes(path: str, changes: list[dict[str, Any]]) -> str:
    """Read live ACLs, merge acl_changes, return setfacl -m spec (e.g. u:bob:r-x)."""
    ok, acl_text, _, error = _read_acl(path)
    if not ok:
        raise ValueError(error or "Failed to read ACL")
    entries = _parse_acl_entries(acl_text)
    base = _base_acl_triplets(acl_text)
    specs: list[str] = []
    for change in changes:
        subject_type = str(change.get("subject_type", "")).lower()
        subject = str(change.get("subject", "")).strip()
        perm = str(change.get("permission", "")).lower()
        action = str(change.get("action", "")).lower()

        if subject_type not in ("user", "group", "mask"):
            raise ValueError(f"Invalid subject_type in acl_changes: {subject_type!r}")
        if subject_type != "mask" and not subject:
            raise ValueError("acl_changes entry missing subject")
        if perm not in _PERM_BIT:
            raise ValueError(f"Invalid permission in acl_changes: {perm!r}")
        if action not in ("grant", "deny"):
            raise ValueError(f"Invalid action in acl_changes: {action!r}")

        if subject_type == "mask":
            triplet = base.get("mask", base.get("group", 0))
            triplet = _apply_change_to_triplet(triplet, perm, action)  # type: ignore[arg-type]
            specs.append(f"m::{_triplet_to_rwx_string(triplet)}")
        else:
            triplet = _baseline_for_subject(
                subject_type, subject, entries, base, acl_text
            )
            triplet = _apply_change_to_triplet(triplet, perm, action)  # type: ignore[arg-type]
            prefix = _acl_spec_prefix(subject_type)
            specs.append(f"{prefix}:{subject}:{_triplet_to_rwx_string(triplet)}")
    return ",".join(specs)


def read_current_mode(path: str) -> str:
    """Return the current 3-digit octal mode for *path*."""
    st = os.stat(path)
    return _mode_octal(st.st_mode)


def read_current_owner_group(path: str) -> tuple[str, str]:
    """Return current owner and group names for *path*."""
    st = os.stat(path)
    owner = ""
    group = ""
    try:
        owner = pwd.getpwuid(st.st_uid).pw_name
    except KeyError:
        pass
    try:
        group = grp.getgrgid(st.st_gid).gr_name
    except KeyError:
        pass
    return owner, group


def read_current_acl(path: str) -> str:
    """Return full getfacl --absolute-names output for *path*."""
    ok, acl_out, _, err = _read_acl(path)
    if not ok:
        raise OSError(err or "getfacl failed")
    return acl_out


def _chmod_path_from_mapping(mapping: dict[str, Any]) -> str | None:
    if mapping.get("tool_id") != "chmod":
        return None
    args = mapping.get("arguments")
    if not isinstance(args, dict):
        return None
    path = args.get("path")
    if not isinstance(path, str) or not path.strip():
        return None
    return path.strip()


def _all_permission_changes_only(group: list[dict[str, Any]]) -> bool:
    for mapping in group:
        args = mapping.get("arguments")
        if not isinstance(args, dict):
            return False
        changes = args.get("permission_changes")
        if not isinstance(changes, list) or not changes:
            return False
        if "mode" in args:
            return False
    return True


def _flatten_permission_changes(group: list[dict[str, Any]]) -> list[dict[str, Any]]:
    combined: list[dict[str, Any]] = []
    for mapping in group:
        args = mapping.get("arguments")
        if not isinstance(args, dict):
            continue
        changes = args.get("permission_changes")
        if isinstance(changes, list):
            combined.extend(changes)
    return combined


def _merge_chmod_permission_changes_group(group: list[dict[str, Any]]) -> dict[str, Any]:
    merged = dict(group[0])
    args = dict(merged.get("arguments") or {})
    args["permission_changes"] = _flatten_permission_changes(group)
    args.pop("mode", None)
    merged["arguments"] = args
    reasonings = [str(m["reasoning"]) for m in group if m.get("reasoning")]
    if reasonings:
        merged["reasoning"] = " | ".join(reasonings)
    absorbed = [str(m["task_id"]) for m in group[1:] if m.get("task_id")]
    if absorbed:
        existing = list(merged.get("absorbed_task_ids") or [])
        merged["absorbed_task_ids"] = existing + absorbed
    return merged


def _rewire_depends_on(
    mappings: list[dict[str, Any]], absorbed_map: dict[str, str]
) -> None:
    if not absorbed_map:
        return

    def resolve(task_id: str) -> str:
        seen: set[str] = set()
        current = task_id
        while current in absorbed_map and current not in seen:
            seen.add(current)
            current = absorbed_map[current]
        return current

    for mapping in mappings:
        deps = mapping.get("depends_on")
        if not isinstance(deps, list):
            continue
        rewired: list[str] = []
        for dep in deps:
            if not isinstance(dep, str) or not dep.strip():
                continue
            target = resolve(dep.strip())
            if target not in rewired:
                rewired.append(target)
        mapping["depends_on"] = rewired


def consolidate_chmod_mappings(
    mappings: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Merge pre-resolve chmod mappings that share a path and use permission_changes only."""
    chmod_by_path: dict[str, list[dict[str, Any]]] = {}
    for mapping in mappings:
        path = _chmod_path_from_mapping(mapping)
        if path is None:
            continue
        chmod_by_path.setdefault(path, []).append(mapping)

    absorbed_map: dict[str, str] = {}
    processed_paths: set[str] = set()
    survivors: list[dict[str, Any]] = []

    for mapping in mappings:
        path = _chmod_path_from_mapping(mapping)
        if path is None:
            survivors.append(mapping)
            continue
        if path in processed_paths:
            continue
        processed_paths.add(path)
        group = chmod_by_path[path]
        if len(group) == 1:
            survivors.append(group[0])
            continue
        if _all_permission_changes_only(group):
            merged = _merge_chmod_permission_changes_group(group)
            survivors.append(merged)
            survivor_id = str(merged.get("task_id", ""))
            for absorbed in group[1:]:
                absorbed_id = absorbed.get("task_id")
                if isinstance(absorbed_id, str) and survivor_id:
                    absorbed_map[absorbed_id] = survivor_id
        else:
            survivors.extend(group)

    _rewire_depends_on(survivors, absorbed_map)
    return survivors, absorbed_map


def dedupe_identical_chmod_mappings(mappings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove post-resolve chmod mappings with identical path and mode."""
    absorbed_map: dict[str, str] = {}
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    survivors: list[dict[str, Any]] = []

    for mapping in mappings:
        if mapping.get("tool_id") != "chmod":
            survivors.append(mapping)
            continue
        args = mapping.get("arguments")
        if not isinstance(args, dict):
            survivors.append(mapping)
            continue
        path = args.get("path")
        mode = args.get("mode")
        if not isinstance(path, str) or not path.strip():
            survivors.append(mapping)
            continue
        if not isinstance(mode, str) or not mode.strip():
            survivors.append(mapping)
            continue
        key = (path.strip(), mode.strip())
        if key not in seen:
            seen[key] = mapping
            survivors.append(mapping)
            continue
        survivor = seen[key]
        absorbed_id = mapping.get("task_id")
        survivor_id = survivor.get("task_id")
        if isinstance(absorbed_id, str) and isinstance(survivor_id, str):
            absorbed_map[absorbed_id] = survivor_id
            absorbed = list(survivor.get("absorbed_task_ids") or [])
            absorbed.append(absorbed_id)
            survivor["absorbed_task_ids"] = absorbed

    _rewire_depends_on(survivors, absorbed_map)
    return survivors


def apply_chmod_changes_symbolic(changes: list[dict[str, Any]]) -> str:
    """Convert permission_changes into a deterministic symbolic chmod string (e.g. g+x,u-w)."""
    parts = []
    for change in changes:
        who = str(change.get("who", "")).lower()
        perm = str(change.get("permission", "")).lower()
        action = str(change.get("action", "")).lower()

        if who == "owner":
            who_char = "u"
        elif who == "group":
            who_char = "g"
        elif who == "others":
            who_char = "o"
        elif who == "all":
            who_char = "a"
        else:
            continue

        if perm == "read":
            perm_char = "r"
        elif perm == "write":
            perm_char = "w"
        elif perm == "execute":
            perm_char = "x"
        else:
            continue

        op_char = "+" if action == "grant" else "-"
        parts.append(f"{who_char}{op_char}{perm_char}")

    # Sort and dedupe so identical permissions generate identical strings.
    parts = sorted(set(parts))
    return ",".join(parts)
