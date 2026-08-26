#!/usr/bin/env python3
"""
Create or reset the IBSS filesystem-access-control test fixture.

The script is idempotent:
- Existing users and groups are not recreated.
- Missing users/groups are created.
- Existing users are only added to missing required group memberships.
- Fixture ownership and permissions are restored on every run.
- File contents are reset by default; use --preserve-content to keep existing
  contents while still restoring ownership and permissions.

Run as root:
    sudo python3 scripts/setup_test_environment.py

Set IBSS_ROOT to point at the repository root when it is not the default parent
of this script.

POSIX ACL test cases require the `setfacl` and `getfacl` commands. This script
does not install packages. When setfacl is available, old access/default ACLs
are removed so the fixture starts from a clean baseline.
"""

from __future__ import annotations

import argparse
import grp
import os
import pwd
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from typing import Iterable


IBSS_ROOT = Path(os.environ.get("IBSS_ROOT", Path(__file__).resolve().parent.parent))
TEST_ROOT = IBSS_ROOT / "test_folder"
SUBFOLDER = TEST_ROOT / "subfolder"
NESTED = SUBFOLDER / "nested"
OUTSIDE_TARGET = IBSS_ROOT / "outside_target.txt"
OUTSIDE_LINK = SUBFOLDER / "outside_link"

GROUPS = ("admins", "devs")

USERS = {
    "ubuntu": {"primary_group": "admins", "required_groups": ("admins",)},
    "intern": {"primary_group": "devs", "required_groups": ("devs",)},
    "admin1": {"primary_group": "admins", "required_groups": ("admins",)},
    "dev1": {"primary_group": "devs", "required_groups": ("devs",)},
}

DIRECTORIES = (
    (IBSS_ROOT, "ubuntu", "admins", 0o755),
    (TEST_ROOT, "ubuntu", "admins", 0o755),
    (SUBFOLDER, "ubuntu", "devs", 0o770),
    (NESTED, "intern", "devs", 0o770),
)

FILES = (
    (
        TEST_ROOT / "test1.txt",
        "ubuntu",
        "admins",
        0o640,
        "IBSS test file 1\n",
    ),
    (
        TEST_ROOT / "test2.txt",
        "intern",
        "devs",
        0o660,
        "IBSS test file 2\n",
    ),
    (
        TEST_ROOT / "test3.txt",
        "dev1",
        "devs",
        0o600,
        "IBSS owner-only developer test file\n",
    ),
    (
        TEST_ROOT / "admin.txt",
        "admin1",
        "admins",
        0o640,
        "IBSS administrators test file\n",
    ),
    (
        TEST_ROOT / "public.txt",
        "ubuntu",
        "devs",
        0o644,
        "IBSS publicly readable test file\n",
    ),
    (
        TEST_ROOT / "script.sh",
        "ubuntu",
        "devs",
        0o750,
        "#!/usr/bin/env bash\nprintf 'IBSS script fixture\\n'\n",
    ),
    (
        SUBFOLDER / "dev_notes.txt",
        "dev1",
        "devs",
        0o660,
        "IBSS developer notes\n",
    ),
    (
        SUBFOLDER / "build.sh",
        "intern",
        "devs",
        0o750,
        "#!/usr/bin/env bash\nprintf 'IBSS build fixture\\n'\n",
    ),
    (
        SUBFOLDER / "shared.txt",
        "ubuntu",
        "devs",
        0o660,
        "IBSS shared test file\n",
    ),
    (
        SUBFOLDER / "private.txt",
        "admin1",
        "admins",
        0o600,
        "IBSS private administrators file\n",
    ),
    (
        NESTED / "nested.txt",
        "intern",
        "devs",
        0o640,
        "IBSS nested test file\n",
    ),
    (
        OUTSIDE_TARGET,
        "admin1",
        "admins",
        0o640,
        "External target used to verify that recursive policies do not follow symlinks.\n",
    ),
)


def run(command: Iterable[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    argv = [str(part) for part in command]
    print("+", " ".join(argv))
    return subprocess.run(argv, check=check, text=True, capture_output=False)


def require_root() -> None:
    if os.geteuid() != 0:
        raise SystemExit("This setup modifies users, groups, ownership, and modes. Run it with sudo/root.")


def ensure_group(name: str) -> None:
    try:
        grp.getgrnam(name)
        print(f"Group exists; keeping it: {name}")
    except KeyError:
        run(("groupadd", name))
        print(f"Created missing group: {name}")


def ensure_user(name: str, primary_group: str) -> None:
    try:
        pwd.getpwnam(name)
        print(f"User exists; keeping account settings: {name}")
        return
    except KeyError:
        pass

    run(
        (
            "useradd",
            "--create-home",
            "--shell",
            "/bin/bash",
            "--gid",
            primary_group,
            name,
        )
    )
    print(f"Created missing user: {name}")


def user_is_in_group(user: str, group: str) -> bool:
    user_record = pwd.getpwnam(user)
    group_record = grp.getgrnam(group)
    return user_record.pw_gid == group_record.gr_gid or user in group_record.gr_mem


def ensure_membership(user: str, group: str) -> None:
    if user_is_in_group(user, group):
        print(f"Membership exists: {user} -> {group}")
        return
    run(("usermod", "--append", "--groups", group, user))
    print(f"Added missing membership: {user} -> {group}")


def ids(owner: str, group: str) -> tuple[int, int]:
    return pwd.getpwnam(owner).pw_uid, grp.getgrnam(group).gr_gid


def ensure_directory(path: Path) -> None:
    if path.exists() and not path.is_dir():
        raise RuntimeError(f"Expected a directory but found another object type: {path}")
    path.mkdir(parents=True, exist_ok=True)


def ensure_regular_file(path: Path, content: str, preserve_content: bool) -> None:
    if path.exists() and not path.is_file():
        raise RuntimeError(f"Expected a regular file but found another object type: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or not preserve_content:
        path.write_text(content, encoding="utf-8")
    else:
        path.touch(exist_ok=True)


def clear_extended_acls(root: Path) -> None:
    setfacl = shutil.which("setfacl")
    getfacl = shutil.which("getfacl")
    if not setfacl:
        print(
            "WARNING: setfacl is not installed. Base Unix modes will be reset, "
            "but old extended/default ACLs cannot be cleared. ACL-focused test "
            "cases require the system's POSIX ACL tools.",
            file=sys.stderr,
        )
        return

    run((setfacl, "-R", "-b", str(root)))

    for current, directories, _files in os.walk(root):
        run((setfacl, "-k", current), check=False)
        for directory in directories:
            run((setfacl, "-k", str(Path(current) / directory)), check=False)

    if not getfacl:
        print(
            "WARNING: getfacl is not installed; ACL verification commands in "
            "the test suite will not be available.",
            file=sys.stderr,
        )


def configure_symlink() -> None:
    if OUTSIDE_LINK.is_symlink():
        current_target = os.readlink(OUTSIDE_LINK)
        if current_target == str(OUTSIDE_TARGET):
            return
        OUTSIDE_LINK.unlink()
    elif OUTSIDE_LINK.exists():
        raise RuntimeError(
            f"Refusing to replace non-symlink object at fixture path: {OUTSIDE_LINK}"
        )

    OUTSIDE_LINK.symlink_to(OUTSIDE_TARGET)


def apply_metadata(path: Path, owner: str, group: str, mode: int) -> None:
    uid, gid = ids(owner, group)
    os.chown(path, uid, gid)
    os.chmod(path, mode)


def apply_symlink_ownership(owner: str, group: str) -> None:
    uid, gid = ids(owner, group)
    if hasattr(os, "lchown"):
        os.lchown(OUTSIDE_LINK, uid, gid)


def mode_string(path: Path) -> str:
    return stat.filemode(path.lstat().st_mode)


def verify_baseline() -> None:
    failures: list[str] = []

    for path, owner, group, mode in DIRECTORIES:
        info = path.stat()
        actual_owner = pwd.getpwuid(info.st_uid).pw_name
        actual_group = grp.getgrgid(info.st_gid).gr_name
        actual_mode = stat.S_IMODE(info.st_mode)
        if (actual_owner, actual_group, actual_mode) != (owner, group, mode):
            failures.append(
                f"{path}: expected {owner}:{group} {mode:04o}, "
                f"got {actual_owner}:{actual_group} {actual_mode:04o}"
            )

    for path, owner, group, mode, _content in FILES:
        info = path.stat()
        actual_owner = pwd.getpwuid(info.st_uid).pw_name
        actual_group = grp.getgrgid(info.st_gid).gr_name
        actual_mode = stat.S_IMODE(info.st_mode)
        if (actual_owner, actual_group, actual_mode) != (owner, group, mode):
            failures.append(
                f"{path}: expected {owner}:{group} {mode:04o}, "
                f"got {actual_owner}:{actual_group} {actual_mode:04o}"
            )

    for user, settings in USERS.items():
        for group in settings["required_groups"]:
            if not user_is_in_group(user, group):
                failures.append(f"Missing group membership: {user} -> {group}")

    if not OUTSIDE_LINK.is_symlink() or os.readlink(OUTSIDE_LINK) != str(OUTSIDE_TARGET):
        failures.append(f"Invalid fixture symlink: {OUTSIDE_LINK}")

    if failures:
        print("\nBaseline verification failed:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        raise SystemExit(1)

    print("\nBaseline verification passed.")
    print("Required memberships:")
    for user, settings in USERS.items():
        print(f"  {user}: {', '.join(settings['required_groups'])}")
    print("Fixture objects:")
    for path, owner, group, mode in DIRECTORIES:
        print(f"  {mode_string(path)} {owner}:{group} {path}")
    for path, owner, group, mode, _content in FILES:
        print(f"  {mode_string(path)} {owner}:{group} {path}")
    print(f"  symlink {OUTSIDE_LINK} -> {OUTSIDE_TARGET}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preserve-content",
        action="store_true",
        help="Do not overwrite the contents of fixture files that already exist.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    require_root()

    for group in GROUPS:
        ensure_group(group)

    for user, settings in USERS.items():
        ensure_user(user, settings["primary_group"])

    for user, settings in USERS.items():
        for group in settings["required_groups"]:
            ensure_membership(user, group)

    for path, _owner, _group, _mode in DIRECTORIES:
        ensure_directory(path)

    for path, _owner, _group, _mode, content in FILES:
        ensure_regular_file(path, content, args.preserve_content)

    configure_symlink()
    clear_extended_acls(TEST_ROOT)

    for path, owner, group, mode, _content in FILES:
        apply_metadata(path, owner, group, mode)

    for path, owner, group, mode in reversed(DIRECTORIES):
        apply_metadata(path, owner, group, mode)

    apply_symlink_ownership("ubuntu", "devs")
    verify_baseline()


if __name__ == "__main__":
    main()
