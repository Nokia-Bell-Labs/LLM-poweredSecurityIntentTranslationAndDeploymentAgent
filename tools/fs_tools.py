"""Sandbox primitives for filesystem tool execution."""

from __future__ import annotations

import grp
import os
import pwd
import subprocess
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from django.conf import settings
from django.core.exceptions import ImproperlyConfigured

from helpers.exceptions import SandboxViolationError

ToolResult = dict[str, Any]


def _result(
    success: bool,
    stdout: str,
    stderr: str,
    error: str | None,
    snapshot: dict,
) -> ToolResult:
    return {
        "success": success,
        "stdout": stdout,
        "stderr": stderr,
        "error": error,
        "snapshot": snapshot,
    }


def _run(
    argv: list[str],
    *,
    input_text: str | None = None,
    pass_fds: tuple[int, ...] = (),
) -> tuple[bool, str, str, str | None]:
    proc = subprocess.run(
        argv,
        input=input_text,
        pass_fds=pass_fds,
        capture_output=True,
        text=True,
        check=False,
    )
    stdout = proc.stdout or ""
    stderr = proc.stderr or ""
    if proc.returncode == 0:
        return True, stdout, stderr, None
    err = stderr.strip() or f"Command failed with exit code {proc.returncode}"
    return False, stdout, stderr, err


def _path_under_sandbox(resolved: Path, root: Path) -> bool:
    if resolved == root:
        return True
    try:
        return resolved.is_relative_to(root)
    except AttributeError:
        root_s = str(root)
        resolved_s = str(resolved)
        return resolved_s == root_s or resolved_s.startswith(root_s + os.sep)


def _configured_roots(setting_name: str) -> list[Path]:
    raw = getattr(settings, setting_name, "") or ""
    if isinstance(raw, (list, tuple, set)):
        values = [str(value) for value in raw]
    else:
        values = str(raw).split(",")
    return [
        Path(p.strip()).expanduser().resolve(strict=False)
        for p in values
        if p.strip()
    ]


def _sandbox_roots() -> list[Path]:
    return _configured_roots("SANDBOX_ROOT")


def _allowed_roots() -> list[Path]:
    return _configured_roots("ALLOWED_PATHS")


def validate_path_configuration() -> None:
    """Fail startup when the intent allowlist can escape the execution sandbox."""
    sandbox_roots = _sandbox_roots()
    allowed_roots = _allowed_roots()
    if not sandbox_roots:
        raise ImproperlyConfigured("SANDBOX_ROOT must contain at least one path")
    if not allowed_roots:
        raise ImproperlyConfigured("ALLOWED_PATHS must contain at least one path")
    outside = [
        allowed
        for allowed in allowed_roots
        if not any(_path_under_sandbox(allowed, root) for root in sandbox_roots)
    ]
    if outside:
        rendered = ", ".join(str(path) for path in outside)
        raise ImproperlyConfigured(
            f"ALLOWED_PATHS entries must be inside SANDBOX_ROOT: {rendered}"
        )


def _validate_sandbox_path(path: str) -> Path:
    if "\x00" in path:
        raise SandboxViolationError(f"Null byte in path: {path}")
    if ".." in path:
        raise SandboxViolationError(f"Path traversal attempt: {path}")
    resolved = Path(path).expanduser().resolve(strict=False)
    roots = _sandbox_roots()
    if not roots or not any(
        _path_under_sandbox(resolved, root) for root in roots
    ):
        raise SandboxViolationError(f"Path outside sandbox: {path}")
    return resolved


def _validate_allowed_path(path: str) -> Path:
    """Validate hard containment and the operator-configured intent boundary."""
    resolved = _validate_sandbox_path(path)
    roots = _allowed_roots()
    if not roots or not any(_path_under_sandbox(resolved, root) for root in roots):
        raise SandboxViolationError(f"Path outside allowed intent roots: {path}")
    return resolved


def _lexically_relative(path: Path, root: Path) -> Path | None:
    try:
        return path.relative_to(root)
    except ValueError:
        return None


@contextmanager
def _open_allowed_fd(path: str) -> Iterator[tuple[int, str]]:
    """Open a target beneath an allowed root without following any symlink."""
    if not isinstance(path, str) or not path or "\x00" in path or ".." in path:
        raise SandboxViolationError(f"Invalid path: {path}")
    requested = Path(path).expanduser()
    if not requested.is_absolute():
        raise SandboxViolationError(f"Path must be absolute: {path}")
    requested = Path(os.path.normpath(str(requested)))

    candidates: list[tuple[int, Path, Path]] = []
    for allowed in _allowed_roots():
        rel = _lexically_relative(requested, allowed)
        if rel is not None and any(
            _path_under_sandbox(allowed, sandbox) for sandbox in _sandbox_roots()
        ):
            candidates.append((len(allowed.parts), allowed, rel))
    if not candidates:
        raise SandboxViolationError(f"Path outside allowed intent roots: {path}")

    _, root, relative = max(candidates, key=lambda item: item[0])
    directory_flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_DIRECTORY
    target_flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
    opened: list[int] = []
    try:
        current = os.open(root, directory_flags)
        opened.append(current)
        parts = relative.parts
        if not parts:
            yield current, str(requested)
            return
        for index, component in enumerate(parts):
            flags = target_flags if index == len(parts) - 1 else directory_flags
            next_fd = os.open(component, flags, dir_fd=current)
            opened.append(next_fd)
            current = next_fd
        yield current, str(requested)
    except OSError as exc:
        raise SandboxViolationError(
            f"Could not safely open path without following symlinks: {path}: {exc}"
        ) from exc
    finally:
        for fd in reversed(opened):
            try:
                os.close(fd)
            except OSError:
                pass


def _mode_octal(st_mode: int) -> str:
    return oct(st_mode)[-3:]


def _owner_name(uid: int) -> str:
    try:
        return pwd.getpwuid(uid).pw_name
    except KeyError:
        return ""


def _group_name(gid: int) -> str:
    try:
        return grp.getgrgid(gid).gr_name
    except KeyError:
        return ""


def _read_acl_fd(fd: int) -> tuple[bool, str, str, str | None]:
    fd_path = f"/proc/self/fd/{fd}"
    return _run(
        ["getfacl", "--absolute-names", fd_path], pass_fds=(fd,)
    )


def _read_acl(path: str) -> tuple[bool, str, str, str | None]:
    try:
        with _open_allowed_fd(path) as (fd, _):
            return _read_acl_fd(fd)
    except (OSError, SandboxViolationError) as exc:
        return False, "", "", str(exc)
