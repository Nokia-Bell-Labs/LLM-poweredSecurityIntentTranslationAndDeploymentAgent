"""In-memory session store for workflow state only.

``SESSION_STORE`` keys are ``session_id`` (UUID strings). Values are mutable
session dicts owned by ``apps.intents.session_views``.

All durable data (active intents, execution logs) lives in Neo4j/MongoDB via
LoggerRetrieverModule.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from django.conf import settings

SESSION_STORE: dict[str, dict[str, Any]] = {}
_expired_session_ids: list[str] = []

_store_lock = threading.Lock()

def _cleanup_expired_sessions_unlocked() -> list[str]:
    now = time.time()
    ttl = int(getattr(settings, "SESSION_TTL_SECONDS", 86400))
    expired: list[str] = []
    for session_id in list(SESSION_STORE.keys()):
        state = SESSION_STORE.get(session_id)
        if state is None:
            continue
        last_accessed = state.get("_last_accessed", now)
        if now - last_accessed > ttl:
            del SESSION_STORE[session_id]
            expired.append(session_id)
            _expired_session_ids.append(session_id)
    return expired


def cleanup_expired_sessions() -> list[str]:
    with _store_lock:
        _cleanup_expired_sessions_unlocked()
        expired = list(dict.fromkeys(_expired_session_ids))
        _expired_session_ids.clear()
        return expired


def session_get(session_id: str) -> dict[str, Any] | None:
    with _store_lock:
        _cleanup_expired_sessions_unlocked()
        state = SESSION_STORE.get(session_id)
        if state is not None:
            state["_last_accessed"] = time.time()
        return state


def session_put(session_id: str, state: dict[str, Any]) -> None:
    with _store_lock:
        _cleanup_expired_sessions_unlocked()
        state["_last_accessed"] = time.time()
        SESSION_STORE[session_id] = state


def session_update(session_id: str, **kwargs: Any) -> bool:
    with _store_lock:
        _cleanup_expired_sessions_unlocked()
        s = SESSION_STORE.get(session_id)
        if not s:
            return False
        s.update(kwargs)
        s["_last_accessed"] = time.time()
        return True


def session_delete(session_id: str) -> None:
    with _store_lock:
        SESSION_STORE.pop(session_id, None)
