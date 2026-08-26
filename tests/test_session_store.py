"""Tests for in-memory session store TTL and access tracking."""

from __future__ import annotations

from unittest.mock import patch

from apps.core import container


def setup_function() -> None:
    container.SESSION_STORE.clear()


def teardown_function() -> None:
    container.SESSION_STORE.clear()


def test_session_put_sets_last_accessed():
    with patch("apps.core.container.time.time", return_value=1000.0):
        container.session_put("s1", {"status": "processing"})

    assert container.SESSION_STORE["s1"]["_last_accessed"] == 1000.0


def test_session_get_refreshes_last_accessed():
    container.SESSION_STORE["s1"] = {"status": "processing", "_last_accessed": 100.0}

    with patch("apps.core.container.time.time", return_value=2000.0):
        container.session_get("s1")

    assert container.SESSION_STORE["s1"]["_last_accessed"] == 2000.0


def test_session_update_refreshes_last_accessed():
    container.SESSION_STORE["s1"] = {"status": "processing", "_last_accessed": 100.0}

    with patch("apps.core.container.time.time", return_value=3000.0):
        assert container.session_update("s1", status="clarifying") is True

    assert container.SESSION_STORE["s1"]["status"] == "clarifying"
    assert container.SESSION_STORE["s1"]["_last_accessed"] == 3000.0


def test_cleanup_removes_stale_sessions_on_put():
    container.SESSION_STORE["stale"] = {
        "status": "complete",
        "_last_accessed": 0.0,
    }
    container.SESSION_STORE["fresh"] = {
        "status": "processing",
        "_last_accessed": 100000.0,
    }

    with patch("apps.core.container.time.time", return_value=100000.0):
        container.session_put("new", {"status": "processing"})

    assert "stale" not in container.SESSION_STORE
    assert "fresh" in container.SESSION_STORE
    assert "new" in container.SESSION_STORE
