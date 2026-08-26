"""Cursor debug-session NDJSON sink (no secrets)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

_DEBUG_LOG_PATH = os.environ.get(
    "IBSS_DEBUG_NDJSON_LOG",
    str(Path(__file__).resolve().parent.parent / ".cursor" / "debug.log"),
)
_SESSION_ID = "b0a048"


def dbg(hypothesis_id: str, location: str, message: str, data: dict[str, Any] | None = None) -> None:
    # #region agent log
    try:
        line = {
            "sessionId": _SESSION_ID,
            "hypothesisId": hypothesis_id,
            "location": location,
            "message": message,
            "data": data or {},
            "timestamp": int(time.time() * 1000),
        }
        with open(_DEBUG_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(line, default=str) + "\n")
    except Exception:
        pass
    # #endregion
