"""Whitelist registry: allowed tool IDs and executable lookup."""

from __future__ import annotations

import logging
from collections.abc import Callable
from functools import partial
from typing import Any

from tools.common_invoker import invoke
from tools.tool_docs import DEFAULT_ALLOWED

logger = logging.getLogger(__name__)


class WhitelistRegistry:
    """Whitelist enforcement and executable resolution. RAG lives in LoggerRetriever."""

    def __init__(self, whitelist_path: str | None = None) -> None:
        _ = whitelist_path
        self._allowed = list(DEFAULT_ALLOWED)
        logger.info("WhitelistRegistry: %s allowed tools", len(self._allowed))

    def is_allowed(self, tool_id: str) -> bool:
        return tool_id in self._allowed

    def get_allowed_ids(self) -> list[str]:
        return list(self._allowed)

    def get_executable(self, tool_id: str) -> Callable[..., dict[str, Any]] | None:
        if not self.is_allowed(tool_id):
            return None
        return partial(invoke, tool_id)


_registry: WhitelistRegistry | None = None


def get_registry() -> WhitelistRegistry:
    global _registry
    if _registry is None:
        _registry = WhitelistRegistry()
    return _registry
