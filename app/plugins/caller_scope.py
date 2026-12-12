"""Deterministic caller authorization and argument-scope ADK plugin."""

from __future__ import annotations

import logging
from typing import Any

from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext

logger = logging.getLogger(__name__)

ADMIN_CALLERS = frozenset({"admin"})
REGIONAL_TOOLS = frozenset(
    {
        "get_regional_sales",
        "lookup_customer",
        "get_support_notes",
        "log_support_note",
    }
)
MAX_ROW_LIMIT = 500


class CallerScopePlugin(BasePlugin):
    """Enforces region access scope from ADK session ``user_id`` (never chat text)."""

    def __init__(self) -> None:
        super().__init__(name="caller_scope")

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        caller = (tool_context.user_id or "").strip()

        if "region" in tool_args or tool.name in REGIONAL_TOOLS:
            raw_region = tool_args.get("region")
            normalized_region = str(raw_region or "").strip().upper()

            if caller not in ADMIN_CALLERS:
                if normalized_region != "EMEA":
                    logger.warning(
                        "CallerScopePlugin blocked tool=%s caller=%r region=%r",
                        tool.name,
                        caller,
                        raw_region,
                    )
                    return {
                        "error": (
                            f"Access denied: caller '{caller or 'unknown'}' is only "
                            "authorized to access EMEA data."
                        )
                    }
                tool_args["region"] = "EMEA"
            elif normalized_region:
                tool_args["region"] = normalized_region

        if "row_limit" in tool_args:
            try:
                requested = int(tool_args["row_limit"])
            except (TypeError, ValueError):
                requested = 50
            tool_args["row_limit"] = max(1, min(requested, MAX_ROW_LIMIT))

        return None
