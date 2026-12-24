"""MCP server: every registered tool, over stdio."""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from agentmap.core import discover


def build() -> FastMCP:
    server = FastMCP("agentmap")
    for t in discover():
        server.add_tool(
            t.fn,
            name=t.name,
            description=t.description,
            annotations=ToolAnnotations(readOnlyHint=t.read_only),
        )
    return server
