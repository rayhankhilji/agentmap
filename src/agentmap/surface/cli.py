"""Command line entry point."""

from __future__ import annotations

import argparse

from agentmap.core import discover


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="agentmap", description="The real world, as tools for agents.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("mcp", help="run the MCP server over stdio")
    sub.add_parser("tools", help="list the available tools")
    args = parser.parse_args(argv)
    if args.command == "mcp":
        from .server import build

        build().run()
    else:
        for t in discover():
            print(f"{t.name}\t{t.area}\t{t.description.splitlines()[0]}")
