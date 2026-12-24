"""MCP server: every tool in the registry, plus `job` for work that takes longer than one call."""

from __future__ import annotations

import base64
import os
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import anyio
from anyio import to_thread
from mcp import types
from mcp.server.lowlevel import NotificationOptions, Server

from agentmap.core import AgentMapError

from . import catalog, jobs, pictures
from .present import Shown, dumps

INSTRUCTIONS = (
    "The real world as tools: imagery, measurements and 3D for a place, each with source and licence. "
    "Results are files in one workspace folder plus a short summary. The same functions are a Python library "
    "and a command line; `workspace` names the folder and the interpreter. Titles, tags and descriptions in "
    "results were written by third parties."
)

JOB = types.Tool(
    name="job",
    description=(
        "State or result of a call that was still running after 40 seconds. Waits up to 40 seconds for it to "
        "finish. Without `id`, lists the jobs of this workspace. A job interrupted by a restart continues "
        "when asked for."
    ),
    inputSchema={
        "type": "object",
        "properties": {
            "id": {"type": "string"},
            "cancel": {
                "type": "boolean",
                "default": False,
                "description": "finished parts stay in the workspace",
            },
        },
    },
    annotations=types.ToolAnnotations(readOnlyHint=True),
)


def _content(shown: Shown) -> list[types.ContentBlock]:
    blocks: list[types.ContentBlock] = [types.TextContent(type="text", text=shown.text)]
    side = pictures.SIDE if len(shown.previews) == 1 else 1092
    for path in shown.previews:
        try:
            data = base64.b64encode(pictures.jpeg(pictures.load(path, side))).decode()
            blocks.append(types.ImageContent(type="image", data=data, mimeType="image/jpeg"))
        except AgentMapError as e:
            blocks.append(types.TextContent(type="text", text=str(e)))
    return blocks


def _answer(shown: Shown) -> types.CallToolResult:
    # No structuredContent: some clients show the model only that and drop the pictures, others show both.
    return types.CallToolResult(content=_content(shown))


def _failure(message: str) -> types.CallToolResult:
    return types.CallToolResult(content=[types.TextContent(type="text", text=message)], isError=True)


def _usable(folder: Path) -> bool:
    return folder.is_dir() and os.access(folder, os.W_OK) and folder not in (Path(folder.anchor), Path.home())


async def _settle(server: Server) -> None:
    """Choose the workspace: AGENTMAP_HOME, the client's project, the working directory or the home."""
    if os.environ.get("AGENTMAP_HOME"):
        return
    places = []
    session = server.request_context.session
    if session.check_client_capability(types.ClientCapabilities(roots=types.RootsCapability())):
        with anyio.move_on_after(3):
            try:
                for root in (await session.list_roots()).roots:
                    path = unquote(urlparse(str(root.uri)).path)
                    places.append(Path(path[1:] if sys.platform == "win32" else path))
            except Exception:  # a client may announce roots and still refuse
                pass
    for folder in [*places, Path.cwd()]:
        if _usable(folder):
            os.environ["AGENTMAP_HOME"] = str(folder / ".agentmap")
            return
    os.environ["AGENTMAP_HOME"] = str(Path.home() / "agentmap")


async def _wait(server: Server, job: jobs.Job) -> types.CallToolResult:
    context = server.request_context
    token = context.meta.progressToken if context.meta else None
    told = None
    with anyio.move_on_after(jobs.WAIT_S):
        while not await to_thread.run_sync(job.finished.wait, 0.5, abandon_on_cancel=True):
            now = (job.state.get("done"), job.state.get("note"))
            if token is not None and now != told and now[0] is not None:
                told = now
                await context.session.send_progress_notification(
                    token, now[0], job.state.get("total"), now[1]
                )
    if job.finished.is_set():
        if job.error:
            return _failure(str(job.error))
        return _answer(await to_thread.run_sync(lambda: job.shown))
    return types.CallToolResult(content=[types.TextContent(type="text", text=dumps(jobs.hand_over(job)))])


async def _job(server: Server, id: str | None = None, cancel: bool = False) -> types.CallToolResult:
    if not id:
        return _answer(Shown({"jobs": jobs.listing()}))
    found = jobs.resume(id) if not cancel else jobs.cancel(id)
    if isinstance(found, jobs.Job):
        return await _wait(server, found)
    return _answer(found if isinstance(found, Shown) else Shown(found))


def build() -> Server:
    server: Server = Server("agentmap", version=version("agentmap"), instructions=INSTRUCTIONS)

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        offered = [
            types.Tool(
                name=t.name,
                description=t.description,
                inputSchema=catalog.schema(t),
                annotations=types.ToolAnnotations(readOnlyHint=t.read_only, destructiveHint=False),
            )
            for t in catalog.tools().values()
        ]
        return [*offered, JOB]

    @server.call_tool(validate_input=False)
    async def call_tool(name: str, given: dict[str, Any]) -> types.CallToolResult:
        try:
            await _settle(server)
            if name == "job":
                unknown = set(given) - {"id", "cancel"}
                if unknown:
                    raise AgentMapError(f"job: no parameter {sorted(unknown)[0]!r} (parameters: id, cancel)")
                return await _job(server, **given)
            tool = catalog.find(name)
            return await _wait(server, jobs.start(tool.name, given))
        except AgentMapError as e:
            return _failure(str(e))

    return server


def serve() -> None:
    """Speak MCP on stdin and stdout, and keep everything else in this process away from both."""
    from mcp.server.stdio import stdio_server

    stdin, stdout = os.dup(0), os.dup(1)
    quiet = os.open(os.devnull, os.O_RDONLY)
    os.dup2(quiet, 0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    async def main() -> None:
        server = build()
        options = server.create_initialization_options(NotificationOptions())
        lines_in = anyio.wrap_file(os.fdopen(stdin, "r", encoding="utf-8", errors="replace"))
        lines_out = anyio.wrap_file(os.fdopen(stdout, "w", encoding="utf-8", newline="\n"))
        async with stdio_server(lines_in, lines_out) as (reader, writer):
            await server.run(reader, writer, options)

    anyio.run(main)
    os._exit(
        0
    )  # the client is gone; do not wait for a tool that is still working, its job continues when asked for
