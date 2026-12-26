"""HTTP API for programs on this machine.

    GET  /tools            names, descriptions, JSON schemas
    POST /tools/<name>     arguments as a JSON object; 200 result, 202 a job, 400 an expected failure
    GET  /jobs[/<id>]      jobs, or the state or result of one
    GET  /files/<path>     a file from the workspace

It listens on the loopback interface only, answers only requests addressed to it by a local name, and refuses
requests that a web page in a browser sends, so a site the person visits cannot reach it.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from anyio import to_thread
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from agentmap.core import AgentMapError, Workspace, picture

from . import catalog, jobs
from .present import Shown

LOCAL = {"localhost", "127.0.0.1", "[::1]"}


def _error(message: str, status: int = 400) -> JSONResponse:
    return JSONResponse({"error": message}, status)


async def _tools(_: Request) -> Response:
    return JSONResponse(
        [
            {"name": t.name, "description": t.description, "parameters": catalog.schema(t)}
            for t in catalog.tools().values()
        ]
    )


async def _wait(job: jobs.Job) -> Response:
    ended = await to_thread.run_sync(job.finished.wait, jobs.WAIT_S, abandon_on_cancel=True)
    told = None if ended else jobs.hand_over(job)
    if job.finished.is_set():
        if job.error:
            return _error(str(job.error))
        return _shown(job.shown)
    return JSONResponse(told, 202)


def _shown(shown: Shown | None) -> Response:
    assert shown
    return JSONResponse(shown.data)


async def _call(request: Request) -> Response:
    if request.headers.get("content-type", "").split(";")[0].strip() != "application/json":
        return _error("the request needs Content-Type: application/json", 415)
    try:
        given: Any = json.loads(await request.body() or b"{}")
    except ValueError as e:
        return _error(f"the body is not JSON: {e}")
    if not isinstance(given, dict):
        return _error("the body is a JSON object of arguments")
    return await _wait(jobs.start(catalog.find(request.path_params["name"]).name, given))


async def _jobs(request: Request) -> Response:
    if not (id := request.path_params.get("id")):
        return JSONResponse(jobs.listing())
    found = jobs.resume(id)
    if isinstance(found, jobs.Job):
        return await _wait(found)
    return _shown(found) if isinstance(found, Shown) else JSONResponse(found, 202)


async def _files(request: Request) -> Response:
    path = Workspace().path(request.path_params["path"])
    if not path.is_file():
        return _error("no such file in the workspace", 404)
    return FileResponse(
        path, headers={"Content-Security-Policy": "sandbox", "X-Content-Type-Options": "nosniff"}
    )


class _LocalOnly:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            headers = {k.decode("latin-1"): v.decode("latin-1") for k, v in scope["headers"]}
            host = headers.get("host", "").rsplit(":", 1)[0]
            if host not in LOCAL or "origin" in headers or headers.get("sec-fetch-site", "none") != "none":
                return await _error("only programs on this machine may use this", 403)(scope, receive, send)
        await self.app(scope, receive, send)


def app() -> Starlette:
    application = Starlette(
        routes=[
            Route("/tools", _tools),
            Route("/tools/{name}", _call, methods=["POST"]),
            Route("/jobs", _jobs),
            Route("/jobs/{id}", _jobs),
            Route("/files/{path:path}", _files),
        ],
        exception_handlers={AgentMapError: lambda _, e: _error(str(e))},
    )
    application.add_middleware(_LocalOnly)
    return application


def main(argv: list[str]) -> int:
    import uvicorn

    parser = argparse.ArgumentParser(prog="agentmap serve", description="HTTP API on this machine.")
    parser.add_argument("--port", type=int, default=8765)
    port = parser.parse_args(argv).port
    from .cli import settle

    settle()
    picture.keep_no_spare_memory()
    print(f"http://127.0.0.1:{port}/tools  workspace {Workspace().root}", file=sys.stderr)
    uvicorn.run(app(), host="127.0.0.1", port=port, log_level="warning")
    return 0
