"""`agentmap explore`: the explorer from web/ on the current workspace, in the browser, following it live."""

from __future__ import annotations

import argparse
import importlib.util
import sys
import webbrowser
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path

from agentmap.core import AgentMapError, Workspace

PORT = 8420


def _site():
    """web/serve.py, from the installed package or from the repository."""
    here = Path(__file__).resolve()
    for folder in (here.parents[1] / "_web", here.parents[3] / "web"):
        if (folder / "serve.py").is_file() and (folder / "explore").is_dir():
            spec = importlib.util.spec_from_file_location("agentmap_web_serve", folder / "serve.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    raise AgentMapError("the explorer is not part of this installation")


def server(ws: Workspace, port: int) -> ThreadingHTTPServer:
    site = _site()

    class Handler(site.Handler):
        def do_GET(self):
            if self.path == "/" and not (site.WEB / "index.html").exists():
                self.send_response(302)
                self.send_header("Location", "/explore/?at=/workspace/")
                self.end_headers()
                return
            super().do_GET()

    return ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, workspace=ws.root))


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="agentmap explore", description=__doc__)
    parser.add_argument("--port", type=int, help=f"default {PORT}, or any free one if that is taken")
    parser.add_argument("--no-browser", action="store_true", help="only print the address")
    args = parser.parse_args(argv)
    ws = Workspace()
    try:
        running = server(ws, args.port or PORT)
    except OSError as e:
        if args.port:
            raise AgentMapError(f"port {args.port} cannot be used: {e.strerror}") from e
        running = server(ws, 0)
    address = f"http://localhost:{running.server_port}/explore/?at=/workspace/"
    print(f"{address}\nshows {ws.root}; Ctrl+C ends it", file=sys.stderr, flush=True)
    if not args.no_browser:
        webbrowser.open(address)
    running.serve_forever()
    return 0
