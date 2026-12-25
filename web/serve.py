"""Serve the site and explorer on this computer, together with an Agent Map workspace folder. Read only.

    python web/serve.py [workspace] [--port 8420]

Standard library only. The explorer then follows the workspace as an agent writes to it.
"""

import argparse
import json
import os
import re
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

WEB = Path(__file__).resolve().parent


def index(root: Path) -> dict:
    """What the explorer needs to notice change: line counts per record kind, and files with size and time."""
    records = {p.stem: p.read_bytes().count(b"\n") for p in sorted((root / "records").glob("*.jsonl"))}
    files = [
        dict(path=str(p.relative_to(root)), size=p.stat().st_size, changed=int(p.stat().st_mtime))
        for p in sorted((root / "files").rglob("*"))
        if p.is_file()
    ]
    return dict(name=root.parent.name if root.name in (".agentmap", "agentmap") else root.name, records=records, files=files)


class Handler(SimpleHTTPRequestHandler):
    extensions_map = SimpleHTTPRequestHandler.extensions_map | {
        ".js": "text/javascript", ".webp": "image/webp", ".jsonl": "application/x-ndjson", ".woff2": "font/woff2",
        ".md": "text/plain; charset=utf-8",
    }  # fmt: skip

    def __init__(self, *a, workspace: Path, **k):
        self.workspace = workspace
        super().__init__(*a, directory=str(WEB), **k)

    def translate_path(self, path):
        path = unquote(urlsplit(path).path)
        if not path.startswith("/workspace/"):
            return super().translate_path(path)
        full = (self.workspace / path.removeprefix("/workspace/")).resolve()
        inside = any(full.is_relative_to(self.workspace / d) for d in ("records", "files"))
        return str(full) if inside and full.is_file() else str(self.workspace / "no-such-file")

    def do_GET(self):
        if not self.local():
            return
        if urlsplit(self.path).path == "/workspace/index.json":
            body = json.dumps(index(self.workspace)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        part = re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
        full = self.translate_path(self.path)
        if part and os.path.isfile(full):
            size, a, b = os.path.getsize(full), *map(int, part.groups())
            b = min(b, size - 1)
            if a <= b:
                self.send_response(206)
                self.send_header("Content-Type", self.guess_type(full))
                self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
                self.send_header("Content-Length", str(b - a + 1))
                self.end_headers()
                with open(full, "rb") as f:
                    f.seek(a)
                    self.wfile.write(f.read(b - a + 1))
                return
        super().do_GET()

    def do_HEAD(self):
        if self.local():
            super().do_HEAD()

    def local(self) -> bool:
        """Refuse requests a web page elsewhere could trigger by pointing its own name at this computer."""
        host = self.headers.get("Host", "").rsplit(":", 1)[0]
        if host in ("localhost", "127.0.0.1", "[::1]"):
            return True
        self.send_error(403, "This server answers to localhost only")
        return False

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *a):
        pass


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("workspace", nargs="?", default=os.environ.get("AGENTMAP_HOME") or ".agentmap")
    p.add_argument("--port", type=int, default=8420)
    a = p.parse_args()
    ws = Path(a.workspace).resolve()
    server = ThreadingHTTPServer(("127.0.0.1", a.port), partial(Handler, workspace=ws))
    print(f"Site      http://localhost:{a.port}/\nExplorer  http://localhost:{a.port}/explore/?at=/workspace/\nShowing   {ws}")
    server.serve_forever()


if __name__ == "__main__":
    main()
