"""A polite HTTP client: identifies itself, paces each host, honours Retry-After, and caches answers.

Pacing and "this host asked us to wait" live in small files under the cache folder, so every process on a
machine shares them. A host that throttles us is left alone until the time it named.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from agentmap.core import AgentMapError

# Seconds between requests. Wikimedia allows 10 a minute to clients without contact details, 200 with them.
_WIKIMEDIA = ("wikimedia.org", "wikipedia.org", "wikidata.org")
_PACE = {"upload.wikimedia.org": 0.5, "query.wikidata.org": 1.5, "www.loc.gov": 3.5, "archive.org": 1.0}
_DAY = 86400


class Throttled(AgentMapError):
    """A source asked us to wait longer than the caller was willing to."""

    def __init__(self, host: str, wait: float):
        self.host, self.wait = host, wait
        super().__init__(f"{host} asks this address to wait {wait:.0f} s before the next request")


class Unavailable(AgentMapError):
    """A source did not answer, or answered with an error."""


def _contact() -> str | None:
    return os.environ.get("AGENTMAP_CONTACT") or None


def user_agent() -> str:
    """Generic on purpose. Whoever runs this may add a contact address or URL through AGENTMAP_CONTACT."""
    contact = _contact()
    about = f"{contact}; place research" if contact else "place research"
    return f"AgentMap/0.0.1 ({about}) python-httpx/{httpx.__version__}"


class Http:
    def __init__(
        self,
        cache: str | Path | None = None,
        patience: float = 60,
        transport: httpx.BaseTransport | None = None,
    ):
        """`patience` is the longest total wait, in seconds, one request may spend on a throttling host."""
        base = cache or os.environ.get("AGENTMAP_CACHE") or Path.home() / ".cache" / "agentmap"
        self.cache = Path(base) / "http"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.patience = patience
        self._client = httpx.Client(
            headers={"User-Agent": user_agent()},
            timeout=httpx.Timeout(30, connect=10),
            follow_redirects=True,
            transport=transport,
        )

    def _interval(self, host: str) -> float:
        if host in _PACE:
            return _PACE[host]
        if host.endswith(_WIKIMEDIA):
            return 0.4 if _contact() else 6.5
        return 1.0

    @contextmanager
    def _turn(self, host: str, deadline: float) -> Iterator[dict[str, float]]:
        """Hold this host's turn: one request at a time per host and machine, spaced, never before `until`."""
        path = self.cache / f"{hashlib.sha256(host.encode()).hexdigest()[:16]}.host"
        with path.open("a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            state = json.loads(f.read() or "{}")
            now = time.time()
            ready = max(state.get("until", 0), state.get("last", 0) + self._interval(host))
            if ready > max(now, deadline):
                raise Throttled(host, ready - now)
            time.sleep(max(0.0, ready - now))
            state["last"] = time.time()
            try:
                yield state
            finally:
                f.seek(0)
                f.truncate()
                f.write(json.dumps(state))

    def _send(self, method: str, url: str, sink: Path | None = None, limit: int | None = None, **kw) -> bytes:
        host = urlsplit(url).hostname or ""
        deadline = time.time() + self.patience
        failures = 0
        while True:
            try:
                with self._turn(host, deadline) as state, self._client.stream(method, url, **kw) as r:
                    if r.status_code in (429, 503, 504):
                        after = r.headers.get("retry-after", "")
                        state["until"] = time.time() + (float(after) if after.isdigit() else 10 * 2**failures)
                        failures += 1
                        if failures > 5:
                            raise Unavailable(f"{host} answered {r.status_code} {failures} times")
                        continue
                    if r.status_code >= 400:
                        raise Unavailable(f"{host} answered {r.status_code} for {r.url}")
                    if sink is None:
                        return r.read()
                    self._save(r, sink, limit)
                    return b""
            except httpx.HTTPError as e:
                failures += 1
                if failures > 2 or time.time() > deadline:
                    raise Unavailable(f"{host} cannot be reached: {type(e).__name__}") from e
                time.sleep(failures)

    @staticmethod
    def _save(r: httpx.Response, sink: Path, limit: int | None) -> None:
        size = int(r.headers.get("content-length") or 0)
        if limit and size > limit:
            raise Unavailable(f"file is {size / 1e6:.0f} MB, limit is {limit / 1e6:.0f} MB: {r.url}")
        sink.parent.mkdir(parents=True, exist_ok=True)
        part = sink.with_name(f"{sink.name}.{os.getpid()}.part")
        try:
            got = 0
            with part.open("wb") as f:
                for chunk in r.iter_bytes(1 << 18):
                    got += len(chunk)
                    if limit and got > limit:
                        raise Unavailable(f"file is above the limit of {limit / 1e6:.0f} MB: {r.url}")
                    f.write(chunk)
            part.replace(sink)
        finally:
            part.unlink(missing_ok=True)

    def json(self, url: str, params: dict[str, Any] | None = None, *, ttl: float = 30 * _DAY, **kw) -> Any:
        """GET JSON, answered from the cache when it is younger than `ttl` seconds."""
        body = self.bytes(url, params, ttl=ttl, **kw)
        try:
            return json.loads(body)
        except ValueError as e:
            raise Unavailable(f"{urlsplit(url).hostname} did not answer with JSON") from e

    def bytes(self, url: str, params: dict[str, Any] | None = None, *, ttl: float = 30 * _DAY, **kw) -> bytes:
        key = hashlib.sha256(json.dumps([url, params, kw], sort_keys=True).encode()).hexdigest()
        path = self.cache / key[:2] / key
        if path.exists() and time.time() - path.stat().st_mtime < ttl:
            return path.read_bytes()
        body = self._send("GET", url, params=params, **kw)
        path.parent.mkdir(exist_ok=True)
        part = path.with_name(f"{key}.{os.getpid()}.part")
        part.write_bytes(body)
        part.replace(path)
        return body

    def download(self, url: str, sink: Path, limit: int | None = None) -> Path:
        """Stream a file to `sink` unless it is already there. `limit` is in bytes."""
        if not sink.exists():
            self._send("GET", url, sink=sink, limit=limit)
        return sink
