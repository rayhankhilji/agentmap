"""Files of the imagery sources, kept on disk. Pace, retries and safety come from `agentmap.core.http`."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from agentmap.core import AgentMapError, http

from . import budget

WEEK = 7 * 24 * 3600


class Net:
    """`max_age` is in seconds; None keeps a response for good, which is right for pictures."""

    def __init__(self, root: Path | None = None, transport: httpx.BaseTransport | None = None):
        self.live = transport is None
        self.no_share_alike = False  # what the request at hand accepts; see `api.index`
        self.listed: list = []  # the pictures known round the place asked for last
        self.withheld = 0  # requests not made because of a source's limit
        self.root = root or http.cache_dir() / "street"
        self._client = httpx.Client(transport=transport) if transport else http.client()
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    def file(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        max_age: float | None = None,
        suffix: str = "",
        missing_ok: bool = False,
        keep: int = 0,
    ) -> Path:
        """Fetch a URL and return the cached file. Headers are never written to disk. For `keep` see `budget`."""
        full = str(httpx.URL(url, params=params) if params else httpx.URL(url))
        key = hashlib.sha256(full.encode()).hexdigest()
        path = self.root / urlsplit(full).hostname / key[:2] / (key + suffix)
        with self._guard:
            lock = self._locks.setdefault(key, threading.Lock())
        with lock:
            if path.exists() and (max_age is None or time.time() - path.stat().st_mtime < max_age):
                return path
            data = self._get(full, headers, missing_ok, keep)
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=path.parent)
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
            return path

    def files(self, urls: Sequence[str], **kw: Any) -> list[Path]:
        """Several at once; most of the time of a small request is waiting."""
        if len(urls) < 2:
            return [self.file(u, **kw) for u in urls]
        with ThreadPoolExecutor(min(len(urls), 6)) as pool:
            return list(pool.map(lambda u: self.file(u, **kw), urls))

    def json(self, url: str, **kw: Any) -> Any:
        kw.setdefault("max_age", WEEK)
        return json.loads(self.file(url, **kw).read_bytes())

    def _get(self, url: str, headers: dict[str, str] | None, missing_ok: bool, keep: int = 0) -> bytes:
        host = urlsplit(url).hostname or ""
        if self.live:
            try:
                budget.check(host, keep)
            except budget.Spent:
                self.withheld += 1
                raise
        try:
            waits = {"extensions": {"patience": 5}} if host in budget.HOSTS else {}
            r = self._client.get(url, headers=headers, **waits)
        except AgentMapError as e:
            if self.live and "answered 429" in str(e):
                budget.refused(host)
            if self.live and "allows only so many" in str(e):  # another process was faster
                self.withheld += 1
                budget.check(host)
            raise
        if r.status_code == 200:
            return r.content
        if missing_ok and r.status_code in (204, 404):
            return b""
        raise AgentMapError(f"{urlsplit(url).hostname} did not answer usefully (HTTP {r.status_code})")
