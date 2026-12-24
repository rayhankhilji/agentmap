"""One polite HTTP client for every imagery source: cached, paced per host, patient when told to wait."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from agentmap.core import AgentMapError

USER_AGENT = "agentmap/0.0.1 (open source; street-level imagery client)"
WEEK = 7 * 24 * 3600

# Simultaneous requests per host. Catalogues get few, object stores built for pictures get more.
_PARALLEL = defaultdict(lambda: 2, {"panoramax-storage-public-fast.s3.gra.perf.cloud.ovh.net": 6})


def cache_root() -> Path:
    base = os.environ.get("AGENTMAP_CACHE") or Path.home() / ".cache" / "agentmap"
    return Path(base) / "street"


class Net:
    """`max_age` is in seconds; None keeps a response for good, which is right for pictures."""

    def __init__(self, root: Path | None = None, transport: httpx.BaseTransport | None = None):
        self.root = root or cache_root()
        self._client = httpx.Client(
            headers={"User-Agent": USER_AGENT},
            timeout=httpx.Timeout(60, connect=20),
            follow_redirects=True,
            transport=transport,
        )
        self._slots: dict[str, threading.Semaphore] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    def _slot(self, host: str) -> threading.Semaphore:
        with self._guard:
            return self._slots.setdefault(host, threading.Semaphore(_PARALLEL[host]))

    def file(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        max_age: float | None = None,
        suffix: str = "",
        missing_ok: bool = False,
    ) -> Path:
        """Fetch a URL and return the cached file. Headers are never written to disk."""
        full = str(httpx.URL(url, params=params) if params else httpx.URL(url))
        key = hashlib.sha256(full.encode()).hexdigest()
        path = self.root / urlsplit(full).hostname / key[:2] / (key + suffix)
        with self._guard:
            lock = self._locks.setdefault(key, threading.Lock())
        with lock:
            if path.exists() and (max_age is None or time.time() - path.stat().st_mtime < max_age):
                return path
            data = self._get(full, headers, missing_ok)
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=path.parent)
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
            return path

    def json(self, url: str, **kw: Any) -> Any:
        kw.setdefault("max_age", WEEK)
        return json.loads(self.file(url, **kw).read_bytes())

    def _get(self, url: str, headers: dict[str, str] | None, missing_ok: bool) -> bytes:
        host = urlsplit(url).hostname or ""
        problem = ""
        for attempt in range(4):
            wait = 1.5 * 2**attempt
            with self._slot(host):
                try:
                    r = self._client.get(url, headers=headers)
                except httpx.HTTPError as e:
                    problem = f"{type(e).__name__}"
                    r = None
            if r is not None:
                if r.status_code == 200:
                    return r.content
                if missing_ok and r.status_code in (204, 404):
                    return b""
                problem = f"HTTP {r.status_code}"
                if r.status_code == 429 or r.status_code >= 500:
                    after = r.headers.get("retry-after", "")
                    wait = float(after) if after.isdigit() else wait
                    if wait > 60:
                        problem += f", asks to wait {wait:.0f} s"
                        break
                else:
                    break
            if attempt < 3:
                time.sleep(wait)
        raise AgentMapError(f"{host} did not answer usefully ({problem})")
