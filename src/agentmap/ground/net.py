"""Polite, cached HTTP for open data services."""

from __future__ import annotations

import hashlib
import os
import tempfile
import time
from pathlib import Path

import httpx

from agentmap.core import AgentMapError

_AGENT = "agentmap/0.0 (open source mapping library)"


def cache_dir() -> Path:
    root = os.environ.get("AGENTMAP_CACHE") or Path.home() / ".cache" / "agentmap"
    path = Path(root) / "ground"
    path.mkdir(parents=True, exist_ok=True)
    return path


def put_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def fetch(
    url: str,
    params: dict | None = None,
    *,
    data: dict | None = None,
    max_age_days: float = 30,
    timeout: float = 60,
    tries: int = 3,
) -> bytes:
    """GET (or POST when `data` is given) through a disk cache. Raises AgentMapError with the reason."""
    key = hashlib.sha256(repr((url, sorted((params or {}).items()), sorted((data or {}).items()))).encode())
    path = cache_dir() / "http" / key.hexdigest()[:40]
    if path.exists() and time.time() - path.stat().st_mtime < max_age_days * 86400:
        return path.read_bytes()
    host = httpx.URL(url).host
    why = ""
    for attempt in range(tries):
        if attempt:
            time.sleep(2.0**attempt)
        try:
            with httpx.Client(timeout=timeout, follow_redirects=True, headers={"User-Agent": _AGENT}) as c:
                r = c.post(url, data=data) if data is not None else c.get(url, params=params)
        except httpx.HTTPError as e:
            why = f"{type(e).__name__}: {e}"
            continue
        if r.status_code == 200:
            put_atomic(path, r.content)
            return r.content
        why = f"HTTP {r.status_code}"
        if r.status_code not in (429, 500, 502, 503, 504):
            break
    raise AgentMapError(f"{host} did not answer the request ({why})")
