"""Fetching for this area: everything goes through `agentmap.core.http`, and pictures are kept on disk."""

from __future__ import annotations

import contextlib
import hashlib
import os
import threading
import uuid

from agentmap.core import AgentMapError, http

_local = threading.Lock()
_client = None


def client():
    global _client
    with _local:
        if _client is None:
            _client = http.client()
        return _client


def get(
    url: str, params: dict | None = None, headers: dict | None = None, max_age_s: float = 90 * 86400
) -> bytes:
    return http.get(url, params or None, headers=headers or None, max_age_s=max_age_s, client=client())


def ranged(url: str, start: int, size: int) -> bytes:
    """`size` bytes of a file from `start`; fewer where the file ends."""

    def fetch() -> bytes:
        r = client().get(url, headers={"Range": f"bytes={start}-{start + size - 1}"})
        if r.status_code == 200:
            return r.content[start : start + size]
        return _part(r)

    return _kept(f"{url} {start} {size}", fetch)


def tail(url: str, size: int) -> tuple[bytes, int]:
    """The last `size` bytes of a file, and how long all of it is."""

    def fetch() -> bytes:
        r = client().get(url, headers={"Range": f"bytes=-{size}"})
        data = _part(r)
        return int(r.headers["content-range"].rsplit("/", 1)[1]).to_bytes(8, "big") + data

    kept = _kept(f"{url} tail {size}", fetch)
    return kept[8:], int.from_bytes(kept[:8], "big")


def _part(r) -> bytes:
    if r.status_code != 206:
        raise AgentMapError(f"{r.url.host} answered {r.status_code} for a part of {r.url.path}")
    return r.content


def _kept(name: str, fetch) -> bytes:
    key = hashlib.sha256(name.encode()).hexdigest()
    path = http.cache_dir() / "ranges" / key[:2] / key
    with contextlib.suppress(OSError):
        return path.read_bytes()
    data = fetch()
    with contextlib.suppress(OSError):
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f"{path.name}.{uuid.uuid4().hex}")
        part.write_bytes(data)
        os.replace(part, path)
    return data
