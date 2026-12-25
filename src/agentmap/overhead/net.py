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
    key = hashlib.sha256(f"{url} {start} {size}".encode()).hexdigest()
    path = http.cache_dir() / "ranges" / key[:2] / key
    with contextlib.suppress(OSError):
        return path.read_bytes()
    r = client().get(url, headers={"Range": f"bytes={start}-{start + size - 1}"})
    if r.status_code == 200:
        data = r.content[start : start + size]
    elif r.status_code == 206:
        data = r.content
    else:
        raise AgentMapError(f"{r.url.host} answered {r.status_code} for {r.url.path}")
    with contextlib.suppress(OSError):
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f"{path.name}.{uuid.uuid4().hex}")
        part.write_bytes(data)
        os.replace(part, path)
    return data
