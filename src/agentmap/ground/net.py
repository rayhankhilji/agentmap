"""Disk cache for what ground derives from open data. Requests go through `agentmap.core.http`."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import httpx

from agentmap.core import http


def cache_dir() -> Path:
    path = http.cache_dir() / "ground"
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
    timeout: float | None = None,
    patience: float = http.LONGEST_WAIT_S,
    **_,
) -> bytes:
    """`http.get` with a time limit per call, for services that rather hang than refuse.

    `patience` is the longest pause to sit out when the service asks for one.
    """
    if timeout is None:
        return http.get(url, params, data=data, max_age_s=max_age_days * http.DAY, patience_s=patience)
    with http.client(timeout=httpx.Timeout(timeout, connect=10)) as c:
        return http.get(
            url, params, data=data, max_age_s=max_age_days * http.DAY, patience_s=patience, client=c
        )
