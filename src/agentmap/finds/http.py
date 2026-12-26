"""What the archives need beyond `agentmap.core.http`, which paces, caches and downloads for all of Agent Map.

Errors that MediaWiki hides in a 200 answer are raised, a source that refuses or is dead is not asked again and
again, and a caller can be in a hurry.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import threading
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from agentmap.core import AgentMapError
from agentmap.core import http as core

from .door import guard, guarded

_DAY = 86400
_DEAD_FOR_S = 120


class _TryLater(AgentMapError):
    """A failure the service itself calls temporary."""


def _mediawiki(answer: Any) -> None:
    """Raise an error reported inside a 200 answer; a stored one would look like "nothing here" for a month."""
    error = answer.get("error") if isinstance(answer, dict) else None
    if error:
        code = error.get("code", "") if isinstance(error, dict) else str(error)
        kind = _TryLater if re.search(r"busy|maxlag|ratelimited|readonly", code) else AgentMapError
        raise kind(f"the service answered with an error: {code}")


class Http:
    def __init__(self, patience: float = 60, client: httpx.Client | None = None):
        """`patience` is the longest wait for a turn, a pause a service asks for, or an answer, in seconds."""
        self.patience = patience
        self._given = client
        self._client = client or self._make()
        self._refusals: Counter[str] = Counter()
        self._dead: dict[str, float] = {}
        self._lock = threading.Lock()

    def _make(self) -> httpx.Client:
        # core tries a connection four times
        timeout = httpx.Timeout(min(60, self.patience), connect=min(10, self.patience / 4))
        return guard(core.client(timeout=timeout))

    def hurried(self, patience: float) -> Http:
        """The same client with less patience, for a source the caller can do without."""
        other = copy.copy(self)
        other.patience = min(patience, self.patience)
        other._client = self._given or other._make()
        return other

    def _ask(self, url: str, call, mourn: bool = True) -> Any:
        host = urlsplit(url).hostname or ""
        if self._refusals[host] >= 3:
            raise AgentMapError(f"{host} refused three requests in a row, so it is not asked again")
        if mourn and self._dead.get(host, 0) > time.monotonic():
            raise AgentMapError(f"{host} did not answer a moment ago, so it is not asked again yet")
        try:
            answer = call()
        except AgentMapError as e:
            said = str(e)
            with self._lock:
                self._refusals[host] = (
                    self._refusals[host] + 1 if re.search(r"answered 40[13]\b", said) else 0
                )
                if mourn and re.search(r"did not (accept|answer)|connection to .* failed", said):
                    self._dead[host] = time.monotonic() + _DEAD_FOR_S
            raise
        self._refusals[host] = 0
        return answer

    def json(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        *,
        headers: dict[str, str] | None = None,
        ttl: float = 30 * _DAY,
    ) -> Any:
        """GET JSON, from the cache when it is younger than `ttl` seconds."""

        def call() -> Any:
            given = {"headers": headers, "max_age_s": ttl, "patience_s": self.patience}
            return core.get_json(url, params, check=_mediawiki, client=self._client, **given)

        for attempt in range(3):
            try:
                return self._ask(url, call)
            except _TryLater:
                # Wikimedia grants so few requests that the next one had better be another question.
                if attempt == 2 or 5 * (attempt + 1) > self.patience or guarded(url):
                    raise
                time.sleep(5 * (attempt + 1))

    def bytes(self, url: str, params: dict[str, Any] | None = None, *, ttl: float = 30 * _DAY) -> bytes:
        given = {"max_age_s": ttl, "patience_s": self.patience, "client": self._client}
        return self._ask(url, lambda: core.get(url, params, **given))

    def download(self, url: str, sink: Path, limit: int = core.FILE_LIMIT) -> Path:
        """Stream a file to `sink` unless it is already there. `limit` is in bytes."""
        if not sink.exists():
            # One slow file says nothing about the next, so this host is never taken for dead.
            self._ask(url, lambda: core.download(url, sink, limit, self._client), mourn=False)
        return sink

    @staticmethod
    def _note(key: str) -> Path:
        name = hashlib.sha256(json.dumps([key, None, {}], sort_keys=True).encode()).hexdigest()
        return core.cache_dir() / "http" / name[:2] / name

    def recall(self, key: str, ttl: float = 30 * _DAY) -> Any | None:
        """What `remember` stored under this key, unless it is older than `ttl` seconds."""
        path = self._note(key)
        try:
            return json.loads(path.read_bytes()) if time.time() - path.stat().st_mtime < ttl else None
        except (OSError, ValueError):
            return None

    def remember(self, key: str, value: Any) -> None:
        path = self._note(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f"{path.name}.{uuid.uuid4().hex}")
        part.write_text(json.dumps(value), encoding="utf-8")
        part.replace(path)
