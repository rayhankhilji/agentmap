"""A polite HTTP client: identifies itself, paces each host, honours Retry-After, and caches answers.

Pacing and "this host asked us to wait" live in small files under the cache folder, so every process on a
machine shares them. A host that throttles us is left alone until the time it named.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import threading
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from agentmap.core import AgentMapError
from agentmap.core.http import _lock  # works on Windows too

# Requests a minute. Wikimedia allows 10 to clients without contact details and 200 with them, for all its
# APIs together; https://www.mediawiki.org/wiki/Wikimedia_APIs/Rate_limits
_WIKIMEDIA = ("wikimedia.org", "wikipedia.org", "wikidata.org")
_PACE = {
    "upload.wikimedia.org": 20,
    "thumb.wikimedia.org": 90,
    "query.wikidata.org": 30,
    "www.loc.gov": 17,
    "archive.org": 60,
}
_DAY = 86400


class Throttled(AgentMapError):
    """A source asked us to wait longer than the caller was willing to."""

    def __init__(self, host: str, wait: float, why: str = ""):
        self.host, self.wait = host, wait
        why = why or "that is longer than this call may wait"
        super().__init__(f"{host} can next be asked in {wait:.0f} s; {why}")


class Unavailable(AgentMapError):
    """A source did not answer, or answered with an error."""


def _contact() -> str | None:
    return os.environ.get("AGENTMAP_CONTACT") or None


def user_agent() -> str:
    """A steady, generic client name; services refuse the bare name of a library.

    Whoever runs this may add a contact address or URL through AGENTMAP_CONTACT.
    """
    contact = _contact()
    about = f"open data client; {contact}" if contact else "open data client"
    return f"place-research/1.0 ({about}) python-httpx/{httpx.__version__}"


class Http:
    def __init__(
        self,
        cache: str | Path | None = None,
        patience: float = 60,
        budget: float | None = None,
        transport: httpx.BaseTransport | None = None,
    ):
        """`patience` is the longest one request may wait for a throttling host, in seconds. `budget` is the
        time this client has for everything; afterwards only cached answers are given. Because answers are
        cached, asking again continues where the budget ran out.
        """
        base = cache or os.environ.get("AGENTMAP_CACHE") or Path.home() / ".cache" / "agentmap"
        self.cache = Path(base) / "http"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.patience = patience
        self._end = time.time() + budget if budget else float("inf")
        self._refusals: Counter[str] = Counter()
        self._client = httpx.Client(
            headers={"User-Agent": user_agent()}, follow_redirects=True, transport=transport
        )

    def hurried(self, patience: float) -> Http:
        """The same client with less patience, for a source the caller can do without."""
        other = copy.copy(self)
        other.patience = min(patience, self.patience)
        return other

    @staticmethod
    def _lane(host: str) -> tuple[str, int]:
        """Which allowance a host draws on, and how many requests a minute that is."""
        if host in _PACE:
            return host, _PACE[host]
        if host.endswith(_WIKIMEDIA):
            return "wikimedia", 150 if _contact() else 10
        return host, 60

    @contextmanager
    def _state(self, lane: str) -> Iterator[dict[str, Any]]:
        """The lane's shared notes, held only for the moment it takes to read and change them."""
        path = self.cache / f"{hashlib.sha256(lane.encode()).hexdigest()[:16]}.lane"
        with path.open("a+") as f:
            _lock(f)
            f.seek(0)
            state = json.loads(f.read() or "{}")
            yield state
            f.seek(0)
            f.truncate()
            f.write(json.dumps(state))

    def _wait(self, host: str, deadline: float) -> None:
        """Reserve the next free slot and sleep until it comes, or say at once that it is too far away."""
        lane, per_minute = self._lane(host)
        slot = 0.0
        while True:
            with self._state(lane) as state:
                now, until = time.time(), state.get("until", 0)
                if slot and slot >= until:
                    return
                # Short bursts are fine as long as no minute ever holds more than the allowance.
                taken = [t for t in state.get("taken", []) if t > now - 60 and t != slot]
                slot = max(now, until, taken[-1] + min(1, 60 / per_minute) if taken else 0)
                if len(taken) >= per_minute:
                    slot = max(slot, taken[-per_minute] + 60)
                if slot > max(now, deadline):
                    if deadline == self._end:
                        raise Throttled(host, slot - now, "this call's time is used up")
                    raise Throttled(host, slot - now)
                state["taken"] = [*taken, slot]
            time.sleep(slot - now)

    def _hold(self, host: str, seconds: float, why: str) -> None:
        with self._state(self._lane(host)[0]) as state:
            state["why"] = why
            state["until"] = max(state.get("until", 0), time.time() + seconds)

    def _send(
        self,
        method: str,
        url: str,
        sink: Path | None = None,
        limit: int | None = None,
        timeout: float = 30,
        **kw,
    ) -> bytes:
        host = urlsplit(url).hostname or ""
        deadline = min(time.time() + self.patience, self._end)
        failures = 0
        if self._refusals[host] >= 3:
            raise Unavailable(f"{host} refused three requests in a row, so it is not asked again")
        while True:
            self._wait(host, deadline)
            left = max(1.0, min(timeout, self.patience, self._end - time.time()))
            try:
                with self._client.stream(
                    method, url, timeout=httpx.Timeout(left, connect=min(left, 10)), **kw
                ) as r:
                    if r.status_code in (429, 503, 504):
                        after = r.headers.get("retry-after", "")
                        # A shared allowance is often gone again when the named second comes: back off as well.
                        named = float(after) if after.isdigit() else 5.0
                        page = r.read().decode(errors="replace")
                        said = " ".join(re.sub(r"<style.*?</style>|<[^>]+>", " ", page, flags=re.S).split())[
                            :300
                        ]
                        self._hold(
                            host, max(named, min(20, 2**failures)), f"{r.status_code} for {url}: {said}"
                        )
                        failures += 1
                        if failures > 12:
                            raise Unavailable(f"{host} answered {r.status_code} {failures} times")
                        continue
                    self._refusals[host] = self._refusals[host] + 1 if r.status_code in (401, 403) else 0
                    if r.status_code >= 400:
                        raise Unavailable(f"{host} answered {r.status_code} for {r.url}")
                    if sink is None:
                        return r.read()
                    self._save(r, sink, limit)
                    return b""
            except httpx.HTTPError as e:
                failures += 1
                if failures > 1 or time.time() > deadline:
                    self._hold(host, 60, type(e).__name__)  # Spare the next caller the same wait.
                    raise Unavailable(f"{host} cannot be reached: {type(e).__name__}") from e

    @staticmethod
    def _save(r: httpx.Response, sink: Path, limit: int | None) -> None:
        size = int(r.headers.get("content-length") or 0)
        if limit and size > limit:
            raise Unavailable(f"file is {size / 1e6:.0f} MB, limit is {limit / 1e6:.0f} MB: {r.url}")
        sink.parent.mkdir(parents=True, exist_ok=True)
        part = sink.with_name(f"{sink.name}.{os.getpid()}.{threading.get_ident()}.part")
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
        """GET JSON, answered from the cache when it is younger than `ttl` seconds.

        MediaWiki reports failures inside a 200 answer. Those are raised, retried while they are temporary,
        and never cached: a stored failure would look like "nothing here" for a month.
        """
        path = self._cached(url, params, kw)
        if self._fresh(path, ttl):
            return json.loads(path.read_bytes())
        host = urlsplit(url).hostname
        for attempt in range(4):
            body = self._send("GET", url, params=params, **kw)
            try:
                answer = json.loads(body)
            except ValueError as e:
                raise Unavailable(f"{host} did not answer with JSON") from e
            error = answer.get("error") if isinstance(answer, dict) else None
            if not error:
                self._keep(path, body)
                return answer
            code = error.get("code", "") if isinstance(error, dict) else str(error)
            if not re.search(r"busy|maxlag|ratelimited|readonly", code):
                break
            time.sleep(5 * attempt)
        raise Unavailable(f"{host} answered with an error: {code}")

    def bytes(self, url: str, params: dict[str, Any] | None = None, *, ttl: float = 30 * _DAY, **kw) -> bytes:
        path = self._cached(url, params, kw)
        if not self._fresh(path, ttl):
            self._keep(path, self._send("GET", url, params=params, **kw))
        return path.read_bytes()

    def recall(self, key: str, ttl: float = 30 * _DAY) -> Any | None:
        """What `remember` stored under this key, unless it is older than `ttl` seconds."""
        path = self._cached(key, None, {})
        return json.loads(path.read_bytes()) if self._fresh(path, ttl) else None

    def remember(self, key: str, value: Any) -> None:
        self._keep(self._cached(key, None, {}), json.dumps(value).encode())

    def _cached(self, url: str, params: dict[str, Any] | None, kw: dict[str, Any]) -> Path:
        key = hashlib.sha256(json.dumps([url, params, kw], sort_keys=True).encode()).hexdigest()
        return self.cache / key[:2] / key

    @staticmethod
    def _fresh(path: Path, ttl: float) -> bool:
        return path.exists() and time.time() - path.stat().st_mtime < ttl

    @staticmethod
    def _keep(path: Path, body: bytes) -> None:
        path.parent.mkdir(exist_ok=True)
        part = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.part")
        part.write_bytes(body)
        part.replace(path)

    def download(self, url: str, sink: Path, limit: int | None = None) -> Path:
        """Stream a file to `sink` unless it is already there. `limit` is in bytes."""
        if not sink.exists():
            self._send("GET", url, sink=sink, limit=limit)
        return sink
