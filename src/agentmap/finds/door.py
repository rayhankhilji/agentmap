"""One request at a time to Wikimedia's API, from all processes of this user, and a margin on every pause it asks for.

`agentmap.core.http` remembers a pause for everybody, but then lets all who wait go in the second it ends, and
strangers who come in a crowd are refused again. Here one call waits and asks; the others see what became of it
before they ask themselves. A second 429 ends a request, as everywhere.
"""

from __future__ import annotations

import contextlib
import random
import re
import sys
import time

import httpx

from agentmap.core import http as core
from agentmap.core.deadline import check_time

_HOSTS = re.compile(r"(^|\.)(commons\.wikimedia|wikipedia|www\.wikidata)\.org$")
_sleep = time.sleep


def margin() -> float:
    """What we wait on top of the time a service asks for.

    Wikimedia's pauses end at the full minute (measured 26 December 2026), and what an address shared by many may ask
    in the next one is used up within some 5 s. So it is short; that we do not come in a crowd is the door's work.
    """
    return random.uniform(1, 2)


def guarded(url: str) -> bool:
    return bool(_HOSTS.search(httpx.URL(url).host))


def guard(client: httpx.Client) -> httpx.Client:
    """Let this client's requests to Wikimedia's API through the door; what the cache answers never gets here."""
    send = client.send

    def through(request: httpx.Request, **kwargs) -> httpx.Response:
        if not _HOSTS.search(request.url.host):
            return send(request, **kwargs)
        until = time.monotonic() + request.extensions.get("patience", core.LONGEST_WAIT_S)
        request.extensions["patience"] = 1  # longer waits are made here
        with _alone(request.url.host, until) as tell:
            return _ask(lambda: send(request, **kwargs), until, tell)

    client.send = through
    return client


def _ask(call, until: float, tell) -> httpx.Response:
    refused = 0
    while True:
        try:
            return call()
        except core.HttpError as e:
            refused += e.status == 429
            if not e.again_at:
                raise
            wait = max(0.0, e.again_at - time.time())
            if "allows only so many" not in str(e):
                wait += margin()
            e.again_at = time.time() + wait
            e.final = refused > 1 or "does not say" in str(e)
            if e.final or wait > min(until - time.monotonic(), check_time()):
                raise
            tell(e.again_at)
            _sleep(wait)


@contextlib.contextmanager
def _alone(host: str, until: float):
    """The door: held by one request, while the others learn until when it is waiting."""
    folder = core.cache_dir() / "hosts"
    folder.mkdir(parents=True, exist_ok=True)
    note = folder / f"{host}.waits"
    with (folder / f"{host}.door").open("a+b") as f:
        while not _locked(f):
            if time.monotonic() > until or check_time() < 0.1:
                again = time.time() + 3
                with contextlib.suppress(OSError, ValueError):
                    again = max(again, min(float(note.read_text()), time.time() + 3600))
                left = f"{again - time.time():.0f} s left"
                raise core.HttpError(
                    f"no request sent: another search is waiting for {host}, {left}", again_at=again
                )
            _sleep(0.1)
        yield lambda when: note.write_text(str(when))


def _locked(f) -> bool:
    try:
        if sys.platform == "win32":
            import msvcrt

            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True  # closing the file lets the next one in
