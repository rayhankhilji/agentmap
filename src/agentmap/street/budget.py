"""KartaView allows 100 requests an hour without a token, stated on https://kartaview.org/doc.

Whether that includes the picture files it does not say, so they count. `agentmap.core.http` keeps the count, for all
processes of this user and repeated attempts too; here is what is left of it, and what is worth spending it on.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime

from agentmap.core import AgentMapError, http

LIMIT, PER_S = 100, 3600.0
HOSTS = ("api.kartaview.org", "cdn.kartaview.org", "kartaview.org")
for _host in HOSTS:
    http.ALLOWANCES[_host] = http.Allowance("kartaview", LIMIT, PER_S)

# How much of the hour has to be left for a request to be made: pictures come first, then where drives are,
# then more of a drive, then finding out how a camera was mounted.
LIST, DRIVE, PROBE = 10, 30, 60


class Spent(AgentMapError):
    """The hour is used up, or what is left is kept for something better."""


def _times() -> list[float]:
    try:
        state = json.loads((http.cache_dir() / "hosts" / "kartaview.json").read_text())
    except (OSError, ValueError):
        return []
    now = time.time()
    return sorted(t for t in state.get("times", []) if now - PER_S < t < now + PER_S)


def _pause():
    return http.cache_dir() / "hosts" / "kartaview-refused"


def _clock(at: float) -> str:
    return datetime.fromtimestamp(at, UTC).strftime("%H:%M UTC")


def left() -> int:
    return LIMIT - len(_times())


def check(host: str, keep: int = 0) -> None:
    """Raise if a request to this host may not be made now; `keep` is how many have to remain after it."""
    if host not in HOSTS:
        return
    try:
        until = _pause().stat().st_mtime + PER_S
    except OSError:
        until = 0.0
    if until > time.time():
        raise Spent(f"KartaView said that it was asked too often; it is asked again from {_clock(until)}")
    times = _times()
    if len(times) >= LIMIT:
        raise Spent(
            f"KartaView allows {LIMIT} requests an hour without a token and they are used up; "
            f"it goes on from {_clock(times[0] + PER_S)}, a few at a time"
        )
    if LIMIT - len(times) <= keep:
        raise Spent(
            f"KartaView allows {LIMIT} requests an hour without a token; the last {LIMIT - len(times)} are kept "
            f"for pictures, more from {_clock(times[0] + PER_S)}"
        )


def refused(host: str) -> None:
    """KartaView answered 429: leave it alone for an hour, in all processes."""
    if host in HOSTS:
        _pause().parent.mkdir(parents=True, exist_ok=True)
        _pause().touch()
