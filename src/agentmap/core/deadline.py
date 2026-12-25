"""How long one tool call may take. When its time is up, `core.http` sends nothing more.

A tool then sees every source it has not reached as one that did not answer, returns what it has and names the rest
in a gap. A loop that computes instead of fetching asks `time_left()`.
"""

from __future__ import annotations

import contextlib
import contextvars
import math
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass

from .types import AgentMapError


@dataclass(eq=False)
class Allotted:
    end: float
    outer: Allotted | None = None
    ran_out: bool = False  # something was left undone for lack of time

    def until(self) -> float:
        return min(self.end, self.outer.until()) if self.outer else self.end

    def stop(self) -> None:
        """Whoever waited no longer does: nothing more is fetched, here and in everything inside."""
        self.end = 0.0


_mine: contextvars.ContextVar[Allotted | None] = contextvars.ContextVar("agentmap_deadline", default=None)
_open: list[Allotted] = []
_guard = threading.Lock()


class TimeUp(AgentMapError):
    """The time for this call is used up."""


@contextlib.contextmanager
def within(seconds: float) -> Iterator[Allotted]:
    """Everything fetched inside ends within `seconds`, in threads started inside as well."""
    call = Allotted(time.monotonic() + seconds, _mine.get())
    token = _mine.set(call)
    with _guard:
        _open.append(call)
    try:
        yield call
    finally:
        _mine.reset(token)
        with _guard:
            _open.remove(call)


def _call() -> Allotted | None:
    if call := _mine.get():
        return call
    with _guard:  # a thread of a pool does not know its call: then the one that ends last counts
        return max(_open, key=lambda c: c.until(), default=None)


def time_left() -> float:
    """Seconds this call still has; infinite outside a tool call, never below 0."""
    call = _call()
    return max(0.0, call.until() - time.monotonic()) if call else math.inf


def check_time() -> float:
    """`time_left()`, or TimeUp if there is none."""
    left = time_left()
    if left <= 0:
        if call := _call():
            call.ran_out = True
        raise TimeUp("not reached in the time for one call")
    return left
