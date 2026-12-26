"""Questions to several services at once, answered in time with what there is; the rest goes on behind the answer."""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable

from agentmap.core import AgentMapError


def _pause(e: AgentMapError) -> float | None:
    """How long the service wants to be left alone, if it said so."""
    if until := getattr(e, "again_at", None):
        return max(0.0, until - time.time())
    if "too-busy" in str(e):
        return 20
    asked = re.search(r"(\d+) s (left|\()", str(e))
    return int(asked[1]) if asked else None


class Errands:
    """Jobs in threads of their own, so that the slowest never decides.

    Whoever is late is left behind but goes on for a while, also waiting out a pause that a service asked for.
    `resume` joins in again with what there is by then and repeats what failed.
    """

    def __init__(self, seconds: float | None) -> None:
        self.seconds = seconds
        self.started = time.monotonic()
        self.lock = threading.RLock()
        self.jobs: dict[str, tuple[Callable, Callable]] = {}
        self.pending: set[str] = set()
        self.failed: dict[str, str] = {}
        self.paused: dict[str, float] = {}  # until when a source asked us to wait

    def left(self) -> float:
        return self.started + self.seconds - time.monotonic() if self.seconds else float("inf")

    # sources

    def begin(self, name: str, job: Callable[[], object], done: Callable[[object], None]) -> None:
        def patiently() -> object:
            refused = 0
            for _ in range(3):
                try:
                    return job()
                except AgentMapError as e:
                    wait = _pause(e)
                    refused += getattr(e, "status", None) == 429
                    if not wait or wait > 90 or refused > 1 or getattr(e, "final", False):
                        raise
                    wait += 0 if hasattr(e, "final") else 1  # the door has added its margin already
                    with self.lock:
                        self.paused[name] = time.monotonic() + wait
                        self.failed[name] = str(e)  # what to say if time runs out meanwhile
                    time.sleep(wait)
            return job()

        def work() -> None:
            try:
                answer = patiently()
                with self.lock:
                    self.failed.pop(name, None)
                    done(answer)
                    self.pending.discard(name)
            except AgentMapError as e:
                over(str(e), _pause(e))
            except Exception as e:  # nobody else sees what happens in this thread
                over(f"an error in agentmap: {type(e).__name__}: {e}"[:200])

        def over(why: str, wait: float | None = None) -> None:
            with self.lock:  # at once, or `resume` in between takes it for still running and never asks again
                self.failed[name] = why
                self.paused[name] = time.monotonic() + wait + 1 if wait else 0
                self.pending.discard(name)

        self.paused.pop(name, None)  # an old pause would end the answer before this attempt is over
        self.jobs[name] = (job, done)
        self.pending.add(name)
        threading.Thread(target=work, daemon=True, name=name).start()

    def resume(self, seconds: float) -> None:
        with self.lock:
            self.started, self.seconds = time.monotonic(), seconds
            again = [name for name in self.failed if name not in self.pending]
            for name in again:
                del self.failed[name]
                self.begin(name, *self.jobs[name])

    def next_in(self) -> int | None:
        """Seconds after which nothing waits for a pause any more; None if nothing more is to be expected."""
        now = time.monotonic()
        waits = [max(self.paused.get(name, 0) - now + 5, 15) for name in list(self.pending)]
        # Who refused may be asked again once the pause is over; who failed for good is not worth a wait.
        waits += [max(end - now + 5, 15) for name in list(self.failed) if (end := self.paused.get(name, 0))]
        return round(max(waits)) if waits else None

    def all_paused(self) -> bool:
        """Whether everything still to come has asked for a pause that ends too late for this answer."""
        end = time.monotonic() + self.left()
        with self.lock:
            return bool(self.pending) and all(self.paused.get(p, 0) > end for p in self.pending)
