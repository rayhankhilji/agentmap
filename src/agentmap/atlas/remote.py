"""A remote file that pyarrow can read piece by piece, through the project's polite HTTP client."""

from __future__ import annotations

import atexit
import contextlib
import io
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from typing import TypeVar

import httpcore
import httpx

from agentmap.core import AgentMapError
from agentmap.core import http as web

T, R = TypeVar("T"), TypeVar("R")
ATTEMPTS = 6
REFUSALS = (401, 403, 451)
# A program that ends lets a reading under way finish: it is kept, and the next question is quick.
GRACE_S = 10
_ending = threading.Event()
_idle = threading.Condition()
_at_work = 0


@contextlib.contextmanager
def at_work() -> Iterator[None]:
    """Around everything that lets pyarrow read a RemoteFile.

    A caller may leave a question to a daemon thread and end. pyarrow's own threads would then wait for a Python that
    is gone, and the process would never end. So the end waits for `finish`."""
    global _at_work
    with _idle:
        _at_work += 1
    try:
        yield
    finally:
        with _idle:
            _at_work -= 1
            _idle.notify_all()


@atexit.register
def finish() -> None:
    """Give readings under way GRACE_S, then stop them and wait until they have let go."""
    with _idle:
        try:
            _idle.wait_for(lambda: not _at_work, GRACE_S)
        finally:  # also when Ctrl-C ends the waiting
            _ending.set()
            _idle.wait_for(lambda: not _at_work, 5)


def each(do: Callable[[T], R], items: Iterable[T], workers: int) -> list[R]:
    """`do` for every item, in threads. Unlike those of ThreadPoolExecutor they do not hold up the end of the program
    before `finish` is asked. The first error is raised after all threads have stopped."""
    items = list(items)
    left, out, errors = iter(range(len(items))), [None] * len(items), []
    turn = threading.Lock()

    def work() -> None:
        while not errors:
            with turn:
                i = next(left, None)
            if i is None:
                return
            try:
                out[i] = do(items[i])
            except BaseException as e:  # raised below, in the caller's thread
                errors.append(e)

    threads = [threading.Thread(target=work, daemon=True) for _ in range(min(workers, len(items)))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return out


class Refused(AgentMapError):
    """The source does not want this. Not to be tried again, nor by another way, until a person has decided."""


def worth_repeating(error: AgentMapError, attempt: int) -> bool:
    """Whether to ask again after this failure of attempt number `attempt`, counted from 0. A connection that broke:
    yes. A server that is down for a moment (502 to 504) and names no time to come back: once, as core has already
    tried it several times. Everything else is final, above all a 429: who asks us to stop is not asked again."""
    if isinstance(error, web.HttpError) and error.status in (502, 503, 504):
        return error.again_at is None and attempt == 0
    broken = (httpcore.NetworkError, httpcore.ConnectTimeout, httpcore.RemoteProtocolError)
    return isinstance(error, web._BrokenBody) or isinstance(error.__cause__, broken)


class RemoteFile(io.RawIOBase):
    """Random access by range requests. If the file is replaced while it is being read, that is an error:
    half of one weekly export and half of the next would look fine and be wrong."""

    def __init__(self, url: str, client: httpx.Client | None = None):
        self.url = url
        self.client = client or web.client()
        head = self.client.head(url)
        if head.status_code in REFUSALS:
            raise Refused(f"{httpx.URL(url).host} refused this file (status {head.status_code})")
        if head.status_code != 200 or "content-length" not in head.headers:
            raise AgentMapError(f"{httpx.URL(url).host} does not offer this file (status {head.status_code})")
        self.size = int(head.headers["content-length"])
        self.etag = head.headers.get("etag")
        self.modified = head.headers.get("last-modified")
        self.at = 0
        self.requests = self.received = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.at

    def seek(self, offset: int, whence: int = 0) -> int:
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def read(self, n: int = -1) -> bytes:
        end = self.size if n is None or n < 0 else min(self.at + n, self.size)
        if end <= self.at:
            return b""
        data = self._unless_ending(self.at, end)
        self.at = end
        self.requests += 1
        self.received += len(data)
        return data

    def _unless_ending(self, start: int, end: int) -> bytes:
        """The range, or an error as soon as the program ends, however long the server takes."""
        got: list[bytes] = []
        failed: list[BaseException] = []
        done = threading.Event()

        def ask() -> None:
            try:
                got.append(self._range(start, end))
            except BaseException as e:  # raised below, in the caller's thread
                failed.append(e)
            done.set()

        if not _ending.is_set():
            threading.Thread(target=ask, daemon=True).start()
        while not done.wait(0.1):
            if _ending.is_set():
                raise AgentMapError("the program is ending, the rest of the file is not read")
        if failed:
            raise failed[0]
        return got[0]

    def _range(self, start: int, end: int) -> bytes:
        for attempt in range(ATTEMPTS):
            try:
                response = self.client.get(self.url, headers={"Range": f"bytes={start}-{end - 1}"})
            except AgentMapError as e:  # the client repeats a failed request, but not a body that broke off
                if attempt == ATTEMPTS - 1 or not worth_repeating(e, attempt):
                    raise
                time.sleep(2**attempt)
                continue
            if response.status_code in REFUSALS:
                raise Refused(f"{response.url.host} refused a range (status {response.status_code})")
            if response.status_code != 206:
                raise AgentMapError(
                    f"{response.url.host} answered {response.status_code} to a request for a range"
                )
            if self.etag and response.headers.get("etag") != self.etag:
                raise AgentMapError(f"{self.url} was replaced while it was being read; start again")
            if len(response.content) != end - start:
                raise AgentMapError(f"{response.url.host} sent another range than the one asked for")
            return response.content
        raise AssertionError

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)
