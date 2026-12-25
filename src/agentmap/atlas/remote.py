"""A remote file that pyarrow can read piece by piece, through the project's polite HTTP client."""

from __future__ import annotations

import io
import time

import httpcore
import httpx

from agentmap.core import AgentMapError
from agentmap.core import http as web

ATTEMPTS = 6
REFUSALS = (401, 403, 451)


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
        data = self._range(self.at, end)
        self.at = end
        self.requests += 1
        self.received += len(data)
        return data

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
