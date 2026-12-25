"""HTTP for public services: `get()` and `get_json()` (cached), `download()` for files, `client()`.

Guaranteed, on the first request and on every redirect:
- Only http and https, and only publicly routable addresses. A name is resolved once per connection, all its
  addresses are checked, and the connection goes to a checked one, so DNS rebinding does not get around it.
  The exceptions are hosts listed in AGENTMAP_ALLOW_HOSTS (`host` or `host:port`, comma-separated).
- TLS certificates are verified, with the CA file of SSL_CERT_FILE, REQUESTS_CA_BUNDLE, CURL_CA_BUNDLE or
  SSL_CERT_DIR if set.
- Per host and process, at most 4 open responses and 10 new requests a second; known slower
  services have an `Allowance`, and that and any pause a host asks for hold for all processes of this user. GET and HEAD are tried up to 4
  times after connection errors and 502, 503, 504. Retry-After is honoured; over 60 s it is an error.
- 429, too many requests, means stop. If the host says how long to wait, one more try follows after that; a second
  429 ends it. If it does not say, there is no further try and the host is left alone for 60 s.
- A body read into memory is limited to `max_bytes` after decompression. A streamed body is not limited.
- The User-Agent is generic. A person may add a contact address or link for services that ask for one, with
  AGENTMAP_CONTACT, or replace all of it with AGENTMAP_USER_AGENT.
- Failures are `HttpError`, an `AgentMapError`: no connection, timeouts, broken bodies, and a final 429, 502, 503
  or 504 for any method. Every other status is a normal response. `status` is that of the answer, None without one;
  `again_at` is the `time.time()` from which the host may be asked again, if it is resting.

Not guaranteed:
- Through a proxy (HTTPS_PROXY, HTTP_PROXY, ALL_PROXY, NO_PROXY) the proxy resolves names. Then literal
  addresses, names and what local DNS says, if it answers, are checked. A public name that only the proxy
  resolves to an internal address gets through. SOCKS proxies are not supported.
- Silence is limited, total time is not. Only `download()` continues after a body breaks off.
- httpx removes `Authorization` when a redirect leaves the host, but not other headers that carry a key.
- Inside a tool call, everything here ends when the time of the call is up (see `deadline`).
- A streamed response occupies one of the 4 places of its host until it is closed.
"""

from __future__ import annotations

import contextlib
import email.utils
import hashlib
import ipaddress
import json
import os
import random
import re
import socket
import ssl
import sys
import threading
import time
import urllib.request
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import certifi  # comes with httpx, as does httpcore
import httpcore
import httpx

from .deadline import check_time
from .types import AgentMapError

INTERVAL_S = 0.1
ATTEMPTS = 4
BACKOFF_S = 0.5
LONGEST_WAIT_S = 60
REST_S = 60  # after a 429 that does not say how long
SLOT_WAIT_S = 600
DAY = 86400
PER_HOST = 4


@dataclass(frozen=True)
class Allowance:
    """What a service grants: `count` new requests in any `per_s` seconds, in bursts too, and `open` at once.

    Hosts with the same `name` share it, and so do all processes of this user, except for `open`.
    """

    name: str
    count: int = 1
    per_s: float = 1.0
    open: int = PER_HOST


# Where a service states a limit, or showed one when measured in December 2026.
ALLOWANCES = {
    "query.wikidata.org": Allowance("query.wikidata.org", per_s=1.5),
    "www.loc.gov": Allowance("www.loc.gov", per_s=3.5),
    "archive.org": Allowance("archive.org"),
    "upload.wikimedia.org": Allowance("wikimedia-files", per_s=0.5, open=2),
    "thumb.wikimedia.org": Allowance("wikimedia-files", per_s=0.5, open=2),
}
_WIKIMEDIA = (".wikimedia.org", ".wikipedia.org", ".wikidata.org")


def _allowance(host: str) -> Allowance | None:
    """The stated limit of a host, if there is one."""
    if host in ALLOWANCES:
        return ALLOWANCES[host]
    if f".{host}".endswith(_WIKIMEDIA):  # 10 a minute for clients that name no contact, 200 for those that do
        return Allowance("wikimedia", 200 if os.environ.get("AGENTMAP_CONTACT") else 10, 60, open=3)
    return None


MEMORY_LIMIT = 100 * 2**20
FILE_LIMIT = 2 * 2**30
TIMEOUT = httpx.Timeout(60, connect=10)

_BUSY = (429, 502, 503, 504)
_FIXED = set("transport mounts proxy proxies verify cert trust_env http1 http2 limits".split())
_INTERNAL_NAMES = re.compile(
    r"\.(localhost|localdomain|local|internal|intranet|lan|home|corp|svc|home\.arpa)$"
)
_NAT64 = ipaddress.ip_network("64:ff9b::/96")
# Inside the global range, but tunnels to IPv4 (Teredo, 6to4), special purposes and documentation.
_ODD_V6 = [ipaddress.ip_network(n) for n in ("2001::/23", "2001:db8::/32", "2002::/16", "3fff::/20")]
_sleep = time.sleep


class HttpError(AgentMapError):
    """No usable answer. See the top of this file for `status` and `again_at`."""

    def __init__(self, message: str, status: int | None = None, again_at: float | None = None) -> None:
        super().__init__(message)
        self.status, self.again_at = status, again_at


def client(**httpx_kwargs) -> httpx.Client:
    """An `httpx.Client` with the guarantees above; `max_bytes` sets the in-memory limit. Thread-safe.

    Takes the arguments of `httpx.Client` except those that decide how and where it connects.
    """
    return _Client(**httpx_kwargs)


def cache_dir() -> Path:
    """AGENTMAP_CACHE, or ~/.cache/agentmap. Everything in it can be deleted at any time."""
    return Path(os.environ.get("AGENTMAP_CACHE") or Path.home() / ".cache" / "agentmap")


def get(
    url: str,
    params: dict[str, Any] | None = None,
    *,
    data: dict[str, Any] | str | None = None,
    headers: dict[str, str] | None = None,
    max_age_s: float = 30 * DAY,
    patience_s: float = LONGEST_WAIT_S,
    check: Callable[[bytes], object] | None = None,
    client: httpx.Client | None = None,
) -> bytes:
    """The body of a 200 answer, from the disk cache if it is younger than `max_age_s`. With `data` it is a POST.

    Any other status raises AgentMapError and is not cached. Headers are part of the cache key, not of its files.
    `patience_s` is the longest single wait for a turn or a pause the service asks for. `check` gets the body
    before it is cached and raises if it is an error in disguise, as in services that answer 200 to everything.
    """
    try:
        _check_url(httpx.URL(url))  # what may not be contacted is not answered from the cache either
    except httpx.InvalidURL as e:
        raise AgentMapError(f"not a valid URL: {e}") from e
    key = hashlib.sha256(json.dumps([str(url), params, data, headers], sort_keys=True, default=str).encode())
    path = cache_dir() / "http" / key.hexdigest()[:2] / key.hexdigest()
    with contextlib.suppress(OSError):
        if time.time() - path.stat().st_mtime < max_age_s:
            return path.read_bytes()
    waits = {"patience": patience_s}
    kind = {"content": data} if isinstance(data, str) else {"data": data}
    with contextlib.nullcontext(client) if client else _Client() as http:
        r = http.request(
            "GET" if data is None else "POST", url, params=params, headers=headers, extensions=waits, **kind
        )
    if r.status_code != 200:
        what = f"{r.url.host} answered {r.status_code} {r.reason_phrase} for {r.url.path}"
        raise HttpError(what, r.status_code)
    if check:
        check(r.content)
    with contextlib.suppress(OSError):  # a full or read-only disk costs the cache, not the answer
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f"{path.name}.{uuid.uuid4().hex}")
        part.write_bytes(r.content)
        os.replace(part, path)
    return r.content


def get_json(
    url: str, params: dict[str, Any] | None = None, *, check: Callable[[Any], object] | None = None, **kwargs
) -> Any:
    """`get()`, parsed. `check` gets the parsed answer. What is not JSON is not cached."""
    found: list[Any] = []

    def parse(body: bytes) -> None:
        try:
            found[:] = [json.loads(body)]
        except ValueError as e:
            raise AgentMapError(f"{httpx.URL(url).host} did not answer with JSON") from e
        if check:
            check(found[0])

    body = get(url, params, check=parse, **kwargs)
    return found[0] if found else json.loads(body)


def download(
    url: str, dest_path: str | Path, max_bytes: int = FILE_LIMIT, client: httpx.Client | None = None
) -> Path:
    """Stream `url` into `dest_path`, which appears only when complete, and return the path.

    A broken download leaves `.<name>.part` beside it; the same call later continues there if the server
    supports ranges and the file has not changed, and otherwise starts again. `client` comes from `client()`.
    """
    if client is not None and not isinstance(client, _Client):
        raise TypeError("download() needs a client made by agentmap.core.http.client()")
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part, note = dest.with_name(f".{dest.name}.part"), dest.with_name(f".{dest.name}.part.json")
    with contextlib.nullcontext(client) if client else _Client() as http, _alone(dest):
        try:
            with part.open("a+b") as f:
                for attempt in range(1, ATTEMPTS + 1):
                    try:
                        _fetch(http, url, f, note, max_bytes)
                        break
                    except _BrokenBody as e:
                        if attempt == ATTEMPTS:
                            raise
                        if isinstance(e, _CannotResume):
                            f.truncate(0)
                        _sleep(_backoff(attempt))
            os.replace(part, dest)
            note.unlink(missing_ok=True)
        except BaseException:
            if part.exists() and part.stat().st_size == 0:
                part.unlink()
                note.unlink(missing_ok=True)
            raise
    return dest


def _fetch(http: httpx.Client, url: str, f, note: Path, max_bytes: int) -> None:
    offset, known = f.seek(0, os.SEEK_END), {}
    with contextlib.suppress(OSError, ValueError):
        known = json.loads(note.read_text())
    validator = known.get("validator") if offset and known.get("url") == str(url) else None
    headers = {"Accept-Encoding": "identity"}
    if validator:
        headers |= {"Range": f"bytes={offset}-", "If-Range": validator}
    with http.stream("GET", url, headers=headers) as r:
        host, total = r.url.host, None
        if validator and r.status_code in (206, 416):
            place = re.fullmatch(rf"bytes {offset}-\d+/(\d+|\*)", r.headers.get("Content-Range", ""))
            other = validator.startswith('"') and r.headers.get("ETag", validator) != validator
            if r.status_code == 416 or not place or other:
                raise _CannotResume(f"{host} could not continue the download")
            total = int(place[1]) if place[1] != "*" else None
        elif r.status_code == 200:
            f.truncate(0)
            offset, etag = 0, r.headers.get("ETag", "")
            validator = etag if etag.startswith('"') else r.headers.get("Last-Modified")
            if "Content-Encoding" in r.headers:  # what is saved is decompressed: ranges do not match it
                validator = None
            note.write_text(json.dumps({"url": str(url), "validator": validator}))
        else:
            what = f"{host} answered {r.status_code} {r.reason_phrase}; no file was saved"
            raise HttpError(what, r.status_code)
        announced = r.headers.get("Content-Length", "")
        size = offset + int(announced) if announced.isdigit() else offset
        if size <= max_bytes:
            size = offset
            for chunk in r.iter_bytes():
                size += len(chunk)
                if size > max_bytes:
                    break
                f.write(chunk)
        if size > max_bytes:
            f.truncate(0)
            raise AgentMapError(f"the file at {host} is over the limit of {max_bytes} bytes; not saved")
        if total not in (None, size):
            raise _BrokenBody(f"{host} sent {size} of {total} bytes")


def _lock(f) -> None:
    """Wait until no other process or thread holds this open file; closing it lets the next one in."""
    if sys.platform == "win32":
        import msvcrt

        while True:
            f.seek(0)
            with contextlib.suppress(OSError):  # it is held: Windows does not wait by itself
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                return
            _sleep(0.05)
    else:
        import fcntl

        fcntl.flock(f, fcntl.LOCK_EX)


@contextlib.contextmanager
def _alone(path: Path):
    """One download to a path at a time. The lock is a file of its own, as the part file is renamed and removed."""
    # Few names, so that locks do not pile up. Two paths that share one only wait for each other.
    name = hashlib.sha256(os.path.normcase(path.resolve()).encode()).hexdigest()[:3]
    try:
        locks = cache_dir() / "locks"
        locks.mkdir(parents=True, exist_ok=True)
        f = (locks / name).open("a+b")
    except OSError:  # no cache to write to: beside the file, then
        f = path.with_name(f".{path.name}.lock").open("a+b")
    with f:
        _lock(f)
        yield


def _refuse(host: str, why: str) -> AgentMapError:
    return AgentMapError(
        f"refused to contact {host}: {why}. Only public internet addresses are reachable, "
        "plus hosts that the person running Agent Map lists in AGENTMAP_ALLOW_HOSTS."
    )


def _is_allowed(host: str, port: int) -> bool:
    name = f"[{host}]" if ":" in host else host
    listed = (e.strip().lower().rstrip(".") for e in os.environ.get("AGENTMAP_ALLOW_HOSTS", "").split(","))
    return any(entry in (host, name, f"{name}:{port}") for entry in listed if entry)


def _address(text: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(text)
    except ValueError:
        return None


def _is_public(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if ip.version == 6:
        if ip.ipv4_mapped or ip in _NAT64:
            return _is_public(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
        return int(ip) >> 125 == 1 and ip.is_global and not any(ip in net for net in _ODD_V6)
    # 168.63.129.16 is routable on paper and the host's control service on Azure machines.
    return ip.is_global and not (ip.is_multicast or ip.is_reserved) and str(ip) != "168.63.129.16"


def _check_addresses(host: str, addresses: list[str]) -> None:
    for address in addresses:
        ip = _address(address)
        if ip is None or not _is_public(ip):
            why = "the address" if address == host else f"it resolves to {address}, which"
            raise _refuse(host, f"{why} is not public")


def _check_url(url: httpx.URL) -> tuple[str, int]:
    """The normalised host and port of a URL that may be contacted, as far as the URL alone can tell."""
    host = url.raw_host.decode("ascii").lower().rstrip(".")
    if url.scheme not in ("http", "https"):
        raise _refuse(host or "a URL", f"its scheme is {url.scheme or 'missing'}, not http or https")
    ip = _address(host)
    host, port = str(ip or host), url.port or {"http": 80, "https": 443}[url.scheme]
    if _is_allowed(host, port):
        return host, port
    if ip:
        _check_addresses(host, [host])
    elif not re.fullmatch(r"[a-z0-9_.-]+", host):
        raise _refuse(host or "a URL without a host", "not a valid host name")
    elif re.fullmatch(r"\d+|0x[0-9a-f]*", host.rpartition(".")[2]):
        raise _refuse(host, "an IPv4 address in an unusual spelling")
    elif "." not in host or _INTERNAL_NAMES.search(host):
        raise _refuse(host, "a name for internal hosts")
    return host, port


def _resolve(host: str) -> list[str]:
    return list(dict.fromkeys(info[4][0] for info in socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)))


_seen: dict[str, tuple[float, list[str]]] = {}


def _resolve_if_possible(host: str) -> list[str]:
    """What local DNS says within 2 s, remembered for a minute; empty if it says nothing."""
    when, found = _seen.get(host, (None, []))
    if when is None or time.monotonic() - when > 60:
        found = []

        def look() -> None:
            with contextlib.suppress(OSError, UnicodeError):
                found.extend(_resolve(host))

        thread = threading.Thread(target=look, daemon=True)
        thread.start()
        thread.join(2)
        _seen[host] = (time.monotonic(), found)
    return list(found)


class _CheckedBackend(httpcore.SyncBackend):
    """Resolves, checks and connects in one step. httpcore still gives TLS the name, not the address."""

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        name = str(_address(host) or host.lower().rstrip("."))
        try:
            addresses = _resolve(host)
        except UnicodeError:
            raise _refuse(name, "not a valid host name") from None
        except socket.gaierror as e:
            if e.errno == socket.EAI_AGAIN:
                raise httpcore.ConnectError("name resolution is not available at the moment") from e
            raise HttpError(f"{name} has no address: {e.strerror}") from e
        if not _is_allowed(name, port):
            _check_addresses(name, addresses)
        error: Exception = httpcore.ConnectError("the name has no addresses")
        for address in addresses[:4]:
            try:
                return super().connect_tcp(address, port, timeout, local_address, socket_options)
            except (httpcore.ConnectError, httpcore.ConnectTimeout) as e:
                error = e
        raise error


class _Gate:
    """One per allowance or host: limits open responses and new requests, and remembers a requested pause."""

    def __init__(self, name: str, allowance: Allowance | None) -> None:
        self.name, self.allowance = name, allowance
        self.open = allowance.open if allowance else PER_HOST
        self.slots = threading.Semaphore(self.open)
        self.lock = threading.Lock()
        self.next_at = self.paused_until = 0.0
        self.file = cache_dir() / "hosts" / f"{re.sub('[^a-z0-9.-]', '_', name)}.json"

    @contextlib.contextmanager
    def _shared(self):
        """What all processes know, in wall-clock times: the latest requests, and `until` when to pause."""
        self.file.parent.mkdir(parents=True, exist_ok=True)
        with self.file.open("a+", encoding="utf-8") as f:
            _lock(f)
            f.seek(0)
            try:
                state = json.loads(f.read() or "{}")
            except ValueError:
                state = {}
            before = json.dumps(state)
            yield state
            if json.dumps(state) != before:
                f.seek(0)
                f.truncate()
                f.write(json.dumps(state))

    def _turn(self, patience: float) -> tuple[float, bool]:
        """Seconds until the next request may go, by agreement with other processes, and if a pause is why.

        The turn is taken only if the wait is within `patience`.
        """
        if not self.allowance and not self.file.exists():
            return 0, False
        try:
            with self._shared() as state:
                now, until = time.time(), state.get("until", 0)
                start = max(now, until if until < now + 3600 else 0)
                if self.allowance:
                    times = [t for t in state.get("times", []) if t < now + 3600][-self.allowance.count :]
                    if len(times) == self.allowance.count:
                        start = max(start, times[0] + self.allowance.per_s)
                    if start - now <= patience:
                        state["times"] = [*times, start][-self.allowance.count :]
                return start - now, start <= until
        except OSError:
            return 0, False

    def enter(self, host: str, patience: float) -> None:
        if not self.slots.acquire(timeout=min(SLOT_WAIT_S, check_time())):
            check_time()
            raise HttpError(
                f"no request sent: {host} has had {self.open} responses open for {SLOT_WAIT_S} s"
            )
        try:
            with self.lock:
                now = time.monotonic()
                patience = min(patience, check_time())
                turn, paused = self._turn(patience)
                wait = max(turn, self.paused_until - now)
                if wait > patience:
                    why = "asked for a pause" if paused or turn < wait else "allows only so many requests"
                    left = f"{wait:.0f} s left, until {_clock(wait)}"
                    raise HttpError(f"no request sent: {host} {why}, {left}", again_at=time.time() + wait)
                start = max(now + wait, self.next_at)
                self.next_at = start + INTERVAL_S
            _sleep(start - now)
        except BaseException:
            self.slots.release()
            raise

    def pause(self, seconds: float) -> None:
        if seconds <= 0:
            return
        seconds = min(seconds, 3600)
        with self.lock:
            self.paused_until = max(self.paused_until, time.monotonic() + seconds)
        with contextlib.suppress(OSError), self._shared() as state:
            state["until"] = max(state.get("until", 0), time.time() + seconds)


_gates: dict[str, _Gate] = {}
_gates_lock = threading.Lock()


def _gate(host: str) -> _Gate:
    allowance = _allowance(host)
    name = allowance.name if allowance else host
    with _gates_lock:
        if name not in _gates or _gates[name].allowance != allowance:
            _gates[name] = _Gate(name, allowance)
        return _gates[name]


def _clock(seconds: float) -> str:
    return time.strftime("%H:%M:%S UTC", time.gmtime(time.time() + seconds))


def _backoff(attempt: int) -> float:
    return BACKOFF_S * 2 ** (attempt - 1) * random.uniform(0.5, 1.5)


def _retry_after(value: str) -> float:
    """Seconds from a Retry-After header, given as a number or a date; 0 if absent or unreadable."""
    if re.fullmatch(r"\d{1,9}", value.strip()):
        return float(value)
    try:
        return max(0.0, email.utils.parsedate_to_datetime(value).timestamp() - time.time())
    except (ValueError, OverflowError):
        return 0.0


class _BrokenBody(HttpError):
    """The connection failed after the response had started."""


class _CannotResume(_BrokenBody):
    """The server answered a request for the rest of a file with something else."""


def _explain(host: str, error: Exception) -> str:
    detail = str(error) or type(error).__name__
    if isinstance(error, httpcore.ProxyError):
        return f"the configured proxy did not connect to {host}: {detail}"
    if isinstance(error, httpcore.TimeoutException):
        what = "accept a connection" if isinstance(error, httpcore.ConnectTimeout) else "answer"
        return f"{host} did not {what} in time"
    if isinstance(error.__cause__, ssl.SSLCertVerificationError):
        return f"the TLS certificate of {host} could not be verified: {detail}"
    return f"the connection to {host} failed: {detail}"


class _Stream(httpx.SyncByteStream):
    def __init__(self, raw: httpcore.Response, host: str, gate: _Gate) -> None:
        self.raw, self.host, self.gate, self.open = raw, host, gate, True

    def __iter__(self):
        try:
            for chunk in self.raw.iter_stream():
                check_time()
                for i in range(0, len(chunk), 16384):  # a small step decompresses to a bounded size
                    yield chunk[i : i + 16384]
        except (httpcore.NetworkError, httpcore.TimeoutException, httpcore.ProtocolError) as e:
            raise _BrokenBody(f"{_explain(self.host, e)}; the response is incomplete") from e

    def close(self) -> None:
        if self.open:
            self.open = False
            try:
                self.raw.close()
            finally:
                self.gate.slots.release()


class _Response(httpx.Response):
    max_bytes = MEMORY_LIMIT
    in_memory = False

    def read(self) -> bytes:
        self.in_memory = True
        return super().read()

    def iter_bytes(self, chunk_size: int | None = None):
        size = 0
        try:
            for chunk in super().iter_bytes(chunk_size):
                size += len(chunk)
                if self.in_memory and size > self.max_bytes:
                    self.close()
                    limit = f"{self.max_bytes} bytes"
                    raise AgentMapError(f"the response from {self.url.host} is over the limit of {limit}")
                yield chunk
        except httpx.DecodingError as e:
            raise AgentMapError(f"{self.url.host} sent a body that could not be decompressed: {e}") from e


class _Transport(httpx.BaseTransport):
    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max_bytes
        env = os.environ
        cafile = env.get("SSL_CERT_FILE") or env.get("REQUESTS_CA_BUNDLE") or env.get("CURL_CA_BUNDLE")
        capath = env.get("SSL_CERT_DIR")
        if not cafile and not capath:
            cafile = certifi.where()
        try:
            self.tls = ssl.create_default_context(cafile=cafile, capath=capath)
        except OSError as e:
            raise AgentMapError(f"the CA certificates at {cafile or capath} could not be loaded: {e}") from e
        self.options = {"ssl_context": self.tls, "max_connections": 100, "keepalive_expiry": 15}
        self.direct = httpcore.ConnectionPool(network_backend=_CheckedBackend(), **self.options)
        proxies = urllib.request.getproxies()
        self.proxied = {s: self._proxy(proxies.get(s) or proxies.get("all")) for s in ("http", "https")}

    def _proxy(self, address: str | None) -> httpcore.ConnectionPool | None:
        if not address:
            return None
        url = httpx.URL(address if "://" in address else f"http://{address}")
        if url.scheme not in ("http", "https"):
            raise AgentMapError(f"the configured proxy is {url.scheme}, not http or https")
        return httpcore.HTTPProxy(
            httpcore.URL(scheme=url.raw_scheme, host=url.raw_host, port=url.port, target=b"/"),
            proxy_auth=(url.username.encode(), url.password.encode()) if url.userinfo else None,
            proxy_ssl_context=self.tls if url.scheme == "https" else None,
            **self.options,
        )

    def _pool(self, scheme: str, host: str, port: int) -> httpcore.ConnectionPool:
        """Directly or by proxy. Allowed internal addresses go directly: a proxy has others by that name."""
        proxied, ip = self.proxied[scheme], _address(host)
        internal = host == "localhost" or (ip and not _is_public(ip))
        if not proxied or internal or urllib.request.proxy_bypass(host):
            return self.direct
        if not ip and not _is_allowed(host, port):
            _check_addresses(host, _resolve_if_possible(host))
        return proxied

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        host, port = _check_url(request.url)
        pool = self._pool(request.url.scheme, host, port)
        gate = _gate(host)
        patience = request.extensions.get("patience", LONGEST_WAIT_S)
        attempts = ATTEMPTS if request.method in ("GET", "HEAD") else 1
        refused = False
        for attempt in range(1, attempts + 1):
            left = check_time()
            limits = request.extensions.get("timeout", {})
            request.extensions["timeout"] = {k: min(left, v or left) for k, v in limits.items()}
            try:
                response = self._send(pool, request, host, gate, patience)
            except (httpcore.NetworkError, httpcore.ConnectTimeout, httpcore.RemoteProtocolError) as e:
                if attempt == attempts or isinstance(e.__cause__, ssl.SSLCertVerificationError):
                    raise HttpError(_explain(host, e)) from e
            except (httpcore.TimeoutException, httpcore.ProtocolError, httpcore.ProxyError) as e:
                raise HttpError(_explain(host, e)) from e
            else:
                if response.status_code not in _BUSY:
                    return response
                response.close()
                status = response.status_code
                asked = _retry_after(response.headers.get("Retry-After", ""))
                wait = asked or (REST_S if status == 429 else 0)
                gate.pause(wait)
                stop = status == 429 and (refused or not asked)
                refused = refused or status == 429
                if stop or attempt == attempts or wait > patience:
                    asks = f"asks to wait {asked:.0f} s" if asked else "does not say how long to wait"
                    rest = f"; no request goes there before {_clock(wait)}" if wait else ""
                    raise HttpError(
                        f"{host} answered {status} {response.reason_phrase} and {asks}{rest} (attempts made: {attempt})",
                        status,
                        time.time() + wait if wait else None,
                    )
            _sleep(_backoff(attempt))
        raise AssertionError

    def _send(
        self, pool: httpcore.ConnectionPool, request: httpx.Request, host: str, gate: _Gate, patience: float
    ):
        url, extensions = request.url, request.extensions
        target = httpcore.URL(scheme=url.raw_scheme, host=url.raw_host, port=url.port, target=url.raw_path)
        content = {"headers": request.headers.raw, "content": request.stream, "extensions": extensions}
        gate.enter(host, patience)
        try:
            raw = pool.handle_request(httpcore.Request(request.method, target, **content))
        except BaseException:
            gate.slots.release()
            raise
        stream = _Stream(raw, host, gate)
        response = _Response(raw.status, headers=raw.headers, stream=stream, extensions=raw.extensions)
        response.max_bytes = self.max_bytes
        codings = re.findall(r"gzip|deflate|br|zstd", response.headers.get("Content-Encoding", "").lower())
        if len(codings) > 1 or set(codings) & {"br", "zstd"}:  # never asked for, and a possible bomb
            response.close()
            raise AgentMapError(f"{host} sent a body compressed as {', '.join(codings)}: not supported")
        return response

    def close(self) -> None:
        for pool in (self.direct, *self.proxied.values()):
            if pool:
                pool.close()


def user_agent() -> str:
    contact = os.environ.get("AGENTMAP_CONTACT")
    about = f"open data client; {contact}" if contact else "open data client"
    # Wikimedia and others refuse the bare name of a library and ask for one that says what the client is.
    return (
        os.environ.get("AGENTMAP_USER_AGENT")
        or f"place-research/1.0 ({about}) python-httpx/{httpx.__version__}"
    )


class _Client(httpx.Client):
    def __init__(self, *, max_bytes: int = MEMORY_LIMIT, headers=None, **kwargs) -> None:
        if fixed := _FIXED & kwargs.keys():
            raise TypeError(f"client() decides about {', '.join(sorted(fixed))} itself")
        merged = httpx.Headers({"User-Agent": user_agent()})
        merged["Accept-Encoding"] = "gzip, deflate"
        merged.update(headers)
        kwargs = {"timeout": TIMEOUT, "follow_redirects": True, "max_redirects": 10} | kwargs
        super().__init__(headers=merged, transport=_Transport(max_bytes), trust_env=False, **kwargs)

    def build_request(self, method, url, **kwargs) -> httpx.Request:
        try:
            return super().build_request(method, url, **kwargs)
        except httpx.InvalidURL as e:
            raise AgentMapError(f"not a valid URL: {e}") from e

    def send(self, request: httpx.Request, **kwargs) -> httpx.Response:
        try:
            return super().send(request, **kwargs)
        except httpx.HTTPError as e:
            raise HttpError(f"the request to {request.url.host} failed: {e}") from e
