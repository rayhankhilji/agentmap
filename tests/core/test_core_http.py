"""Offline: local servers on 127.0.0.1, a replaced resolver and a tiny proxy that records what it is asked."""

import contextlib
import email.utils
import gzip
import http.server
import socket
import ssl
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpcore
import httpx
import pytest

from agentmap.core import AgentMapError
from agentmap.core import http as net
from agentmap.core.deadline import within

PUBLIC = "93.184.215.14"
PROXY_VARS = ("http_proxy", "https_proxy", "all_proxy", "no_proxy")


@pytest.fixture(autouse=True)
def clean(monkeypatch, tmp_path_factory):
    monkeypatch.setenv("AGENTMAP_CACHE", str(tmp_path_factory.mktemp("cache")))
    monkeypatch.delenv("AGENTMAP_CONTACT", raising=False)
    for name in (*PROXY_VARS, *map(str.upper, PROXY_VARS), "AGENTMAP_ALLOW_HOSTS", "AGENTMAP_USER_AGENT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(net, "INTERVAL_S", 0)
    monkeypatch.setattr(net, "BACKOFF_S", 0.001)
    net._gates.clear()
    net._seen.clear()


@pytest.fixture
def slept(monkeypatch):
    waits = []
    monkeypatch.setattr(net, "_sleep", waits.append)
    return waits


class Server:
    """`answer(handler)` writes the response; `seen` holds (method, path, headers) of every request."""

    def __init__(self, answer):
        self.seen = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def handle_any(self):
                outer.seen.append((self.command, self.path, self.headers))
                answer(self)

            do_GET = do_HEAD = do_POST = do_CONNECT = handle_any

            def log_message(self, *args):
                pass

        self.http = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.address = f"127.0.0.1:{self.http.server_port}"
        self.url = f"http://{self.address}"
        threading.Thread(target=self.http.serve_forever, args=(0.01,), daemon=True).start()


@pytest.fixture
def serve(monkeypatch):
    """Start a server; an allowed one is listed in AGENTMAP_ALLOW_HOSTS."""
    running, allowed = [], []

    def start(answer, allow=True):
        server = Server(answer)
        running.append(server)
        if allow:
            allowed.append(server.address)
            monkeypatch.setenv("AGENTMAP_ALLOW_HOSTS", ",".join(allowed))
        return server

    yield start
    for server in running:
        server.http.shutdown()
        server.http.server_close()


def reply(handler, status=200, body=b"ok", **headers):
    handler.send_response(status)
    for name, value in {"Content_Length": len(body), **headers}.items():
        handler.send_header(name.replace("_", "-"), str(value))
    handler.end_headers()
    if handler.command != "HEAD":
        handler.wfile.write(body)


def resolver(monkeypatch, *answers):
    """Each lookup takes the next list of addresses; the last one stays."""
    answers, asked = list(answers), []

    def resolve(host):
        asked.append(host)
        found = answers.pop(0) if len(answers) > 1 else answers[0]
        if isinstance(found, Exception):
            raise found
        return found

    monkeypatch.setattr(net, "_resolve", resolve)
    return asked


@pytest.fixture
def wire(monkeypatch):
    """Record the addresses connected to; every connection ends at `wire.port` on this machine."""

    class Wire:
        port, addresses = 0, []

    wire = Wire()
    wire.addresses = []
    real = httpcore.SyncBackend.connect_tcp

    def connect(self, host, port, *args, **kwargs):
        wire.addresses.append(host)
        return real(self, "127.0.0.1", wire.port, *args, **kwargs)

    monkeypatch.setattr(httpcore.SyncBackend, "connect_tcp", connect)
    return wire


# Addresses

INTERNAL_URLS = """
http://127.0.0.1/ http://0.0.0.0/ http://10.1.2.3/ http://172.16.0.1/ http://192.168.1.1/ http://100.64.0.1/
http://169.254.169.254/latest/meta-data http://100.100.100.200/ http://168.63.129.16/ http://224.0.0.1/
http://239.1.1.1/ http://240.0.0.1/ http://255.255.255.255/ http://192.0.2.1/ http://198.18.0.1/
http://[::1]/ http://[::]/ http://[fe80::1]/ http://[fd00::1]/ http://[ff02::1]/ http://[2001:db8::1]/
http://[::ffff:127.0.0.1]/ http://[::ffff:a9fe:a9fe]/ http://[::127.0.0.1]/ http://[2002:7f00:1::]/
http://[64:ff9b::7f00:1]/ http://[64:ff9b:1::7f00:1]/ http://[2001:0:4136:e378:8000:63bf:3fff:fdd2]/
http://0x7f.1/ http://2130706433/ http://0x7f000001/ http://017700000001/ http://0177.0.0.1/ http://127.1/
http://010.8.8.8/ http://127.0.0.1./
http://localhost/ http://LOCALHOST./ http://a.localhost/ http://printer.local/ http://metadata.google.internal/
http://metadata/ http://nas.lan/ http://api.default.svc.cluster.local/ http://127.0.0.1%2f.example.org/
ftp://example.org/ file:///etc/passwd gopher://example.org/ http:/// nonsense http://[bad/
""".split()


@pytest.mark.parametrize("proxied", [False, True])
@pytest.mark.parametrize("url", INTERNAL_URLS)
def test_refuses_internal_urls(url, proxied, monkeypatch, wire):
    if proxied:
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    with net.client() as c, pytest.raises(AgentMapError):
        c.get(url)
    assert wire.addresses == []


def test_public_addresses_pass():
    for address in (PUBLIC, "2606:4700::1111", "::ffff:8.8.8.8", "64:ff9b::808:808"):
        net._check_addresses(address, [address])


@pytest.mark.parametrize(
    "addresses", [["127.0.0.1"], [PUBLIC, "10.0.0.1"], ["::ffff:10.0.0.1"], ["fe80::1%lo"]]
)
def test_refuses_names_with_any_internal_address(addresses, monkeypatch, wire):
    resolver(monkeypatch, addresses)
    with net.client() as c, pytest.raises(AgentMapError, match="resolves to"):
        c.get("http://photos.example/")
    assert wire.addresses == []


def test_rebinding_connects_only_to_the_checked_address(serve, monkeypatch, wire):
    server = serve(reply, allow=False)
    wire.port = server.http.server_port
    asked = resolver(monkeypatch, [PUBLIC], ["127.0.0.1"])
    with net.client() as c:
        assert c.get("http://photos.example/").text == "ok"
        assert (asked, wire.addresses) == (["photos.example"], [PUBLIC])  # looked up once, used as checked
        assert server.seen[0][2]["Host"] == "photos.example"
        with pytest.raises(AgentMapError, match="resolves to 127.0.0.1"):
            c.get("http://photos.example/")
    assert wire.addresses == [PUBLIC]


def test_redirects_are_checked(serve, monkeypatch):
    secret = serve(reply, allow=False)
    targets = [secret.url, "http://169.254.169.254/", "http://localhost/", "file:///etc/passwd", "//[::1]/"]
    server = serve(lambda h: reply(h, 302, Location=targets[int(h.path[1:])]))
    with net.client() as c:
        for i in range(len(targets)):
            with pytest.raises(AgentMapError, match="refused"):
                c.get(f"{server.url}/{i}")
    assert secret.seen == []


def test_ordinary_and_endless_redirects(serve):
    def answer(h):
        reply(h, 302, Location="/end" if h.path == "/start" else "/loop") if h.path != "/end" else reply(h)

    server = serve(answer)
    with net.client() as c:
        assert c.get(server.url + "/start").text == "ok"
        with pytest.raises(AgentMapError, match="redirects"):
            c.get(server.url + "/loop")


def test_allow_hosts(serve, monkeypatch):
    server = serve(reply, allow=False)
    port = server.http.server_port
    for listed, works in [
        ("", 0),
        ("127.0.0.1:1", 0),
        ("other.lan", 0),
        (f"a.b, {server.address}", 1),
        ("127.0.0.1", 1),
    ]:
        monkeypatch.setenv("AGENTMAP_ALLOW_HOSTS", listed)
        with net.client() as c:
            if works:
                assert c.get(server.url).text == "ok"
            else:
                with pytest.raises(AgentMapError, match="AGENTMAP_ALLOW_HOSTS"):
                    c.get(server.url)
    monkeypatch.setenv("AGENTMAP_ALLOW_HOSTS", "Panoramax.lan")
    resolver(monkeypatch, ["127.0.0.1"])
    with net.client() as c:
        assert c.get(f"http://panoramax.lan:{port}/").text == "ok"
        with pytest.raises(AgentMapError):
            c.get(f"http://photos.example:{port}/")
    assert net._is_allowed("panoramax.lan", 80) and not net._is_allowed("x.panoramax.lan", 80)
    monkeypatch.setenv("AGENTMAP_ALLOW_HOSTS", "[::1]:80")
    assert net._is_allowed("::1", 80) and not net._is_allowed("::1", 81)


def test_tls_gets_the_name_and_is_verified(monkeypatch, wire):
    names = []
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.sni_callback = lambda sock, name, ctx: names.append(name)
    listener = socket.create_server(("127.0.0.1", 0))
    wire.port = listener.getsockname()[1]

    def accept():
        conn, _ = listener.accept()
        with conn, pytest.raises(ssl.SSLError):
            context.wrap_socket(conn, server_side=True)

    monkeypatch.setattr(net, "ATTEMPTS", 1)
    resolver(monkeypatch, [PUBLIC])
    thread = threading.Thread(target=accept, daemon=True)
    thread.start()
    with listener, net.client() as c:
        with pytest.raises(AgentMapError, match="photos.example"):
            c.get("https://photos.example/")
        thread.join(5)
        tls = c._transport.tls
    assert names == ["photos.example"]
    assert tls.check_hostname and tls.verify_mode == ssl.CERT_REQUIRED


def test_tls_settings(monkeypatch):
    for name in ("verify", "transport", "proxy", "trust_env"):
        with pytest.raises(TypeError, match=name):
            net.client(**{name: False})
    monkeypatch.setenv("SSL_CERT_FILE", "/does/not/exist.pem")
    with pytest.raises(AgentMapError, match="/does/not/exist.pem"):
        net.client()


# Proxy


@pytest.fixture
def proxy(serve, monkeypatch):
    server = serve(
        lambda h: reply(h, 403) if h.command == "CONNECT" else reply(h, body=b"by proxy"), allow=False
    )
    monkeypatch.setenv("HTTP_PROXY", f"http://user:pass@{server.address}")
    monkeypatch.setenv("HTTPS_PROXY", server.url)
    return server


@pytest.mark.parametrize("dns", [socket.gaierror(-2, "unknown"), [PUBLIC]])
def test_proxy_on_localhost_is_used(dns, proxy, monkeypatch):
    resolver(monkeypatch, dns)
    with net.client() as c:
        assert c.get("http://photos.example/a").text == "by proxy"
        with pytest.raises(AgentMapError, match="proxy did not connect to photos.example: 403"):
            c.get("https://photos.example/a")
    assert [s[:2] for s in proxy.seen] == [
        ("GET", "http://photos.example/a"),
        ("CONNECT", "photos.example:443"),
    ]
    assert proxy.seen[0][2]["Proxy-Authorization"] == "Basic dXNlcjpwYXNz"


def test_proxy_is_not_a_way_in(proxy, monkeypatch):
    resolver(monkeypatch, ["10.0.0.1"])
    with net.client() as c:
        for url in (
            "http://photos.example/",
            "https://photos.example/",
            proxy.url,
            "https://169.254.169.254/",
        ):
            with pytest.raises(AgentMapError, match="refused"):
                c.get(url)
    assert proxy.seen == []


def test_slow_dns_does_not_hold_up_a_proxied_request(proxy, monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(net, "_resolve", lambda host: release.wait(10) and [])
    real_join = threading.Thread.join
    monkeypatch.setattr(threading.Thread, "join", lambda self, timeout=None: real_join(self, 0.05))
    with net.client() as c:
        assert c.get("http://photos.example/").text == "by proxy"
    release.set()


def test_no_proxy_goes_direct_and_is_still_checked(proxy, serve, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "photos.example,127.0.0.1,.internal.example")
    resolver(monkeypatch, ["127.0.0.1"])
    with net.client() as c:
        for url in ("http://photos.example/", "http://a.internal.example/", "http://127.0.0.1/"):
            with pytest.raises(AgentMapError, match="refused"):
                c.get(url)
    own = serve(reply)
    monkeypatch.delenv("NO_PROXY")
    with net.client() as c:
        assert c.get(own.url).text == "ok"  # allowed and internal: not sent to the proxy
    assert proxy.seen == []


def test_socks_proxy_is_reported(monkeypatch):
    monkeypatch.setenv("ALL_PROXY", "socks5://127.0.0.1:1")
    with pytest.raises(AgentMapError, match="socks5"):
        net.client()


# Politeness


def test_user_agent(serve, monkeypatch):
    server = serve(reply)
    with net.client(headers={"X-Mine": "1"}) as c:
        c.get(server.url)
    monkeypatch.setenv("AGENTMAP_USER_AGENT", "mine/1")
    with net.client() as c:
        c.get(server.url)
    first, second = (s[2] for s in server.seen)
    assert (
        first["User-Agent"].startswith("place-research/1.0 (open data client)")
        and "github" not in first["User-Agent"]
    )
    assert (first["X-Mine"], second["User-Agent"]) == ("1", "mine/1")


@pytest.mark.parametrize("status", [502, 503, 504])
def test_retries(status, serve, slept):
    answers = [status, status, 200]
    server = serve(lambda h: reply(h, answers.pop(0)))
    with net.client() as c:
        assert c.get(server.url).status_code == 200
    assert len(server.seen) == 3


def test_gives_up_with_facts(serve, slept):
    server = serve(lambda h: reply(h, 503))
    with net.client() as c:
        with pytest.raises(AgentMapError, match=r"127.0.0.1 answered 503 .*attempts made: 4"):
            c.get(server.url)
        with pytest.raises(AgentMapError, match="attempts made: 1"):
            c.post(server.url, content=b"x")
    assert len(server.seen) == 5


def test_other_statuses_are_normal_responses(serve):
    server = serve(lambda h: reply(h, int(h.path[1:])))
    with net.client() as c:
        assert [c.get(f"{server.url}/{s}").status_code for s in (404, 403, 500)] == [404, 403, 500]
    assert len(server.seen) == 3


def test_connection_errors_are_retried(serve, slept):
    def answer(h):
        reply(h) if len(server.seen) == 3 else h.connection.shutdown(socket.SHUT_RDWR)

    server = serve(answer)
    with net.client() as c:
        assert c.get(server.url).text == "ok"
        server.seen.clear()
        with pytest.raises(AgentMapError, match="connection to 127.0.0.1 failed"):
            c.post(server.url)
    assert len(server.seen) == 1


def test_retry_after(serve, slept):
    date = email.utils.formatdate(time.time() + 30, usegmt=True)
    for value, low, high in [("7", 6.9, 7), (date, 28, 30)]:
        net._gates.clear()
        slept.clear()
        answers = [reply, lambda h, value=value: reply(h, 429, Retry_After=value)]
        server = serve(lambda h, answers=answers: answers.pop()(h))
        with net.client() as c:
            assert c.get(server.url).text == "ok"
        assert low <= max(slept) <= high
    assert net._retry_after("soon") == net._retry_after("") == net._retry_after("-5") == 0


def test_too_many_requests_means_stop(serve, slept):
    server = serve(lambda h: reply(h, 429))
    with net.client() as c:
        with pytest.raises(net.HttpError, match=r"429 .*no request goes there before .* UTC \(attempts made: 1") as e:
            c.get(server.url)
        assert e.value.status == 429 and 58 < e.value.again_at - time.time() <= 60
        with pytest.raises(net.HttpError, match="no request sent: 127.0.0.1 asked for a pause") as e:
            net.get(server.url, client=c, patience_s=5)
        assert e.value.status is None and 58 < e.value.again_at - time.time() <= 60
    assert len(server.seen) == 1


def test_after_the_wait_there_is_one_more_try(serve, slept):
    server = serve(lambda h: reply(h, 429, Retry_After="7"))
    with net.client() as c, pytest.raises(net.HttpError, match="asks to wait 7 s.*attempts made: 2") as e:
        c.get(server.url)
    assert len(server.seen) == 2 and max(slept) > 6.9 and e.value.status == 429


def test_errors_know_their_status(serve, slept):
    server = serve(lambda h: reply(h, 404))
    with pytest.raises(net.HttpError) as e:
        net.get(server.url)
    assert (e.value.status, e.value.again_at) == (404, None)


def test_long_retry_after_is_an_error_and_is_respected(serve, slept):
    server = serve(lambda h: reply(h, 429, Retry_After="300"))
    with net.client() as c:
        with pytest.raises(AgentMapError, match="127.0.0.1 answered 429 .*300 s"):
            c.get(server.url)
        with pytest.raises(AgentMapError, match="no request sent"):
            c.get(server.url)
    assert len(server.seen) == 1 and max(slept) < 1


def test_concurrency_and_interval_across_clients(serve, monkeypatch):
    monkeypatch.setattr(net, "INTERVAL_S", 0.01)
    lock, now, most, starts = threading.Lock(), [0], [0], []

    def answer(h):
        with lock:
            now[0] += 1
            most[0] = max(most[0], now[0])
            starts.append(time.monotonic())
        time.sleep(0.06)
        with lock:
            now[0] -= 1
        reply(h)

    server = serve(answer)
    shared = net.client()

    def work(i):
        c = shared if i % 2 else net.client()
        assert c.get(server.url).text == "ok"

    threads = [threading.Thread(target=work, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(starts) == 12 and most[0] == net.PER_HOST
    assert max(starts) - min(starts) >= 0.1


def test_places_are_given_back(serve, monkeypatch, slept):
    monkeypatch.setattr(net, "SLOT_WAIT_S", 0.05)
    server = serve(lambda h: reply(h, 404 if h.path == "/" else 503))
    with net.client() as c:
        for _ in range(6):
            c.get(server.url)
            with c.stream("GET", server.url):
                pass
            with pytest.raises(AgentMapError):
                c.get(server.url + "/busy")
        held = [c.send(c.build_request("GET", server.url), stream=True) for _ in range(net.PER_HOST)]
        with pytest.raises(AgentMapError, match="open"):
            c.get(server.url)
        for r in held:
            r.close()
        assert c.get(server.url).status_code == 404


# Limits and failures


def test_memory_limit(serve):
    bomb = gzip.compress(bytes(20_000_000))
    pages = {
        "/plain": lambda h: reply(h, body=bytes(2_000_000)),
        "/bomb": lambda h: reply(h, body=bomb, Content_Encoding="gzip"),
        "/twice": lambda h: reply(h, body=gzip.compress(bomb), Content_Encoding="gzip, gzip"),
        "/zstd": lambda h: reply(h, body=b"x", Content_Encoding="zstd"),
        "/fine": lambda h: reply(h, body=gzip.compress(b"fine"), Content_Encoding="gzip"),
        "/broken": lambda h: reply(h, body=b"not gzip", Content_Encoding="gzip"),
    }
    server = serve(lambda h: pages[h.path](h))
    with net.client(max_bytes=1_000_000) as c:
        for path, message in [
            ("/plain", "limit"),
            ("/bomb", "limit"),
            ("/twice", "gzip, gzip"),
            ("/zstd", "zstd"),
        ]:
            with pytest.raises(AgentMapError, match=message):
                c.get(server.url + path)
        with pytest.raises(AgentMapError, match="decompressed"):
            c.get(server.url + "/broken")
        assert c.get(server.url + "/fine").text == "fine"
        with c.stream("GET", server.url + "/plain") as r:
            assert sum(map(len, r.iter_bytes())) == 2_000_000


def test_failures_are_named(serve, monkeypatch, slept):
    done = threading.Event()
    server = serve(lambda h: done.wait(5) if h.path == "/slow" else reply(h, body=b"abc", Content_Length=10))
    with net.client(timeout=0.1) as c:
        with pytest.raises(AgentMapError, match="127.0.0.1 did not answer in time"):
            c.get(server.url + "/slow")
        done.set()
        with pytest.raises(AgentMapError, match="incomplete"):
            c.get(server.url + "/short")
        resolver(monkeypatch, socket.gaierror(socket.EAI_NONAME, "unknown"))
        with pytest.raises(AgentMapError, match="photos.example has no address"):
            c.get("http://photos.example/")
    assert net.client().timeout == httpx.Timeout(60, connect=10)


# Downloads

DATA = bytes(range(256)) * 2000


class Files:
    """Serves DATA, breaking off after `cut` bytes as long as `breaks` lasts."""

    def __init__(self, breaks=0, cut=300_000, tag='"v1"', ranges=True):
        self.breaks, self.cut, self.tag, self.ranges, self.data = breaks, cut, tag, ranges, DATA

    def __call__(self, h):
        start, status, headers = 0, 200, {"ETag": self.tag} if self.tag else {}
        if self.ranges and h.headers["Range"] and h.headers["If-Range"] == self.tag:
            start, status = int(h.headers["Range"][6:-1]), 206
            headers["Content_Range"] = f"bytes {start}-{len(self.data) - 1}/{len(self.data)}"
        body = self.data[start:]
        length = len(body)
        if self.breaks:
            self.breaks -= 1
            body = body[: self.cut]
        reply(h, status, body, **headers | {"Content_Length": length})


def leftovers(folder):
    return sorted(p.name for p in folder.iterdir() if p.name.startswith("."))


def test_download(serve, tmp_path):
    server = serve(Files())
    path = net.download(server.url, tmp_path / "new" / "a.bin")
    assert path.read_bytes() == DATA and leftovers(path.parent) == []


@pytest.mark.parametrize(
    "files, ranges",
    [
        (Files(breaks=1), [None, "bytes=300000-"]),
        (Files(breaks=1, ranges=False), [None, "bytes=300000-"]),
        (Files(breaks=1, tag=None), [None, None]),
        (Files(breaks=1, tag='W/"v1"'), [None, None]),
    ],
)
def test_download_continues_or_restarts(files, ranges, serve, slept, tmp_path):
    server = serve(files)
    assert net.download(server.url, tmp_path / "a").read_bytes() == DATA
    assert [s[2]["Range"] for s in server.seen] == ranges and leftovers(tmp_path) == []


def test_download_continues_in_a_later_call(serve, slept, tmp_path):
    files = Files(breaks=4, cut=1000)
    server = serve(files)
    (tmp_path / "a").write_bytes(b"old")
    with pytest.raises(AgentMapError, match="incomplete"):
        net.download(server.url, tmp_path / "a")
    assert (tmp_path / "a").read_bytes() == b"old" and leftovers(tmp_path) == [".a.part", ".a.part.json"]
    assert net.download(server.url, tmp_path / "a").read_bytes() == DATA
    assert server.seen[-1][2]["Range"] == "bytes=4000-"


def test_download_never_mixes_versions_or_urls(serve, slept, tmp_path):
    files = Files(breaks=4, cut=1000)
    server = serve(files)
    with pytest.raises(AgentMapError):
        net.download(server.url + "/a", tmp_path / "a")
    files.data, files.tag = DATA[::-1], '"v2"'
    assert net.download(server.url + "/a", tmp_path / "a").read_bytes() == DATA[::-1]
    files.breaks = 4
    with pytest.raises(AgentMapError):
        net.download(server.url + "/a", tmp_path / "a")
    net.download(server.url + "/b", tmp_path / "a")
    assert server.seen[-1][2]["Range"] is None


@pytest.mark.parametrize("wrong", [{"status": 416}, {"status": 206, "Content_Range": "bytes 0-9/10"}])
def test_download_restarts_after_a_wrong_answer_to_a_range(wrong, serve, slept, tmp_path):
    files = Files(breaks=1)
    server = serve(lambda h: reply(h, **wrong) if h.headers["Range"] else files(h))
    assert net.download(server.url, tmp_path / "a").read_bytes() == DATA


def test_download_limits_and_errors(serve, tmp_path):
    def answer(h):
        if h.path == "/unknown-length":
            h.send_response(200)
            h.end_headers()
            h.wfile.write(DATA)
        else:
            Files()(h) if h.path == "/big" else reply(h, 404)

    server = serve(answer)
    for path, message in [("/big", "limit"), ("/unknown-length", "limit"), ("/none", "answered 404")]:
        with pytest.raises(AgentMapError, match=message):
            net.download(server.url + path, tmp_path / "a", max_bytes=100_000)
    with pytest.raises(AgentMapError, match="refused"):
        net.download("http://127.0.0.1:1/", tmp_path / "a")
    with pytest.raises(TypeError):
        net.download(server.url, tmp_path / "a", client=httpx.Client())
    assert list(tmp_path.iterdir()) == []


def test_parallel_downloads_to_one_path(serve, tmp_path):
    server = serve(Files())
    with net.client() as c, ThreadPoolExecutor(8) as pool:
        for done in [pool.submit(net.download, server.url, tmp_path / "a", client=c) for _ in range(8)]:
            done.result()
    assert len(server.seen) == 8 and (tmp_path / "a").read_bytes() == DATA and leftovers(tmp_path) == []


# The cache and the pace all processes share


def test_answers_are_cached_and_errors_are_not(serve, monkeypatch):
    status = [500, 200, 200]
    server = serve(lambda h: reply(h, status.pop(0), b'{"a": 1}'))
    with pytest.raises(AgentMapError, match="answered 500"):
        net.get_json(server.url, {"q": "x"})
    assert net.get_json(server.url, {"q": "x"}) == {"a": 1} == net.get_json(server.url, {"q": "x"})
    assert len(server.seen) == 2
    net.get_json(server.url, {"q": "x"}, max_age_s=0)
    assert len(server.seen) == 3
    monkeypatch.setenv("AGENTMAP_ALLOW_HOSTS", "")
    with pytest.raises(AgentMapError, match="refused"):
        net.get_json(server.url, {"q": "x"})


def test_a_post_body_is_part_of_the_cache_key(serve):
    server = serve(lambda h: reply(h, body=h.rfile.read(int(h.headers["Content-Length"]))))
    assert [net.get(server.url, data=d) for d in ("a", "b", "a")] == [b"a", b"b", b"a"]
    assert len(server.seen) == 2


def test_an_unwritable_cache_costs_only_the_cache(serve, monkeypatch, tmp_path):
    (tmp_path / "file").write_text("")
    monkeypatch.setenv("AGENTMAP_CACHE", str(tmp_path / "file" / "below"))
    assert net.get(serve(reply).url) == b"ok"


def test_another_process_keeps_the_pace_and_the_pause(serve, slept, monkeypatch):
    server = serve(reply)
    monkeypatch.setitem(net.ALLOWANCES, "127.0.0.1", net.Allowance("slow", per_s=5))
    net.get(server.url, {"n": 1})
    net._gates.clear()  # as a new process would start
    net.get(server.url, {"n": 2})
    assert 4 < max(slept) <= 5
    net._gate("127.0.0.1").pause(300)
    net._gates.clear()
    with pytest.raises(AgentMapError, match="asked for a pause"):
        net.get(server.url, {"n": 3})


def test_bursts_within_an_allowance(serve, slept, monkeypatch):
    server = serve(reply)
    monkeypatch.setitem(net.ALLOWANCES, "127.0.0.1", net.Allowance("burst", 3, 60))
    for n in range(3):
        net.get(server.url, {"n": n})
    assert max(slept) < 0.1
    for _ in range(2):  # a refused turn is not used up
        with pytest.raises(AgentMapError, match=r"allows only so many requests, (59|60) s"):
            net.get(server.url, {"n": 3}, patience_s=5)
    net.get(server.url, {"n": 3})
    assert 58 < max(slept) <= 60


def test_wikimedia_counts_as_one_service(monkeypatch):
    names = [net._gate(h) for h in ("commons.wikimedia.org", "www.wikidata.org", "fr.wikipedia.org")]
    assert len(set(map(id, names))) == 1 and (names[0].allowance.count, names[0].open) == (10, 3)
    assert net._gate("upload.wikimedia.org") is net._gate("thumb.wikimedia.org") is not names[0]
    assert net._allowance("notwikimedia.org") is None
    monkeypatch.setenv("AGENTMAP_CONTACT", "https://example.org/contact")
    assert net._gate("commons.wikimedia.org").allowance.count == 200 and "example.org" in net.user_agent()


def test_an_error_inside_a_200_is_not_cached(serve):
    bodies = [b'{"error": "busy"}', b"<html>", b'{"ok": 1}']
    server = serve(lambda h: reply(h, body=bodies.pop(0)))

    def check(answer):
        if "error" in answer:
            raise AgentMapError(answer["error"])

    with pytest.raises(AgentMapError, match="busy"):
        net.get_json(server.url, check=check)
    with pytest.raises(AgentMapError, match="not answer with JSON"):
        net.get_json(server.url, check=check)
    assert net.get_json(server.url, check=check) == {"ok": 1} == net.get_json(server.url, check=check)
    assert len(server.seen) == 3


def test_nothing_is_fetched_after_the_time_of_a_call(serve):
    def dribble(h):
        h.send_response(200)
        h.end_headers()
        with contextlib.suppress(OSError):
            for _ in range(100):
                h.wfile.write(b"x")
                h.wfile.flush()
                time.sleep(0.05)

    server, begin = serve(dribble), time.monotonic()
    with within(0.4) as call:
        with pytest.raises(AgentMapError):  # it arrives, but not in time
            net.get(server.url)
        with pytest.raises(AgentMapError, match="not reached in the time"):
            net.get(server.url + "/second")
    assert time.monotonic() - begin < 1.5 and len(server.seen) == 1 and call.ran_out
