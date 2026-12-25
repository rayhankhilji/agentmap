"""Which failures are asked again. The real client of core runs here; only the network behind it is replaced."""

from datetime import UTC, datetime

import httpcore
import httpx
import pytest

from agentmap.atlas import harvest, remote
from agentmap.atlas.sources import wfs
from agentmap.core import AgentMapError
from agentmap.core import http as web

TIMES = 3  # so often the loops here ask, in place of 5 and 6


class Network:
    """Answers with what it is told: a status, or an exception. `calls` counts what our loops ask of the client,
    `requests` what would have reached the server."""

    def __init__(self):
        self.say, self.wait, self.calls, self.requests = 200, None, 0, 0

    def send(self, transport, pool, request, host, gate, patience):
        self.requests += 1
        if isinstance(self.say, Exception):
            raise self.say
        wait = {"retry-after": self.wait} if self.wait else {}
        return httpx.Response(self.say, headers={"content-length": "10"} | wait)


@pytest.fixture
def network(monkeypatch):
    net = Network()
    monkeypatch.setattr(web, "_check_url", lambda url: (url.host, 443))
    monkeypatch.setattr(web, "_sleep", lambda s: None)
    monkeypatch.setattr(web._Transport, "_pool", lambda *a: None)
    monkeypatch.setattr(web._Transport, "_send", lambda *a: net.send(*a))
    monkeypatch.setattr(remote.time, "sleep", lambda s: None)
    monkeypatch.setattr(remote, "ATTEMPTS", TIMES)
    monkeypatch.setattr(wfs, "ATTEMPTS", TIMES)
    real = web._Client.get

    def get(self, *a, **k):
        net.calls += 1
        return real(self, *a, **k)

    monkeypatch.setattr(web._Client, "get", get)
    return net


def ask_service(net):
    wfs.Service("https://maps.example", "x").ask("layer")


def ask_file(net):
    say, net.say = net.say, 200
    f = remote.RemoteFile("https://files.example/x")
    net.say, net.requests = say, 0
    f.read(3)


def said(status):
    return pytest.param(status, id=str(status))


@pytest.mark.parametrize("ask", [ask_service, ask_file])
@pytest.mark.parametrize("say", [said(429), said(500), said(404), httpcore.ReadTimeout("slow")])
def test_a_final_answer_is_not_asked_again(network, ask, say):
    network.say = say
    with pytest.raises(AgentMapError):
        ask(network)
    assert network.calls == 1
    if network.say == 429:
        assert network.requests == 1


@pytest.mark.parametrize("ask", [ask_service, ask_file])
def test_a_server_that_is_down_and_says_until_when_is_left_alone(network, ask):
    network.say, network.wait = 503, "3600"
    with pytest.raises(AgentMapError, match="3600 s"):
        ask(network)
    assert network.calls == network.requests == 1


@pytest.mark.parametrize("ask", [ask_service, ask_file])
@pytest.mark.parametrize(
    ("say", "times"),
    [
        pytest.param(502, 2, id="502"),
        pytest.param(503, 2, id="503"),
        pytest.param(504, 2, id="504"),
        pytest.param(httpcore.ConnectError("reset"), TIMES, id="broken"),
    ],
)
def test_a_server_that_is_down_is_asked_once_more_and_a_broken_connection_more_often(
    network, ask, say, times
):
    network.say = say
    with pytest.raises(AgentMapError):
        ask(network)
    assert network.calls == times


def test_a_429_ends_the_round_of_this_source_with_the_reason(network, tmp_path):
    network.say = 429
    asked = []

    def version(name):
        def ask():
            asked.append(name)
            if name == "busy":
                ask_service(network)
            raise AgentMapError("read no further in this test")

        return ask

    sources = [harvest.Source(n, "CC0", 1, (), version(n), None) for n in ("busy", "other")]
    now = datetime(2026, 12, 25, tzinfo=UTC)
    line = harvest.go(tmp_path, sources, now, lambda atlas: {"any": 0, "walk": 0})
    assert asked == ["busy", "other"] and network.calls == 1
    of = harvest.State(tmp_path).of["busy"]
    assert "429" in of["failed"]["why"] and "stopped" not in of
    assert "busy could not be read this time" in line and "429" in line


def test_robots_that_answers_429_permits_nothing(network):
    network.say = 429
    with pytest.raises(AgentMapError, match="429"):
        harvest.ask_robots("https://maps.example/data")
