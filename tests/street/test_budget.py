"""KartaView's 100 requests an hour, across calls and processes."""

import json

import httpx
import pytest

from agentmap.core import AgentMapError, http
from agentmap.street import budget
from agentmap.street.net import Net

URL = "https://api.kartaview.org/2.0/photo/?lat=1&lng=2"


@pytest.fixture
def hour(tmp_path, monkeypatch):
    """An own ledger; `spend(n, ago)` writes requests into it through the gate that real ones pass."""
    monkeypatch.setenv("AGENTMAP_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(http, "_gates", {})
    monkeypatch.setattr(http, "_sleep", lambda s: None)

    def spend(n, ago=0.0):
        gate = http._gate("cdn.kartaview.org")
        for _ in range(n):
            gate.enter("cdn.kartaview.org", 5)
            gate.slots.release()
        if ago:
            state = json.loads(gate.file.read_text())
            gate.file.write_text(json.dumps(state | {"times": [t - ago for t in state["times"]]}))

    return spend


def never(monkeypatch):
    def send(*a, **k):
        raise AssertionError("a request was made")

    monkeypatch.setattr(http._Client, "get", send, raising=False)


def test_the_hour_is_shared_by_the_interface_and_the_picture_files(hour):
    hour(40)
    assert budget.left() == 60
    http._gate("api.kartaview.org").enter("api.kartaview.org", 5)
    assert budget.left() == 59


def test_nothing_is_asked_once_it_is_spent_and_the_reason_names_the_time(hour, monkeypatch, tmp_path):
    never(monkeypatch)
    hour(100, ago=600)
    net = Net(root=tmp_path / "files")
    with pytest.raises(
        AgentMapError, match=r"100 requests an hour .* used up; it goes on from \d\d:\d\d UTC"
    ):
        net.file(URL)
    assert net.withheld == 1


def test_the_last_requests_are_kept_for_pictures(hour):
    hour(50)
    budget.check("cdn.kartaview.org")
    budget.check("api.kartaview.org", keep=budget.DRIVE)
    with pytest.raises(budget.Spent, match="kept for pictures"):
        budget.check("cdn.kartaview.org", keep=budget.PROBE)


def test_an_hour_later_it_goes_on(hour):
    hour(100, ago=3700)
    assert budget.left() == 100


def test_after_a_429_it_is_left_alone_for_an_hour(hour, monkeypatch, tmp_path):
    def busy(*a, **k):
        raise AgentMapError(
            "api.kartaview.org answered 429 Too Many Requests and does not say how long to wait"
        )

    net = Net(root=tmp_path / "files")
    monkeypatch.setattr(net._client, "get", busy)
    with pytest.raises(AgentMapError, match="429"):
        net.file(URL)
    never(monkeypatch)
    with pytest.raises(budget.Spent, match="too often"):
        Net(root=tmp_path / "files").file(URL)


def test_other_hosts_and_tests_are_not_counted(hour, tmp_path):
    hour(100)
    budget.check("api.panoramax.xyz")
    net = Net(root=tmp_path, transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"x")))
    assert net.file(URL).read_bytes() == b"x"
