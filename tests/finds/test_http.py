import httpx
import pytest

from agentmap.core import AgentMapError
from agentmap.finds import http as h
from agentmap.finds import licenses


@pytest.fixture(autouse=True)
def own_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENTMAP_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(h.time, "sleep", lambda s: None)


def client(*answers, **kw):
    seen = []

    def handler(request):
        seen.append(request)
        answer = answers[min(len(seen), len(answers)) - 1]
        if isinstance(answer, Exception):
            raise answer
        return answer

    return h.Http(client=httpx.Client(transport=httpx.MockTransport(handler)), **kw), seen


def test_answers_are_cached_and_errors_are_not():
    c, seen = client(httpx.Response(404), httpx.Response(200, json={"a": 1}))
    with pytest.raises(AgentMapError, match="404"):
        c.json("https://x.test/a", {"q": 1})
    assert c.json("https://x.test/a", {"q": 1}) == c.json("https://x.test/a", {"q": 1}) == {"a": 1}
    assert len(seen) == 2


def test_a_failure_inside_a_200_is_raised_and_not_remembered():
    broken = httpx.Response(200, json={"error": {"code": "badvalue"}})
    busy = httpx.Response(200, json={"error": {"code": "cirrussearch-too-busy-error"}})
    c, seen = client(broken, busy, httpx.Response(200, json={"query": 1}))
    with pytest.raises(AgentMapError, match="badvalue"):
        c.json("https://x.test/a")
    assert c.json("https://x.test/a") == {"query": 1}
    assert len(seen) == 3


def test_a_host_that_refuses_is_not_asked_again_and_again():
    c, seen = client(httpx.Response(403))
    for i in range(10):
        with pytest.raises(AgentMapError, match="403|refused"):
            c.hurried(5).json(f"https://x.test/{i}")
    assert len(seen) == 3


def test_a_dead_host_costs_its_wait_only_once():
    c, seen = client(AgentMapError("x.test did not accept a connection in time"))
    for i in range(5):
        with pytest.raises(AgentMapError, match="did not"):
            c.json(f"https://x.test/{i}")
    assert len(seen) == 1


def test_notes_are_kept():
    c, _ = client(httpx.Response(404))
    assert c.recall("page 1") is None
    c.remember("page 1", {"title": "Ü"})
    assert c.recall("page 1") == {"title": "Ü"} and c.recall("page 1", ttl=-1) is None


@pytest.mark.parametrize(
    "name,url,id,sa,commercial,derivatives",
    [
        ("CC BY-SA 4.0", None, "CC-BY-SA-4.0", True, True, True),
        (None, "https://creativecommons.org/licenses/by-nc-nd/3.0/", "CC-BY-NC-ND-3.0", False, False, False),
        (None, "http://creativecommons.org/publicdomain/mark/1.0/", "PDM-1.0", False, True, True),
        ("CC0", None, "CC0-1.0", False, True, True),
        ("All rights reserved", None, "All rights reserved", False, None, None),
        (None, None, "unknown", False, None, None),
    ],
)
def test_licences(name, url, id, sa, commercial, derivatives):
    got = licenses.parse(name, url)
    assert (got.id, got.share_alike, got.commercial, got.derivatives) == (id, sa, commercial, derivatives)
    assert licenses.is_open(got) is (derivatives is True)
