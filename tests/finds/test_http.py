import httpx
import pytest

from agentmap.finds import http as h
from agentmap.finds import licenses


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(h.Http, "_lane", staticmethod(lambda host: (host, 0)))


def client(tmp_path, answers, **kw):
    seen = []

    def handler(request):
        seen.append(request)
        return answers[min(len(seen), len(answers)) - 1]

    return h.Http(tmp_path, transport=httpx.MockTransport(handler), **kw), seen


def test_answers_are_cached(tmp_path):
    c, seen = client(tmp_path, [httpx.Response(200, json={"a": 1})])
    assert c.json("https://x.test/a", {"q": 1}) == c.json("https://x.test/a", {"q": 1}) == {"a": 1}
    assert len(seen) == 1


def test_a_throttled_host_is_left_alone_until_the_time_it_named(tmp_path):
    c, seen = client(tmp_path, [httpx.Response(429, headers={"retry-after": "500"})], patience=1)
    for _ in range(3):
        with pytest.raises(h.Throttled) as e:
            c.json("https://x.test/a")
    assert len(seen) == 1
    assert 490 < e.value.wait <= 500


def test_retry_after_is_honoured_then_succeeds(tmp_path):
    c, seen = client(
        tmp_path, [httpx.Response(429, headers={"retry-after": "0"}), httpx.Response(200, json=[1])]
    )
    assert c.json("https://x.test/a") == [1]
    assert len(seen) == 2


def test_errors_are_not_cached_and_oversized_files_leave_nothing(tmp_path):
    c, _ = client(tmp_path, [httpx.Response(404), httpx.Response(200, content=b"x" * 100)])
    with pytest.raises(h.Unavailable):
        c.json("https://x.test/a")
    with pytest.raises(h.Unavailable):
        c.download("https://x.test/f", tmp_path / "out" / "f", limit=10)
    assert not (tmp_path / "out").exists() or not list((tmp_path / "out").iterdir())


def test_user_agent_carries_a_contact_only_when_the_user_sets_one(monkeypatch):
    monkeypatch.delenv("AGENTMAP_CONTACT", raising=False)
    assert "@" not in h.user_agent()
    monkeypatch.setenv("AGENTMAP_CONTACT", "me@example.org")
    assert "me@example.org" in h.user_agent()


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


def test_a_failure_inside_a_200_is_raised_and_not_remembered(tmp_path, monkeypatch):
    monkeypatch.setattr(h.time, "sleep", lambda s: None)
    broken = httpx.Response(200, json={"error": {"code": "badvalue"}})
    busy = httpx.Response(200, json={"error": {"code": "cirrussearch-too-busy-error"}})
    c, seen = client(tmp_path, [broken, busy, httpx.Response(200, json={"query": 1})])
    with pytest.raises(h.Unavailable, match="badvalue"):
        c.json("https://x.test/a")
    assert c.json("https://x.test/a") == {"query": 1}
    assert len(seen) == 3


def test_slots_are_shared_between_clients_and_a_budget_ends_the_waiting(tmp_path, monkeypatch):
    monkeypatch.setattr(h.Http, "_lane", staticmethod(lambda host: ("lane", 0.05)))
    a, _ = client(tmp_path, [httpx.Response(200, json=1)])
    b, _ = client(tmp_path, [httpx.Response(200, json=1)], budget=0.02)
    began = h.time.time()
    a.json("https://x.test/a")
    a.json("https://y.test/b")
    assert h.time.time() - began >= 0.05
    with pytest.raises(h.Throttled):
        b.json("https://z.test/c")
    assert b.json("https://x.test/a") == 1
