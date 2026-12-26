import threading
import time

import httpx
import pytest

from agentmap.core.http import HttpError
from agentmap.finds import door

URL = "https://commons.wikimedia.org/w/api.php"


@pytest.fixture(autouse=True)
def own_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENTMAP_CACHE", str(tmp_path))
    monkeypatch.setattr(door, "margin", lambda: 2.0)


def guarded(answer):
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200)))
    client.send = answer
    return door.guard(client)


def refusal(seconds, status=429, why="asks to wait"):
    return HttpError(why, status, time.time() + seconds)


def ask(client, patience=60):
    return client.get(URL, extensions={"patience": patience})


def test_the_margin_comes_on_top_of_what_the_service_asks(monkeypatch):
    slept, answers = [], [refusal(30), httpx.Response(200)]

    def answer(request, **kw):
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a

    monkeypatch.setattr(door, "_sleep", slept.append)
    assert ask(guarded(answer)).status_code == 200
    assert slept == [pytest.approx(32, abs=0.5)]


def test_a_second_refusal_ends_it_and_a_wait_beyond_ones_time_is_not_begun(monkeypatch):
    slept, asked = [], []

    def refuse(request, **kw):
        asked.append(1)
        raise refusal(30)

    monkeypatch.setattr(door, "_sleep", slept.append)
    with pytest.raises(HttpError) as twice:
        ask(guarded(refuse))
    assert len(asked) == 2 and twice.value.final
    with pytest.raises(HttpError) as short:
        ask(guarded(refuse), patience=5)
    assert len(asked) == 3 and len(slept) == 1  # told at once, and from when on it is worth it
    assert short.value.again_at == pytest.approx(time.time() + 32, abs=1)


def test_one_waits_and_the_others_do_not_ask_before_it_knows(monkeypatch):
    waiting, go, asked = threading.Event(), threading.Event(), []

    def answer(request, **kw):
        asked.append(threading.current_thread().name)
        if len(asked) == 1:
            raise refusal(30)
        return httpx.Response(200)

    def sleep(seconds):
        if seconds > 1:
            waiting.set()
            assert go.wait(60)
        else:
            time.sleep(0.01)

    monkeypatch.setattr(door, "_sleep", sleep)
    client = guarded(answer)
    first = threading.Thread(target=ask, args=(client,), name="first")
    first.start()
    assert waiting.wait(60)
    with pytest.raises(HttpError, match="another search is waiting") as told:
        ask(guarded(answer), patience=0.05)
    assert told.value.again_at == pytest.approx(time.time() + 32, abs=5) and asked == ["first"]
    go.set()
    first.join(60)
    assert asked == ["first", "first"]


def test_other_hosts_do_not_pass_the_door():
    client = guarded(lambda request, **kw: httpx.Response(200, text=str(request.extensions.get("patience"))))
    assert client.get("https://archive.org/x", extensions={"patience": 7}).text == "7"
