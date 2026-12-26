"""Many calls at once, as agents send them."""

import os
import threading
import time

import pytest
from pydantic import BaseModel

from agentmap.core import Tool, Workspace, time_left
from agentmap.surface import catalog, jobs


class Out(BaseModel):
    count: int = 1


@pytest.fixture
def add(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTMAP_HOME", str(tmp_path))
    known = catalog.tools()
    busy, most, guard = [], [0], threading.Lock()

    def add(name, area="street", within_s=120, seconds=0.2):
        def fn(n: int = 0) -> Out:
            with guard:
                busy.append(name)
                most[0] = max(most[0], len(busy))
            end = time.monotonic() + seconds
            while time.monotonic() < end and time_left() > 0:
                time.sleep(0.01)
            with guard:
                busy.remove(name)
            return Out()

        monkeypatch.setitem(known, name, Tool(name, "Test.", fn, area, True, within_s))

    add.most = most
    return add


def test_long_calls_take_turns_and_short_ones_pass(add):
    add("walk", within_s=300, seconds=0.6)
    add("glance")
    long = [jobs.start("walk", {"n": n}) for n in range(2)]
    time.sleep(0.1)
    short = jobs.start("glance", {})
    assert short.finished.wait(0.5) and not long[0].finished.is_set()
    assert sorted(j.summary()["state"] for j in long) == ["running", "waiting"]
    waiting = next(j for j in long if j.state["state"] == "waiting")
    assert "for walk-" in waiting.summary()["note"]
    assert all(j.finished.wait(5) for j in long) and add.most[0] == 2
    assert all(j.summary()["state"] == "done" for j in long)


def test_only_a_few_run_at_a_time(add):
    add("glance", seconds=0.1)
    many = [jobs.start("glance", {"n": n}) for n in range(6)]
    assert all(j.finished.wait(5) for j in many) and add.most[0] == 2


def test_cancelling_reaches_a_tool_that_reports_nothing(add):
    add("walk", within_s=300, seconds=20)
    first, second = jobs.start("walk", {"n": 1}), jobs.start("walk", {"n": 2})
    time.sleep(0.1)
    for job in (second, first):  # one waits for its turn, the other works
        assert jobs.cancel(job.id, Workspace()) == {"job": job.id, "state": "cancelled"}


def test_a_call_waits_while_the_process_is_full(monkeypatch, tmp_path):
    turns, ws = jobs._Turns(), Workspace(tmp_path)
    first, second = jobs.Job("a", {}, ws), jobs.Job("b", {}, ws)
    monkeypatch.setattr(jobs, "_in_use", lambda: 2**40)
    turns.take(first, False)  # alone, it runs whatever the process holds
    waiting = threading.Thread(target=turns.take, args=(second, False), daemon=True)
    waiting.start()
    waiting.join(0.3)
    assert waiting.is_alive() and second.state["state"] == "waiting"
    turns.give(first)
    waiting.join(5)
    assert not waiting.is_alive() and second.state["state"] == "running"


def test_the_memory_in_use_is_known_on_every_system():
    before = jobs._in_use()
    block = os.urandom(200 * 2**20)  # macOS would compress a repeated letter
    assert before > 10 * 2**20 and jobs._in_use() - before > 80 * 2**20
    del block
