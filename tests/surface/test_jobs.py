"""Many calls at once, as agents send them."""

import subprocess
import sys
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
    monkeypatch.setattr(jobs, "_in_use", lambda: 0)  # not what other tests left in this process
    known = catalog.tools()
    busy, most, guard = [], [0], threading.Lock()

    def add(name, area="street", within_s=120, seconds=0.2, first=lambda: None):
        def fn(n: int = 0) -> Out:
            with guard:
                busy.append(name)
                most[0] = max(most[0], len(busy))
            first()
            end = time.monotonic() + seconds
            while time.monotonic() < end and time_left() > 0:
                time.sleep(0.01)
            with guard:
                busy.remove(name)
            return Out()

        monkeypatch.setitem(known, name, Tool(name, "Test.", fn, area, True, within_s))

    add.most = most
    return add


def until(true, seconds=30):
    """A slow machine only makes this take longer."""
    end = time.monotonic() + seconds
    while not true():
        assert time.monotonic() < end
        time.sleep(0.005)


def test_long_calls_take_turns_and_short_ones_pass(add):
    go = threading.Event()
    add("walk", within_s=300, first=go.wait)
    add("glance")
    long = [jobs.start("walk", {"n": n}) for n in range(2)]
    until(lambda: sorted(j.summary()["state"] for j in long) == ["running", "waiting"])
    waiting = next(j for j in long if j.state["state"] == "waiting")
    assert "for walk-" in waiting.summary()["note"]
    assert jobs.start("glance", {}).finished.wait(30) and not any(j.finished.is_set() for j in long)
    go.set()
    assert all(j.finished.wait(30) for j in long) and add.most[0] <= 2
    assert all(j.summary()["state"] == "done" for j in long)


def test_only_a_few_run_at_a_time(add):
    add("glance", seconds=0.1)
    many = [jobs.start("glance", {"n": n}) for n in range(6)]
    assert all(j.finished.wait(30) for j in many) and add.most[0] <= 2


def test_cancelling_reaches_a_tool_that_reports_nothing(add):
    add("walk", within_s=300, seconds=20)
    first, second = jobs.start("walk", {"n": 1}), jobs.start("walk", {"n": 2})
    until(lambda: {first.state["state"], second.state["state"]} == {"running", "waiting"})
    for job in (second, first):  # one waits for its turn, the other works
        assert jobs.cancel(job.id, Workspace()) == {"job": job.id, "state": "cancelled"}


def test_a_call_waits_while_the_process_is_full(monkeypatch, tmp_path):
    turns, ws = jobs._Turns(), Workspace(tmp_path)
    first, second = jobs.Job("a", {}, ws), jobs.Job("b", {}, ws)
    monkeypatch.setattr(jobs, "_in_use", lambda: 2**40)
    turns.take(first, False)  # alone, it runs whatever the process holds
    waiting = threading.Thread(target=turns.take, args=(second, False), daemon=True)
    waiting.start()
    until(lambda: second.state["state"] == "waiting")
    assert waiting.is_alive()
    turns.give(first)
    waiting.join(5)
    assert not waiting.is_alive() and second.state["state"] == "running"


def test_the_memory_in_use_is_known_on_every_system():
    # In a process of its own: here the new bytes could fit into what earlier tests have freed.
    code = """
import os
from agentmap.surface import jobs
before = jobs._in_use()
block = os.urandom(200 * 2**20)  # macOS would compress a repeated letter
print(before, jobs._in_use() - before)
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    before, more = map(int, done.stdout.split())
    assert before > 10 * 2**20 and more > 80 * 2**20


def test_a_call_is_not_called_done_before_its_result_can_be_had(add, monkeypatch):
    """Giving memory back after the work can take seconds; who asks meanwhile must not hear "done" and get nothing."""
    tidying, go = threading.Event(), threading.Event()
    add("glance", seconds=0)
    monkeypatch.setattr(jobs.picture, "forget", lambda: (tidying.set(), go.wait(30)))
    job = jobs.start("glance", {})
    assert tidying.wait(30)
    assert jobs.hand_over(job)["state"] == "running"
    go.set()
    assert job.finished.wait(30) and jobs.hand_over(job)["state"] == "done" and job.shown
