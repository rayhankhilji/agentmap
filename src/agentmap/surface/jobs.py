"""Work that outlasts a client's patience.

Clients give up on a tool call after anything from 30 seconds to hours. So a call runs in a thread; when it is
not done in time, the agent gets a job id and asks again. What an agent can see of a job lives in
`jobs/<id>.json` in the workspace. If the process dies, asking for the job starts the same call again, and
tools skip what they find in the workspace, so work goes on from where it stopped.
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agentmap.core import AgentMapError, Workspace, picture
from agentmap.core.deadline import Allotted, within

from . import catalog
from .present import Shown, dumps, show

LONG_S = 120  # tools that may take longer than this are long ones
FULL = 1.3 * 2**30  # of the 3 GB that all calls together may take, so that the next one has its 1.5
WAIT_S = float(os.environ.get("AGENTMAP_WAIT_S", 25))  # the shortest documented client limit is 30 s

_reporter: contextvars.ContextVar[Callable[[float, float | None, str], None] | None] = contextvars.ContextVar(
    "agentmap_progress", default=None
)


class Cancelled(AgentMapError):
    pass


def progress(done: float, total: float | None = None, note: str = "") -> None:
    """Report how far a tool is. Cheap, and safe to call anywhere; outside a job it does nothing.

    Call it from the thread the tool was called in. A cancelled job stops here.
    """
    if report := _reporter.get():
        report(done, total, note)


def reporting(report: Callable[[float, float | None, str], None]) -> None:
    _reporter.set(report)


class _Lock:
    """Held by the process that runs a job; the system releases it when that process ends, however it ends."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("a+b")

    def take(self) -> bool:
        try:
            if sys.platform == "win32":
                import msvcrt

                self.file.seek(0)
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            self.file.close()
            return False

    def release(self) -> None:
        self.file.close()


class _Log:
    """What this process is working on, on disk, so that the next one can say what was lost if this one is killed.

    The file is locked while its process lives, and gone when nothing was running at the end.
    """

    def __init__(self):
        self.guard = threading.Lock()
        self.calls: dict[str, float] = {}
        self.lock: _Lock | None = None
        self.file: Path | None = None

    def note(self, job: Job, begins: bool) -> None:
        with self.guard, contextlib.suppress(OSError):
            if begins:
                self.calls[job.id] = job.began
            else:
                self.calls.pop(job.id, None)
            if not self.file:
                self.file = job.ws.root / "jobs" / f"process-{os.getpid()}-{uuid.uuid4().hex[:6]}.txt"
                self.lock = _Lock(self.file.with_suffix(".lock"))
                self.lock.take()
            self.file.write_text(dumps(self.calls), encoding="utf-8")


_log = _Log()


def lost(ws: Workspace | None = None) -> str | None:
    """Said once: which calls an earlier process was working on when it ended, and what they had saved."""
    ws = ws or Workspace()
    said = []
    for file in sorted((ws.root / "jobs").glob("process-*.txt")):
        lock = _Lock(file.with_suffix(".lock"))
        if not lock.take():
            continue
        with contextlib.suppress(OSError, ValueError):
            calls = json.loads(file.read_text(encoding="utf-8"))
            file.unlink()
            if calls:
                since = min(calls.values()) - 1
                kept = [p for p in (ws.root / "files").rglob("*") if p.is_file() and p.stat().st_mtime > since]
                folders = Counter(p.parent.relative_to(ws.root).as_posix() for p in kept)
                saved = ", ".join(f"{n} in {f}" for f, n in folders.most_common(5)) or "none"
                said.append(
                    f"The server ended during {', '.join(calls)} and was started again. Files saved until then: "
                    f"{saved}. The same call again continues from there."
                )
        lock.release()
        with contextlib.suppress(OSError):
            file.with_suffix(".lock").unlink()
    return " ".join(said) or None


def _in_use() -> int:
    """Bytes of memory this process holds now."""
    import psutil

    return psutil.Process().memory_info().rss


class _Turns:
    """Agents send many calls at once. Each may hold several panoramas of 300 MB, and together they only slow each
    other down, so one long call and two others run at a time, and none begins beside others while the process
    already holds FULL. What this area does itself never waits."""

    def __init__(self):
        self.free = threading.Condition()
        self.holding: dict[Job, bool] = {}  # job, whether it is a long one

    def take(self, job: Job, long: bool) -> None:
        with self.free:
            while [*self.holding.values()].count(long) >= (1 if long else 2) or self._full():
                job.state |= {"state": "waiting", "note": "for " + ", ".join(j.id for j in self.holding)}
                if job.visible:
                    job.save()
                self.free.wait(0.5)
                if job.cancelled:
                    raise Cancelled(f"{job.id} was cancelled before it began")
            self.holding[job] = long
        job.state |= {"state": "running", "note": ""}
        job.began = time.time()

    def _full(self) -> bool:
        if not self.holding or _in_use() < FULL:
            return False
        picture.forget()  # part of it may be spare
        return _in_use() >= FULL

    def give(self, job: Job) -> None:
        with self.free:
            self.holding.pop(job, None)
            self.free.notify_all()
            idle = not self.holding
        if idle:
            picture.forget()


_turns = _Turns()


class Job:
    def __init__(self, tool: str, given: dict[str, Any], ws: Workspace):
        self.tool, self.given, self.ws = tool, given, ws
        key = hashlib.sha256(dumps([tool, given]).encode()).hexdigest()[:6]
        self.id = f"{tool}-{key}"
        self.file = ws.root / "jobs" / f"{self.id}.json"
        self.lock: _Lock | None = None
        self.finished = threading.Event()
        self.cancelled = False
        self.visible = False  # written to disk only once the agent has been told about it
        self.started = self.began = time.time()
        self.allotted: Allotted | None = None
        self.state: dict[str, Any] = {"state": "running"}
        self.shown: Shown | None = None
        self.error: AgentMapError | None = None
        self._saved = 0.0
        self._guard = threading.Lock()

    def _report(self, done: float, total: float | None, note: str) -> None:
        if self.cancelled:
            raise Cancelled(f"{self.id} was cancelled; what it had finished is in the workspace")
        self.state |= {"done": done, "total": total, "note": note}
        if self.visible and time.time() - self._saved > 1:
            self.save()

    def _work(self, tool, args) -> None:
        reporting(self._report)
        ended = "done"
        try:
            if tool.area != "surface":
                _turns.take(self, tool.within_s > LONG_S)
                _log.note(self, True)
            with within(math.inf) as self.allotted:
                result = catalog.run(tool, args)
            if self.cancelled:
                self._report(0, None, "")
            self.shown = show(self.tool, result, self.ws, first=catalog.taken_for(tool, args))
        except Cancelled as e:
            self.error, ended = e, "cancelled"
        except AgentMapError as e:
            self.error, ended = e, "failed"
        except Exception as e:  # presenting failed, not the tool
            self.error, ended = AgentMapError(f"{type(e).__name__}: {e}"), "failed"
        finally:
            _turns.give(self)
            if tool.area != "surface":
                _log.note(self, False)
        from . import journal

        journal.record(tool, catalog.chosen(tool, self.given, args), self.began, self.shown, self.ws)
        with self._guard:  # only now: tidying up takes seconds, and "done" means that the result can be had
            self.state["state"] = ended
            self.finished.set()
            if self.visible:
                self._write()
        if self.lock:
            self.lock.release()

    def start(self) -> None:
        tool = catalog.find(self.tool)
        args = catalog.validate(tool, self.given)
        context = contextvars.copy_context()
        threading.Thread(target=context.run, args=(self._work, tool, args), daemon=True, name=self.id).start()

    def save(self) -> None:
        with self._guard:
            self.visible = True
            self._write()

    def _write(self) -> None:
        self._saved = time.time()
        record = {"id": self.id, "tool": self.tool, "arguments": self.given, **self.summary()}
        if self.shown:
            record |= {"result": self.shown.data, "previews": [str(p) for p in self.shown.previews]}
        if self.error:
            record["error"] = str(self.error)
        self.file.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.file.with_suffix(".tmp")
        temporary.write_text(dumps(record), encoding="utf-8")
        os.replace(temporary, self.file)

    def summary(self) -> dict[str, Any]:
        seconds = round(time.time() - self.started)
        out = {k: v for k, v in self.state.items() if v not in (None, "")}
        return {"job": self.id, **out, "seconds": seconds}


_running: dict[tuple[str, str], Job] = {}
_table = threading.Lock()


def start(tool: str, given: dict[str, Any], ws: Workspace | None = None) -> Job:
    """Begin a call, or join the identical one that is already running in this process."""
    job = Job(tool, given, ws or Workspace())
    key = (str(job.ws.root), job.id)
    with _table:
        for k in [k for k, j in _running.items() if j.finished.is_set() and time.time() - j.started > 3600]:
            del _running[k]
        known = _running.get(key)
        if known and not known.finished.is_set():
            return known
        job.start()
        _running[key] = job
    return job


def hand_over(job: Job) -> dict[str, Any]:
    """The agent stops waiting: from now on the job is on disk, and marked as alive by its lock.

    It may end at this very moment, so look at `finished` after this and not before."""
    if not job.lock:
        lock = _Lock(job.file.with_suffix(".lock"))
        if lock.take():
            job.lock = lock
    job.save()
    return job.summary()


def listing(ws: Workspace | None = None) -> list[dict[str, Any]]:
    ws = ws or Workspace()
    files = sorted((ws.root / "jobs").glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [_status(ws, json.loads(f.read_text(encoding="utf-8"))) for f in files[:20]]


def _status(ws: Workspace, record: dict[str, Any]) -> dict[str, Any]:
    if record["state"] in ("running", "waiting") and (str(ws.root), record["id"]) not in _running:
        if not _alive(ws, record["id"]):
            record["state"] = "interrupted"
    return {k: record[k] for k in ("job", "state", "done", "total", "note", "seconds", "restarts") if k in record}


def _alive(ws: Workspace, id: str) -> bool:
    lock = _Lock(ws.root / "jobs" / f"{id}.lock")
    if lock.take():
        lock.release()
        return False
    return True


def resume(id: str, ws: Workspace | None = None) -> Job | Shown | dict[str, Any]:
    """The live job, or its finished result, or its status if another process runs it. Restarts a dead one."""
    ws = ws or Workspace()
    if job := _running.get((str(ws.root), id)):
        return job
    file = ws.root / "jobs" / f"{id}.json"
    if not re.fullmatch(r"[\w-]+", id) or not file.exists():
        known = [j["job"] for j in listing(ws)]
        raise AgentMapError(f"no job {id!r}; jobs here: {', '.join(known) or 'none'}")
    record = json.loads(file.read_text(encoding="utf-8"))
    if record["state"] == "done":
        return Shown(record["result"], [p for p in map(Path, record["previews"]) if p.is_file()])
    if record["state"] in ("failed", "cancelled"):
        raise AgentMapError(record["error"])
    if _alive(ws, id):
        return _status(ws, record)
    job = start(record["tool"], record["arguments"], ws)
    job.state["restarts"] = record.get("restarts", 0) + 1  # the process that ran it ended; without this it looks stuck
    hand_over(job)
    return job


def cancel(id: str, ws: Workspace | None = None) -> dict[str, Any]:
    ws = ws or Workspace()
    job = _running.get((str(ws.root), id))
    if not job or job.finished.is_set():
        raise AgentMapError(f"{id!r} is not running in this process, so there is nothing to cancel")
    job.cancelled = True
    if job.allotted:
        job.allotted.stop()
    job.finished.wait(5)
    return {"job": id, "state": "cancelled" if job.finished.is_set() else "stopping at its next step"}
