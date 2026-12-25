"""A workspace is a plain folder an agent can read with its ordinary file tools.

    <root>/records/<kind>.jsonl    one JSON object per line; for a repeated id the last line wins
    <root>/files/<area>/...        images, meshes and everything else

There is no database and no hidden state: copying the folder copies the work.

The folder is AGENTMAP_HOME, or else the nearest workspace at or above the working directory. A new one is called
`agentmap`, where a person finds it; in a git repository `.agentmap`, out of the way of the code.
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, TypeVar

from pydantic import BaseModel

from .types import AgentMapError

M = TypeVar("M", bound=BaseModel)

# The umask can only be read by setting it, which affects every thread, so do it once at import.
_UMASK = os.umask(0o077)
os.umask(_UMASK)


@contextmanager
def _locked(f: IO) -> Iterator[None]:
    """Hold an exclusive lock on an open file, so that parallel writers never interleave lines."""
    if sys.platform == "win32":
        import msvcrt

        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
        try:
            yield
            f.flush()
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(f, fcntl.LOCK_EX)  # released when the file closes, after its buffer is written
        yield


HIDDEN, VISIBLE = ".agentmap", "agentmap"


def _is_workspace(folder: Path) -> bool:
    """Something else may be called `agentmap`: a clone of the repository, or a Python package."""
    return any((folder / part).is_dir() for part in ("records", "files", "jobs")) and not (folder / ".git").exists()


def _existing(folder: Path) -> Path | None:
    if (folder / HIDDEN).is_dir():
        return folder / HIDDEN
    return folder / VISIBLE if _is_workspace(folder / VISIBLE) else None


def workspace_in(folder: Path) -> Path:
    """The workspace of this folder: the one it has, or where a new one belongs."""
    if found := _existing(folder):
        return found
    visible = folder / VISIBLE
    taken = visible.is_file() or (visible.is_dir() and any(visible.iterdir()))
    in_git = any((f / ".git").exists() for f in (folder, *folder.parents))
    return folder / HIDDEN if taken or in_git else visible


def workspace_here() -> Path:
    """The nearest workspace at or above the working directory, as git does, or where a new one belongs."""
    here = Path.cwd()
    for folder in (here, *here.parents):
        # The one in the home belongs to agents without a project, not to every folder below it.
        if (found := _existing(folder)) and (folder == here or found.name == HIDDEN or folder != Path.home()):
            return found
    return workspace_in(here)


class Workspace:
    def __init__(self, root: str | Path | None = None):
        self.root = Path(root or os.environ.get("AGENTMAP_HOME") or workspace_here()).resolve()

    def _records(self, kind: str) -> Path:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", kind):
            raise ValueError(f"bad record kind: {kind!r}")
        return self.root / "records" / f"{kind}.jsonl"

    def put(self, kind: str, *records: BaseModel) -> None:
        path = self._records(kind)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as f, _locked(f):
            f.write("".join(r.model_dump_json(exclude_none=True) + "\n" for r in records))

    def all(self, kind: str, model: type[M]) -> list[M]:
        path = self._records(kind)
        if not path.exists():
            return []
        found: dict[str, M] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            record = model.model_validate_json(line)
            found[getattr(record, "id", line)] = record
        return list(found.values())

    def get(self, kind: str, model: type[M], id: str) -> M:
        for record in self.all(kind, model):
            if getattr(record, "id", None) == id:
                return record
        raise AgentMapError(f"no {kind} record with id {id!r} in {self.root}")

    def path(self, relative: str) -> Path:
        """Resolve a workspace path, refusing anything that would leave the workspace."""
        full = (self.root / relative).resolve()
        if not full.is_relative_to(self.root):
            raise AgentMapError(f"path is outside the workspace: {relative}")
        return full

    def write(self, area: str, name: str, data: bytes) -> str:
        """Write a file atomically and return its path relative to the workspace."""
        full = self.path(f"files/{area}/{name}")
        full.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=full.parent)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            # mkstemp makes private files; a workspace is meant to be shared like any other folder.
            os.chmod(tmp, 0o666 & ~_UMASK)
            os.replace(tmp, full)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        return full.relative_to(self.root).as_posix()
