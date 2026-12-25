"""The calls of a workspace in order, in records/calls.jsonl, so that a run can be looked at again.

It stays on this machine and says no more about a person than the results beside it: a text an agent passed is
kept only if it is one of a fixed set of choices or stands in the result. Failed calls keep no text at all.
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel

from agentmap.core import Tool, Workspace

from . import catalog
from .present import Shown

_WHERE = ("id", "lat", "lon", "heading", "pitch", "hfov", "scene_id", "folder")


class Call(BaseModel):
    id: str
    at: str
    tool: str
    arguments: dict[str, Any] = {}
    seconds: float
    failed: bool | None = None
    preview: list[str] = []
    result: dict[str, Any] = {}


def _kept(value: Any, field: dict[str, Any], result: str) -> bool:
    if isinstance(value, str):
        return (
            value in field.get("enum", ()) or bool(value) and json.dumps(value, ensure_ascii=False) in result
        )
    if isinstance(value, dict | list | tuple):
        return False
    return True


def record(tool: Tool, arguments: dict[str, Any], started: float, shown: Shown | None, ws: Workspace) -> None:
    """Add one call. `arguments` are the ones given, without defaults; `started` is `time.time()` before it."""
    if tool.name == "workspace":
        return
    fields, whole = catalog.schema(tool)["properties"], shown.text if shown else ""
    kept: dict[str, Any] = {}
    for name, value in arguments.items():
        field = fields.get(name, {})
        if isinstance(value, list | tuple):
            items = [v for v in value if _kept(v, field.get("items", {}), whole)]
            if items:
                kept[name] = items
        elif _kept(value, field, whole):
            kept[name] = value
    root = f"{ws.root}/"
    data = shown.data if shown and isinstance(shown.data, dict) else {}
    where = {k: data[k] for k in _WHERE if isinstance(data.get(k), str | int | float)}
    call = Call(
        id=uuid.uuid4().hex[:12],
        at=datetime.fromtimestamp(started, UTC).isoformat(timespec="milliseconds"),
        tool=tool.name,
        arguments=kept,
        seconds=round(time.time() - started, 2),
        failed=None if shown else True,
        preview=[p.as_posix().removeprefix(root) for p in shown.previews] if shown else [],
        result={k: v.removeprefix(root) if isinstance(v, str) else v for k, v in where.items()},
    )
    try:
        ws.put("calls", call)
    except OSError:
        pass  # a full disk must not turn a good result into a failure
