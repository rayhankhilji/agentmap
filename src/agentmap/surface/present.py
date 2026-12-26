"""What an agent gets to see of a result.

A tool returns everything it knows. Here that becomes compact JSON: unknown values left out, workspace paths
made absolute, invisible characters removed, long lists cut with the cut stated and the whole kept in a file.
"""

from __future__ import annotations

import json
import time
import unicodedata
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from agentmap.core import Workspace

LIMIT = 7000  # characters of JSON, about 2,000 tokens
LONGEST_TEXT = 1200  # characters of one string
KEEP = 3  # a cut list still shows this many items
PREVIEWS = 4
_JOINERS = "\u200c\u200d"  # part of the spelling of Persian, Indic scripts and emoji


@dataclass
class Shown:
    data: Any
    previews: list[Path] = field(default_factory=list)

    @property
    def text(self) -> str:
        return self.data if isinstance(self.data, str) else dumps(self.data)


def dumps(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def clean(text: str) -> str:
    """Text from the internet can carry characters no person sees but a model reads."""
    if text.isascii() and text.isprintable():
        return text
    return "".join(
        c
        for c in text
        if c in "\n\t" or c in _JOINERS or unicodedata.category(c) not in ("Cc", "Cf", "Co", "Cs", "Cn")
    )


def _plain(node: Any, root: Path) -> Any:
    if isinstance(node, dict):
        return {clean(str(k)): _plain(v, root) for k, v in node.items() if v is not None}
    if isinstance(node, list):
        return [_plain(v, root) for v in node]
    if isinstance(node, float):
        return round(node, 7)
    if isinstance(node, str):
        if node.startswith("files/") and "\n" not in node and (root / node).exists():
            return str(root / node)
        return clean(node)
    return node


def _fallback(value: Any) -> Any:
    return value.tolist() if hasattr(value, "tolist") else str(value)  # numpy, mostly


def _brief(node: Any, seen: list[str], where: str = "") -> Any:
    """Records of pictures, reduced to what one chooses by. A `View` in full is 1,500 characters, mostly origin."""
    if isinstance(node, list):
        return [_brief(v, seen, where) for v in node]
    if not isinstance(node, dict):
        return node
    camera, origin = node.get("camera"), node.get("provenance")
    if not (isinstance(camera, dict) and isinstance(origin, dict) and "id" in node):
        return {k: _brief(v, seen, f"{where}.{k}" if where else k) for k, v in node.items()}
    if where not in seen:
        seen.append(where)
    position = camera.get("position") or {}
    numbers = {k: v for k, v in (node.get("extra") or {}).items() if isinstance(v, int | float)}
    short = {
        "path": node.get("path"),
        "id": node["id"],
        "lat": position.get("lat"),
        "lon": position.get("lon"),
        **{k: camera.get(k) for k in ("heading", "pitch", "hfov")},
        "date": (origin.get("captured_at") or "")[:10] or None,
        **numbers,
        "license": origin.get("license", {}).get("id"),
    }
    return {k: v for k, v in short.items() if v is not None}


def _size(node: Any) -> int:
    return len(dumps(node))


def _lists(node: Any, where: str = "") -> list[tuple[int, str, list]]:
    """Every list that can still be cut, with its size and a readable place such as buildings[].outline."""
    found = []
    if isinstance(node, dict):
        for k, v in node.items():
            found += _lists(v, f"{where}.{k}" if where else k)
    elif isinstance(node, list):
        if len(node) > KEEP:
            found.append((_size(node), where, node))
        for v in node:
            found += _lists(v, f"{where}[]")
    return found


def _cut(data: Any, limit: int) -> dict[str, str]:
    """Shorten the largest lists in place until the result fits. Returns what was cut."""
    cuts: dict[str, str] = {}

    def shorten(node: Any) -> Any:
        if isinstance(node, dict):
            return {k: shorten(v) for k, v in node.items()}
        if isinstance(node, list):
            return [shorten(v) for v in node]
        if isinstance(node, str) and len(node) > LONGEST_TEXT:
            cuts["text"] = f"strings longer than {LONGEST_TEXT} characters"
            return node[:LONGEST_TEXT] + "…"
        return node

    if isinstance(data, dict):
        data.update(shorten(data))
    while (size := _size(data)) > limit and (candidates := _lists(data)):
        _, where, target = max(candidates, key=lambda c: c[0])
        total, excess, kept = len(target), size - limit, len(target)
        while kept > KEEP and excess > 0:
            kept -= 1
            excess -= _size(target[kept]) + 1
        del target[kept:]
        cuts[where] = "shortened" if "[]" in where else f"{kept} of {total}"
    return cuts


def _said(why: Any, first: dict[str, str]) -> bool:
    return isinstance(why, str) and bool(why) and any(said.endswith(why) for said in first.values())


def show(
    name: str,
    result: Any,
    ws: Workspace | None = None,
    limit: int | None = LIMIT,
    first: dict[str, str] | None = None,
) -> Shown:
    """`limit=None` leaves everything in. `first` comes before the result, and is not repeated in its gaps."""
    ws = ws or Workspace()
    data = TypeAdapter(Any).dump_python(result, mode="json", exclude_none=True, fallback=_fallback)
    data = _plain(data, ws.root)
    if isinstance(data, list):
        data = {"items": data}
    if not isinstance(data, dict):
        return Shown(data if isinstance(data, str) else {"result": data})
    if first:
        if isinstance(gaps := data.get("gaps"), list):
            data["gaps"] = [g for g in gaps if not (isinstance(g, dict) and _said(g.get("why"), first))]
        data = {**first, **data}
    whole, cuts = dumps(data), {}
    if limit:
        shortened: list[str] = []
        data = _brief(data, shortened)
        cuts = {where: "short form" for where in shortened}
        for where, what in _cut(data, limit).items():
            cuts[where] = f"{what}, short form" if where in cuts else what
    if cuts:
        file = f"results/{name}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}.json"
        data = {"_cut": cuts, "_full": str(ws.path(ws.write("surface", file, whole.encode()))), **data}
    pictures = data.get("preview") or []
    paths = [
        ws.path(p) for p in ([pictures] if isinstance(pictures, str) else pictures) if isinstance(p, str)
    ]
    return Shown(data, [p for p in paths if p.is_file()][:PREVIEWS])
