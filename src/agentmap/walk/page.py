"""The page itself: page.html, page.css and page.js with the numbers and pictures of one place, in one file."""

from __future__ import annotations

import base64
import html
import json
import re
from pathlib import Path

from agentmap.core import AgentMapError, Workspace

from .bake import bake

HERE = Path(__file__).resolve().parent


def save(scene, glb: str, ws: Workspace | None = None, *, title: str = "", call: dict | None = None) -> str:
    """Writes the page beside `glb` (a path in the workspace) and returns its path in the workspace.

    `scene` is the survey the file was made from: it knows the line of the street. `call` is what the page shows as the
    call that made it: tool, arguments and, if known, seconds. The credits are read from the text beside the file.
    """
    ws = ws or Workspace()
    source = ws.path(glb)
    credits = source.with_name(f"{source.stem}.credits.txt")
    text = credits.read_text(encoding="utf-8") if credits.is_file() else ""
    out = page(source.read_bytes(), credits=text, scene=scene, title=title, call=call)
    target = Path(glb).with_suffix(".html")
    source.with_suffix(".html").write_text(out, encoding="utf-8")
    return target.as_posix()


def page(raw: bytes, *, credits: str = "", scene=None, title: str = "", call: dict | None = None) -> str:
    """The page for the bytes of a GLB."""
    lines, street = _lines(scene, credits)
    data, files = bake(raw, credits=credits, lines=lines)
    data |= dict(street=street, title=title or street or "A surveyed place", call=_said(call), seconds=(call or {}).get("seconds"))  # fmt: skip
    files["place.json"] = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
    files["credits.txt"] = credits.encode()
    kind = {"place.json": "application/json", "credits.txt": "text/plain", "numbers.gz": "application/gzip"}
    inside = {k: _data(v, kind.get(k, "image/webp")) for k, v in sorted(files.items())}
    return _assembled(data["title"], inside)


def _lines(scene, credits: str) -> tuple[list, str]:
    """Centre lines and name of the street whose fronts were looked for, which the credits name in their first line."""
    street = m[1] if (m := re.match(r"(.+): photographs on the walls\n", credits)) else ""
    roads = [r for r in scene.roads if r.name and r.name == street and r.level == 0] if scene else []
    return [r.line for r in roads if len(r.line) > 1], street if roads else ""


def _said(call: dict | None) -> str:
    if not call:
        return ""

    def written(v) -> str:
        if isinstance(v, str):
            return json.dumps(v, ensure_ascii=False)
        return str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)

    given = ", ".join(f"{k}={written(v)}" for k, v in call.get("arguments", {}).items())
    return f"{call['tool']}({given})"


def _data(raw: bytes, kind: str) -> str:
    return f"data:{kind};base64,{base64.b64encode(raw).decode()}"


def _web(path: str) -> Path:
    """A file that the page shares with the explorer, from the installed package or from the repository."""
    for folder in (HERE.parent / "_web", HERE.parents[2] / "web"):
        if (folder / path).is_file():
            return folder / path
    raise AgentMapError(f"{path} is not part of this installation")


def _three() -> str:
    """three.js as a plain script: a page opened from disk may import nothing."""
    text = _web("vendor/three.module.min.js").read_text(encoding="utf-8")
    body, names = re.fullmatch(r"(.*)export\{([^}]*)\};?\s*", text, re.S).groups()
    pairs = [n.split(" as ") for n in names.split(",")]
    return f"globalThis.THREE=(()=>{{{body}\nreturn {{{','.join(f'{p[-1]}:{p[0]}' for p in pairs)}}}}})()"


def _assembled(title: str, files: dict[str, str]) -> str:
    css = (HERE / "page.css").read_text(encoding="utf-8")
    css = re.sub(
        r"url\((fonts/[^)]+)\)", lambda m: f"url({_data(_web(m[1]).read_bytes(), 'font/woff2')})", css
    )
    parts = {
        "TITLE": html.escape(title),
        "CSS": css,
        "FILES": json.dumps(files),
        "THREE": _three(),
        "PAGE": (HERE / "page.js").read_text(encoding="utf-8"),
    }
    text = (HERE / "page.html").read_text(encoding="utf-8")
    return re.sub(r"\{\{(\w+)\}\}", lambda m: parts[m[1]], text)
