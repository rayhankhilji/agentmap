"""What surface itself offers: looking at pictures and at the workspace."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field

from agentmap.core import AgentMapError, View, Workspace, tool

from . import pictures

_IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".gif", ".bmp"}


class Showed(BaseModel):
    count: int = Field(description="pictures that matched")
    preview: str
    shown: dict[int, str] = Field(description="number on the sheet to file or view id")
    next_start: int | None = None


@tool("show", read_only=True)
def show(
    paths: Annotated[
        list[str], Field(description="files, folders or patterns such as files/street/**/*.jpg")
    ] = [],  # noqa: B006
    views: Annotated[list[str], Field(description="View ids")] = [],  # noqa: B006
    region: Annotated[
        list[float] | None,
        Field(description="left, top, right, bottom as fractions 0 to 1, cut from the full-size original"),
    ] = None,
    start: Annotated[int, Field(ge=1, description="first picture to show, for more than fit")] = 1,
    limit: Annotated[int, Field(ge=1, le=pictures.PER_SHEET)] = 12,
) -> Showed:
    """Pictures from the workspace, as an image. One is shown at up to 1568 px; several as a numbered sheet.

    `region` enlarges a part of each picture, for reading signs or counting windows.
    """
    ws = Workspace()
    found: list[tuple[str, str]] = []  # what to call it, file
    if views:
        records = {v.id: v for v in ws.all("views", View)}
        for id in views:
            if id not in records:
                raise AgentMapError(f"no view {id!r} in this workspace, which holds {len(records)}")
            if not (path := records[id].path):
                raise AgentMapError(f"view {id} is known but its picture has not been downloaded")
            found.append((id, path))
    for given in paths:
        found += [(p, p) for p in _expand(ws, given)]
    if not found:
        raise AgentMapError(f"no pictures match {paths or views or 'an empty request'} in {ws.root}")
    if start > len(found):
        raise AgentMapError(f"start is {start} but only {len(found)} pictures match")
    part = found[start - 1 : start - 1 + limit]
    items = [
        (_crop(ws.path(file), region) if region else file, name.rsplit("/", 1)[-1]) for name, file in part
    ]
    if len(items) == 1:
        image = items[0][0] if region else pictures.load(ws.path(items[0][0]))
    else:
        image = pictures.compose(items, ws, start)
    key = hashlib.sha256(repr((part, region, start)).encode()).hexdigest()[:8]
    after = start + len(part)
    return Showed(
        count=len(found),
        preview=ws.write("surface", f"shown/{key}.jpg", pictures.jpeg(image)),
        shown={start + i: name for i, (name, _) in enumerate(part)},
        next_start=after if after <= len(found) else None,
    )


def _expand(ws: Workspace, given: str) -> list[str]:
    root = ws.root
    asked = Path(given)
    relative = (asked.relative_to(root) if asked.is_relative_to(root) else asked).as_posix()
    if any(c in relative for c in "*?["):
        if asked.is_absolute() and relative == asked.as_posix() or ".." in relative.split("/"):
            raise AgentMapError(f"path is outside the workspace {root}: {given}")
        hits = [p for p in root.glob(relative) if p.resolve().is_relative_to(root)]
    else:
        full = ws.path(relative)
        if not full.exists():
            raise AgentMapError(f"no such file in the workspace {root}: {given}")
        hits = list(full.rglob("*")) if full.is_dir() else [full]
        if full.is_file():
            return [full.relative_to(root).as_posix()]
    return sorted(p.relative_to(root).as_posix() for p in hits if p.suffix.lower() in _IMAGES and p.is_file())


def _crop(path, region: list[float]):
    from PIL import Image, ImageOps

    if len(region) != 4 or not (0 <= region[0] < region[2] <= 1 and 0 <= region[1] < region[3] <= 1):
        raise AgentMapError(f"region is left, top, right, bottom with 0 <= left < right <= 1, got {region}")
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            w, h = im.size
            box = (round(region[0] * w), round(region[1] * h), round(region[2] * w), round(region[3] * h))
            cut = im.crop((box[0], box[1], max(box[2], box[0] + 1), max(box[3], box[1] + 1)))
    except (OSError, Image.DecompressionBombError) as e:
        raise AgentMapError(f"{path.name} cannot be read as a picture: {e}") from None
    if max(cut.size) < pictures.SIDE // 2:  # small cuts are easier to read enlarged
        cut = ImageOps.contain(cut, (pictures.SIDE // 2, pictures.SIDE // 2), Image.Resampling.LANCZOS)
    cut.thumbnail((pictures.SIDE, pictures.SIDE), Image.Resampling.LANCZOS)
    return cut


class Listing(BaseModel):
    root: str
    python: str | None = Field(default=None, description="interpreter that can import agentmap")
    records: dict[str, int] | None = None
    files: dict[str, int] | None = None
    entries: list[str] | None = None
    text: str | None = None
    next_start: int | None = None


@tool("workspace", read_only=True)
def workspace(
    path: Annotated[
        str, Field(description="a folder to list or a text file to read; empty for an overview")
    ] = "",
    start: Annotated[
        int, Field(ge=0, description="first character of a text file, first entry of a folder")
    ] = 0,
) -> Listing:
    """The folder that holds every result: record counts, files, the text of one file.

    records/<kind>.jsonl has one JSON object per line; files/<area>/ has pictures, models and data.
    The same tools are a Python library for the interpreter `python`:
    `import agentmap; agentmap.show(paths=[...])`.
    """
    ws = Workspace()
    if not path:
        records = {}
        for p in sorted((ws.root / "records").glob("*.jsonl")):
            with p.open("rb") as f:
                records[p.stem] = sum(1 for _ in f)
        files: dict[str, int] = {}
        for p in (ws.root / "files").rglob("*"):
            if p.is_file():
                area = p.relative_to(ws.root / "files").parts[0]
                files[area] = files.get(area, 0) + 1
        return Listing(root=str(ws.root), python=sys.executable, records=records, files=files)
    full = ws.path(path)
    if full.is_dir():
        names = sorted(p.name + "/" * p.is_dir() for p in full.iterdir())
        rest = start + 200 if len(names) > start + 200 else None
        return Listing(root=str(ws.root), entries=names[start : start + 200], next_start=rest)
    if not full.exists():
        raise AgentMapError(f"no such file in the workspace {ws.root}: {path}")
    if full.suffix.lower() in _IMAGES:
        raise AgentMapError(f"{path} is a picture; `show` returns pictures")
    size = 1000
    with full.open(encoding="utf-8", errors="replace") as f:
        f.read(start)
        text = f.read(size)
        more = bool(f.read(1))
    return Listing(root=str(ws.root), text=text, next_start=start + size if more else None)
