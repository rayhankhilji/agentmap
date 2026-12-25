"""Pictures in the size and arrangement a vision model reads well."""

from __future__ import annotations

import functools
import io
from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from agentmap.core import AgentMapError, View, Workspace

SIDE = 1568  # vision models scale anything larger down, or charge more for it
PER_SHEET = 24
_GAP = 8
_INK, _PAPER, _DIM = "#111111", "#ffffff", "#e8e8e8"

Item = View | str | Path | Image.Image | tuple[str | Path | Image.Image, str]


@functools.cache
def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in (
        "DejaVuSans.ttf",
        "Arial Unicode.ttf",
        "arial.ttf",
    ):  # wider script coverage than the built-in one
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def load(path: Path, side: int = SIDE) -> Image.Image:
    """Open upright, in RGB, no larger than `side`; large JPEGs are decoded small, which is much faster."""
    try:
        with Image.open(path) as im:
            im.draft("RGB", (side, side))
            im = ImageOps.exif_transpose(im)
            if im.mode in ("RGBA", "LA", "P", "PA"):
                im = im.convert("RGBA")
                im = Image.alpha_composite(Image.new("RGBA", im.size, _DIM), im)
            elif im.mode.startswith("I;16") or im.mode in ("I", "F"):  # depth and height maps
                low, high = im.getextrema()
                im = im.convert("F").point(lambda v: (v - low) * (255 / ((high - low) or 1)))
            im = im.convert("RGB")
            im.thumbnail((side, side), Image.Resampling.LANCZOS)
            return im
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as e:
        raise AgentMapError(f"{path.name} cannot be read as a picture: {e}") from None


def jpeg(im: Image.Image, quality: int = 85) -> bytes:
    out = io.BytesIO()
    im.save(out, "JPEG", quality=quality, optimize=True)
    return out.getvalue()


def caption(view: View) -> str:
    c, p = view.camera, view.provenance
    parts = [
        p.captured_at.strftime("%Y-%m-%d") if p.captured_at else "",
        f"heading {c.heading:.0f}°" if c.heading is not None else "",
        p.source,
    ]
    return " · ".join(x for x in parts if x)


def _pair(item: Item, ws: Workspace, side: int) -> tuple[Image.Image, str]:
    label = ""
    if isinstance(item, tuple):
        item, label = item
    if isinstance(item, View):
        if not item.path:
            raise AgentMapError(f"view {item.id} has no picture in the workspace yet")
        item, label = item.path, caption(item)
    if isinstance(item, Image.Image):
        im = item.convert("RGB")
        im.thumbnail((side, side), Image.Resampling.LANCZOS)
        return im, label
    path = ws.path(str(item))
    return load(path, side), label or path.stem


def _rows(ratios: list[float], width: int, height: float) -> list[list[int]]:
    """Fill rows left to right so that each, scaled to full width, is about `height` tall."""
    rows, row, total = [], [], 0.0
    for i, r in enumerate(ratios):
        if row and total + r / 2 > width / height:
            rows.append(row)
            row, total = [], 0.0
        row.append(i)
        total += r
    return [*rows, row]


def compose(items: Sequence[Item], ws: Workspace | None = None, start: int = 1) -> Image.Image:
    """One picture from many: whole images, uncropped, in rows, each with its number and label."""
    ws = ws or Workspace()
    if not items:
        raise AgentMapError("no pictures to show")
    if len(items) > PER_SHEET:
        raise AgentMapError(f"a sheet holds at most {PER_SHEET} pictures, got {len(items)}")
    count = len(items)
    cells = [_pair(i, ws, SIDE if count == 1 else SIDE // 2 if count <= 4 else SIDE // 3) for i in items]
    ratios = [min(max(im.width / im.height, 0.3), 5) for im, _ in cells]
    text = 20 if count <= 12 else 17
    strip = text + 10

    # The largest row height whose rows still fit a square of SIDE.
    height = float(SIDE)
    while height > 60:
        rows = _rows(ratios, SIDE, height)
        tall = [min((SIDE - _GAP * (len(r) - 1)) / sum(ratios[i] for i in r), height * 1.15) for r in rows]
        if sum(tall) + len(rows) * (strip + _GAP) <= SIDE:
            break
        height *= 0.96

    sheet = Image.new("RGB", (SIDE, round(sum(tall) + len(rows) * (strip + _GAP))), _PAPER)
    draw, y = ImageDraw.Draw(sheet), 0.0
    font = _font(text)
    for row, h in zip(rows, tall, strict=True):
        x = 0.0
        for i in row:
            w = ratios[i] * h
            im, label = cells[i]
            draw.rectangle((x, y + strip, x + w, y + strip + h), fill=_DIM)
            fitted = ImageOps.contain(im, (max(1, round(w)), max(1, round(h))), Image.Resampling.LANCZOS)
            sheet.paste(
                fitted, (round(x + (w - fitted.width) / 2), round(y + strip + (h - fitted.height) / 2))
            )
            line = f"{start + i}  {label}".strip()
            while draw.textlength(line, font=font) > w - 4 and len(line) > 3:
                line = line[:-2] + "…"
            draw.text((x + 2, y + 4), line, fill=_INK, font=font)
            x += w + _GAP
        y += h + strip + _GAP
    return sheet


def sheet(
    items: Sequence[Item], name: str, area: str = "surface", ws: Workspace | None = None, start: int = 1
) -> str:
    """Write `compose(items)` as files/<area>/<name>.jpg and return that path.

    `items`: views, picture paths, PIL images, or (path or image, label) pairs; at most 24.
    """
    ws = ws or Workspace()
    return ws.write(area, f"{name.removesuffix('.jpg')}.jpg", jpeg(compose(items, ws, start)))
