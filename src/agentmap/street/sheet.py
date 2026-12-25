"""Contact sheets: a hundred views in one look, each with the number that finds it again."""

from __future__ import annotations

import io
import math
import unicodedata
from collections.abc import Sequence

from PIL import Image, ImageDraw, ImageFont

from agentmap.core import Workspace

INK, PAPER, MUTED = (236, 236, 232), (18, 18, 19), (150, 150, 146)


def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.load_default(size)


def _fit(draw: ImageDraw.ImageDraw, text: str, width: int) -> str:
    """The text in one line of that width, shortened in the middle, since both its ends matter."""
    text = unicodedata.normalize("NFC", text)
    keep = len(text)
    short = text
    while draw.textlength(short, _font(12)) > width and keep > 6:
        keep -= 1
        short = text[: (keep + 1) // 2] + ".." + text[-(keep // 2) :]
    return short


def contact_sheet(
    ws: Workspace,
    items: Sequence[tuple[str, str]],
    name: str,
    title: str,
    *,
    columns: int | None = None,
    width: int = 1568,
    per_sheet: int = 60,
) -> list[str]:
    """Draw (path, label) pairs in reading order; returns the paths of one or more sheets.

    1568 px is what vision models take in without shrinking, so labels stay legible.
    """
    paths = []
    pages = [items[i : i + per_sheet] for i in range(0, len(items), per_sheet)]
    for page, part in enumerate(pages):
        n = columns or max(2, min(8, math.ceil(math.sqrt(len(part) * 1.1))))
        gap, line = 6, 17
        cell = (width - gap * (n + 1)) // n
        thumbs = []
        for path, _ in part:
            with Image.open(ws.path(path)) as im:
                im.draft("RGB", (cell * 2, cell * 2))
                t = im.convert("RGB")
            t.thumbnail((cell, cell), Image.Resampling.LANCZOS)
            thumbs.append(t)
        rows = [range(i, min(i + n, len(part))) for i in range(0, len(part), n)]
        heights = [max(thumbs[i].height for i in r) + line for r in rows]
        sheet = Image.new("RGB", (width, 34 + sum(heights) + gap * (len(rows) + 1)), PAPER)
        draw = ImageDraw.Draw(sheet)
        suffix = f"   {page + 1}/{len(pages)}" if len(pages) > 1 else ""
        draw.text((gap + 2, 9), title + suffix, INK, _font(16))
        y = 34 + gap
        for r, h in zip(rows, heights, strict=True):
            for col, i in enumerate(r):
                x = gap + col * (cell + gap)
                sheet.paste(thumbs[i], (x + (cell - thumbs[i].width) // 2, y))
                draw.text((x + 1, y + h - line + 2), _fit(draw, part[i][1], cell), MUTED, _font(12))
            y += h + gap
        out = io.BytesIO()
        sheet.save(out, "JPEG", quality=88)
        tail = f"-{page + 1}" if len(pages) > 1 else ""
        paths.append(ws.write("street", f"{name}/sheet{tail}.jpg", out.getvalue()))
    return paths
