"""Static collections of one GeoTIFF per map sheet: the national imagery of New Zealand.

Sheets follow the Topo50 series: 24 by 36 km, a letter pair by row and a number by column, divided into tiles named
`<sheet>_<scale>_<row><column>`. The collection lists the tiles that exist. Where a tile lies is read from the file."""

from __future__ import annotations

import math
import re
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np

from agentmap.core import AgentMapError
from agentmap.core.http import get_json

from .model import Access
from .readers import Raster, Window, cog

LEFT, TOP, WIDE, HIGH = 988000, 6234000, 24000, 36000  # the corner of sheet AS00 in EPSG:2193, metres
LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"
ROWS = [a + b for a in "ABC" for b in LETTERS][LETTERS.index("S") :]
MOST = 24


@lru_cache(8)
def _tiles(url: str) -> dict[str, str]:
    found = {}
    for link in get_json(url).get("links", []):
        if link.get("rel") == "item":
            stem = link["href"].removesuffix(".json").removeprefix("./")
            found[stem.rsplit("/", 1)[-1]] = f"{url.rsplit('/', 1)[0]}/{stem}.tiff"
    return found


def name(x: float, y: float, scale: int) -> str:
    """The tile of the series 1:`scale` at a point in EPSG:2193."""
    across, down = (x - LEFT) / WIDE, (TOP - y) / HIGH
    sheet = f"{ROWS[int(down)]}{int(across):02d}"
    if scale == 50000:
        return sheet
    n, digits = 50000 // scale, 3 if scale == 500 else 2
    row, col = int(down % 1 * n) + 1, int(across % 1 * n) + 1
    return f"{sheet}_{scale}_{row:0{digits}d}{col:0{digits}d}"


def read(a: Access, w: Window) -> Raster:
    tiles = _tiles(a.url)
    scales = {int(m[1]) if (m := re.fullmatch(r"\w{4}_(\d+)_\d+", k)) else 50000 for k in tiles}
    left, bottom, right, top = w.box(a.epsg)
    wanted = set()
    for scale in scales:
        dx, dy = WIDE * scale / 50000, HIGH * scale / 50000
        for i in range(math.floor((left - LEFT) / dx), math.floor((right - LEFT) / dx) + 1):
            for j in range(math.floor((TOP - top) / dy), math.floor((TOP - bottom) / dy) + 1):
                if 0 <= i * scale // 50000 < 100 and 0 <= j * scale // 50000 < len(ROWS):
                    wanted.add(name(LEFT + (i + 0.5) * dx, TOP - (j + 0.5) * dy, scale))
    here = [tiles[k] for k in sorted(wanted) if k in tiles]
    if not here:
        raise AgentMapError("the collection has no tile at this place")
    if len(here) > MOST:
        raise AgentMapError(f"this picture would need {len(here)} files, more than {MOST}")

    def load(url: str) -> Raster | None:
        try:
            return cog(url, w)
        except AgentMapError as e:
            return e

    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(load, here))
    parts = [r for r in got if isinstance(r, Raster)]
    if not parts:
        raise got[0]
    step = min(r.step_x for r in parts)
    x0, y1 = min(r.left for r in parts), max(r.top for r in parts)
    nx = round((max(r.left + r.rgb.shape[1] * r.step_x for r in parts) - x0) / step)
    ny = round((y1 - min(r.top - r.rgb.shape[0] * r.step_y for r in parts)) / step)
    rgb, valid = np.zeros((ny, nx, 3), np.uint8), np.zeros((ny, nx), bool)
    for r in parts:
        # Neighbours share one grid; a tile of another resolution is brought to it by its nearest pixels.
        c0, c1 = round((r.left - x0) / step), round((r.left + r.rgb.shape[1] * r.step_x - x0) / step)
        r0, r1 = round((y1 - r.top) / step), round((y1 - r.top + r.rgb.shape[0] * r.step_y) / step)
        c0, c1, r0, r1 = max(c0, 0), min(c1, nx), max(r0, 0), min(r1, ny)
        ci = np.clip(
            ((np.arange(c0, c1) + 0.5) * step + x0 - r.left) / r.step_x, 0, r.rgb.shape[1] - 1
        ).astype(int)
        ri = np.clip(
            (r.top - y1 + (np.arange(r0, r1) + 0.5) * step) / r.step_y, 0, r.rgb.shape[0] - 1
        ).astype(int)
        ok = r.valid[np.ix_(ri, ci)]
        rgb[r0:r1, c0:c1][ok] = r.rgb[np.ix_(ri, ci)][ok]
        valid[r0:r1, c0:c1] |= ok
    return Raster(rgb, valid, a.epsg, x0, y1, step, step)
