"""Countries left out until a legal question is answered: nothing taken there is indexed, harvested or published.

Leaving a country out: add a line to LEFT_OUT, then `python -m agentmap.atlas.left_out <people folder>` once.
Letting one back in: delete its line. The harvester sees either change and brings its layers in line.
A country that is not listed has not been read about. It is not cleared.

left_out.parquet holds the 30 arc-second squares of the listed countries as runs along the rows. In doubt a square is
left out: every square that touches the country, those up to 3 squares off its coast that belong to nobody else, and
those whose people the coverage number counts to it.
Borders: geoBoundaries CGAZ (CC BY 4.0) and Natural Earth (public domain).
"""

from __future__ import annotations

import sys
from functools import cache
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from agentmap.core import AgentMapError

FILE = Path(__file__).with_name("left_out.parquet")
OPEN, CARE, UNREAD = "legal question open", "out of care for the people there", "rules not read"
LEFT_OUT = {
    # ISO 3166-1 alpha-3: (name, since, reason, what was read on 25 December 2026 and where)
    # These are readings by people who are no lawyers. None settles whether a rule reaches an open tool abroad.
    "ARE": (
        "United Arab Emirates",
        "2026-12-25",
        OPEN,
        "collecting geographic information by photography for publication needs approval (Federal Decree-Law 5 of 2019, "
        "art. 14): https://fgic.gov.ae/media/About/FederalDecree_LawNo_5_Ar.pdf",
    ),
    "CHN": (
        "mainland China",
        "2026-12-25",
        OPEN,
        "foreigners need approval and a Chinese partner to survey (Surveying Law, art. 8); a notice of 2024 counts street "
        "scenes with coordinates taken by connected cars as surveying: https://www.secrss.com/articles/68610 (a copy)",
    ),
    "RUS": (
        "Russia",
        "2026-12-25",
        OPEN,
        "geodetic and cartographic work needs a licence (Law 431-FZ, art. 21); whether street photography counts is not "
        "said: https://rulaws.ru/laws/Federalnyy-zakon-ot-30.12.2015-N-431-FZ/ (a copy)",
    ),
    "IND": (
        "India",
        "2026-12-25",
        OPEN,
        "street-view surveys only by Indian entities (guidelines of 2021): "
        "https://www.scconline.com/blog/post/2021/03/04/india-geospatial-data-guidelines-2021/ (legal news)",
    ),
    "SAU": (
        "Saudi Arabia",
        "2026-12-25",
        OPEN,
        "panoramic imaging needs a permit, outputs stay in the Kingdom (terms of June 2021, art. 23 and 27): "
        "https://www.geosa.gov.sa/ar/controlAndcompliance/guidelines/permits-panoramic-tnc.pdf",
    ),
    "PAK": (
        "Pakistan",
        "2026-12-25",
        OPEN,
        "nobody may collect geospatial data without registration (Surveying and Mapping Act 2014, s. 11): "
        "https://www.nasirlawsite.com/laws/sama.htm (a copy)",
    ),
    "EGY": (
        "Egypt",
        "2026-12-25",
        OPEN,
        "no pictures of citizens without written consent, none that may harm the country: "
        "https://www.egypttoday.com/Article/4/117765/Locals-foreigners-now-able-to-take-pictures-outdoors-without-permits "
        "(press only)",
    ),
    "KOR": (
        "South Korea",
        "2026-12-25",
        OPEN,
        "survey data may not leave the country without permission; nothing found on private street pictures, the weakest "
        "entry: https://en.wikipedia.org/wiki/Restrictions_on_geographic_data_in_South_Korea",
    ),
    "UKR": ("Ukraine", "2026-12-25", CARE, "no rule read; because of the war"),
    "PRK": ("North Korea", "2026-12-25", UNREAD, ""),
    "IRN": ("Iran", "2026-12-25", UNREAD, ""),
}
KEPT = ("HKG", "MAC", "TWN")  # drawn as part of a listed country in some sources, and not left out
OFF_COAST = 3  # squares
BAND = 1200  # rows of squares worked on at a time


@cache
def _runs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """First square, last square and number in LEFT_OUT of every run, sorted, runs of today's list only."""
    t = pq.read_table(FILE)
    known = t["country"].unique().to_pylist()
    if missing := [c for c in LEFT_OUT if c not in known]:
        raise AgentMapError(f"left_out.parquet has no squares of {missing}: see the head of left_out.py")
    names = list(LEFT_OUT)
    country = np.array([names.index(c) if c in LEFT_OUT else -1 for c in t["country"].to_pylist()])
    keep = country >= 0
    return t["first"].to_numpy()[keep], t["last"].to_numpy()[keep], country[keep]


def country_of(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Number in LEFT_OUT of the country each point (degrees) is in, or -1."""
    from .streets import square_of

    return country_of_square(square_of(np.asarray(lon, float), np.asarray(lat, float)))


def country_of_square(square: np.ndarray) -> np.ndarray:
    first, last, country = _runs()
    i = np.searchsorted(first, square, side="right") - 1
    there = (i >= 0) & (square <= last[np.maximum(i, 0)])
    return np.where(there, country[np.maximum(i, 0)], -1)


def make(people: Path) -> pa.Table:
    """The squares of the listed countries, from the borders that `people.py` downloads."""
    import json

    import shapely
    from rasterio import Affine
    from rasterio.features import rasterize
    from scipy.ndimage import maximum_filter

    from .people import DISPUTED, _gpkg_rows
    from .streets import GRID, OFFSET

    raw = people / "raw"
    rows, columns, step = 180 * GRID, 360 * GRID, 1 / GRID
    t = Affine(step, 0, -180 + OFFSET * step, 0, -step, 90 - OFFSET * step)
    ours, others = [], []
    for g, code, kind, _ in _gpkg_rows(
        raw / "cgaz.gpkg", "globalADM0", ["shapeGroup", "shapeType", "shapeName"]
    ):
        code = DISPUTED[code] if kind == "DISP" else code
        (ours if code in LEFT_OUT else others).append((g, code))
    kept, rest = [], []
    for f in json.loads((raw / "ne.geojson").read_text(encoding="utf-8"))["features"]:
        p, g = f["properties"], shapely.geometry.shape(f["geometry"])
        if p["ISO_A3_EH"] in KEPT:
            kept.append(g)
        elif p["ADM0_A3"] in LEFT_OUT:
            rest.append(g)
    names = list(LEFT_OUT)
    parts = [(p, names.index(code) + 1) for g, code in ours for p in shapely.get_parts(g)]
    foreign = [(p, 1) for g, _ in others for p in shapely.get_parts(g)]

    def burn(shapes: list, top: int, bottom: int, **how) -> np.ndarray:
        """Rows top to bottom of the world with the shapes in them."""
        south, north = t.f + bottom * t.e, t.f + top * t.e
        here = [x for x in shapes if x[0].bounds[1] < north and x[0].bounds[3] > south]
        if not here:
            return np.zeros((bottom - top, columns), np.uint8)
        shape = (bottom - top, columns)
        return rasterize(here, shape, transform=t * Affine.translation(0, top), dtype="uint8", **how)

    cells = pq.read_table(people / "cells.parquet", columns=["key", "country"]).combine_chunks()
    theirs = cells["country"].combine_chunks()
    theirs = theirs.chunk(0) if isinstance(theirs, pa.ChunkedArray) else theirs
    number = np.array([names.index(c) + 1 if c in LEFT_OUT else 0 for c in theirs.dictionary.to_pylist()])
    number = number[theirs.indices.to_numpy(zero_copy_only=False)]
    home, number = cells["key"].to_numpy()[number > 0], number[number > 0]
    free = _nearer_to_kept(kept, rest, t) @ np.array([columns, 1])
    found = []
    for r in range(0, rows, BAND):
        top, bottom = max(0, r - OFF_COAST), min(rows, r + BAND + OFF_COAST)
        grid = burn(parts, top, bottom, all_touched=True)
        if not grid.any():
            continue
        near = maximum_filter(grid, 2 * OFF_COAST + 1, mode=("constant", "wrap"))
        grid = np.where((grid == 0) & (burn(foreign, top, bottom) == 0), near, grid)
        flat = grid[r - top : r - top + BAND].ravel()
        start = r * columns
        here = free[(free >= start) & (free < start + len(flat))] - start
        flat[here] = 0
        lived_in = (home >= start) & (home < start + len(flat))
        flat[home[lived_in] - start] = number[lived_in]
        edge = np.flatnonzero(np.diff(flat, prepend=0, append=0))
        # Between two edges the value is constant. A run may go on into the next row.
        value = flat[edge[:-1]]
        on = value > 0
        found.append((edge[:-1][on] + start, edge[1:][on] - 1 + start, value[on] - 1))
    first, last, value = (np.concatenate(x) for x in zip(*found, strict=True))
    country = pa.DictionaryArray.from_arrays(value.astype(np.int32), names)
    return pa.table({"first": first.astype(np.int64), "last": last.astype(np.int64), "country": country})


def _nearer_to_kept(kept: list, rest: list, t) -> np.ndarray:
    """Row and column of the squares around kept territories that are nearer to them than to listed land."""
    import shapely

    out = []
    for g in kept:
        w, s, e, n = g.bounds
        c = np.arange(int((w - 0.05 - t.c) / t.a), int((e + 0.05 - t.c) / t.a) + 1)
        r = np.arange(int((n + 0.05 - t.f) / t.e), int((s - 0.05 - t.f) / t.e) + 1)
        c, r = (x.ravel() for x in np.meshgrid(c, r))
        at = shapely.points(t.c + (c + 0.5) * t.a, t.f + (r + 0.5) * t.e)
        own = shapely.distance(at, g)
        c, r, at, own = (x[own < 0.05] for x in (c, r, at, own))
        box = shapely.box(w - 0.5, s - 0.5, e + 0.5, n + 0.5)
        land = shapely.union_all([shapely.intersection(x, box) for x in rest if x.intersects(box)])
        other = np.full(len(at), np.inf) if land.is_empty else shapely.distance(at, land)
        out.append(np.column_stack([r, c])[own < other])
    return np.concatenate(out)


if __name__ == "__main__":
    table = make(Path(sys.argv[1]))
    pq.write_table(
        table,
        FILE,
        compression="zstd",
        use_dictionary=["country"],
        column_encoding={"first": "DELTA_BINARY_PACKED", "last": "DELTA_BINARY_PACKED"},
    )
    print(f"{len(table):,} runs, {FILE.stat().st_size:,} bytes")
