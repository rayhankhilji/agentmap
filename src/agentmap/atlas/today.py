"""What the average home gets today, from above and from the street, as written down in docs/board/atlas/today.md.

python -m agentmap.atlas.today <atlas folder> <people folder> <out.json> [map.png]

Reads only what lies here: Overhead's catalogue, Ground's sources, and near100.parquet, made by
`python -m agentmap.atlas.coverage <atlas folder> --near 100 --out <atlas folder>/near100.parquet`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from agentmap.overhead import cities, dynamic, sources

from .left_out import LEFT_OUT, country_of_square
from .report import PLAIN
from .streets import GRID, OFFSET

COLUMNS, ROWS = 360 * GRID, 180 * GRID
Areas = list[tuple[dict, bool]]  # polygons, and whether each is only claimed

# Sources whose own notes in the catalogue say that places inside the area are empty or far coarser.
CLAIMED = {
    "sz-municipalities": "inside the outline many places are empty",
    "gb-nir-coast": "a strip of 200 m, drawn some kilometres wide",
    "tz-zanzibar-zmi": "southern Unguja has gaps",
    "nc-fond-imagerie": "aerial over some towns, elsewhere satellite down to 10 m",
    "jp-plateau-lod2-textured": "246 municipalities, and not every building in them",
}
# The finest pixel holds for towns only: a claim at 30 cm, covered at 1 m.
FINEST_IN_TOWNS = {
    "au-nsw-imagery": "7 to 10 cm in towns, 50 cm in the country",
    "au-qld-ortho": "10 cm in towns, 20 to 50 cm in the country",
}
# Ground's sources of measured heights: area codes, claimed or not, why.
HEIGHTS = (
    ("France", ["FR"], (-5.3, 41.2, 9.7, 51.2), False, "BD TOPO: heights for most buildings of the mainland"),
    ("Netherlands", ["NL"], None, False, "AHN: every square kilometre"),
    ("Switzerland, Liechtenstein", ["CH", "LI"], None, False, "swissSURFACE3D"),
    (
        "Flanders, Brussels",
        ["BE-VWV", "BE-VOV", "BE-VAN", "BE-VLI", "BE-VBR", "BE-BRU"],
        None,
        False,
        "DHMV II",
    ),
    ("Norway", ["NO"], None, False, "the national height model"),
    ("United States", ["US"], None, True, "laser by project; the list of projects is not in the repository"),
    ("Canada", ["CA"], None, True, "a mosaic of projects; which places have one is not in the repository"),
    ("England", ["GB"], (-6.45, 49.85, 1.8, 55.85), True, "only a bounding box is known here"),
    ("New Zealand", ["NZ"], None, True, "surveyed region by region; only a bounding box is known here"),
    ("Japan", ["JP"], None, True, "PLATEAU: some 300 municipalities, no outline here"),
)
MEASURES = (
    "aerial_30cm",
    "aerial_1m",
    "aerial_1m_commercial",
    "heights",
    "model_textured",
    "model_plain",
)


def four_corners(polygon: list) -> bool:
    return len(polygon[0]) <= 5


def split(area: list[str] | dict, claimed: bool) -> Areas:
    drawn = isinstance(area, dict)
    return [
        ({"type": "Polygon", "coordinates": p}, claimed or (drawn and four_corners(p)))
        for p in sources.polygons(area)
    ]


def areas() -> dict[str, Areas]:
    out: dict[str, Areas] = {m: [] for m in MEASURES}
    for s in sources.catalog():
        if s.bands == "relief" or s.gsd_m > 1:
            continue
        parts = split(s.area, s.id in CLAIMED)
        out["aerial_1m"] += parts
        if s.license.commercial is not False:
            out["aerial_1m_commercial"] += parts
        if s.gsd_m <= 0.3:
            out["aerial_30cm"] += [(p, c or s.id in FINEST_IN_TOWNS) for p, c in parts]
    for c in cities.catalog():
        if c.block_access and c.kind != "points":
            out["model_textured" if c.textured else "model_plain"] += split(c.area, c.id in CLAIMED)
    for _, codes, box, claimed, _ in HEIGHTS:
        for p, _ in split(codes, claimed):
            if box is not None:
                x, y = np.asarray(p["coordinates"][0], float)[:, :2].mean(0)
                if not (box[0] <= x <= box[2] and box[1] <= y <= box[3]):
                    continue
            out["heights"].append((p, claimed))
    return out


def burn(shapes: list[dict], square: np.ndarray) -> np.ndarray:
    """Which squares have their centre in one of the polygons."""
    from rasterio import Affine
    from rasterio.features import rasterize

    if not shapes:
        return np.zeros(len(square), bool)
    to = Affine(1 / GRID, 0, OFFSET / GRID - 180, 0, -1 / GRID, 90 - OFFSET / GRID)
    grid = np.zeros((ROWS, COLUMNS), np.uint8)
    rasterize(((g, 1) for g in shapes), out=grid, transform=to)
    return grid.ravel()[square].astype(bool)


def ground_of_tiles(square: np.ndarray) -> np.ndarray:
    """Share of each square that Satellogic's tiles cover, by pieces of 96 m, each counted once."""
    from pyproj import Transformer

    from agentmap.overhead.dynamic import TILE, _earthview

    from .streets import square_of

    piece, n = 96, TILE // 96
    area = np.zeros(len(square))
    for zone, corners in _earthview().items():
        x = (
            np.floor(corners[:, 0] / piece + 0.5).astype(np.int64)[:, None, None]
            + np.arange(n)[None, :, None]
        )
        y = (
            np.floor(corners[:, 1] / piece - 0.5).astype(np.int64)[:, None, None]
            - np.arange(n)[None, None, :]
        )
        x, y = np.broadcast_arrays(x, y)
        both = np.unique(x.ravel() * 10_000_000 + y.ravel() + 5_000_000)
        x, y = both // 10_000_000, both % 10_000_000 - 5_000_000
        lon, lat = Transformer.from_crs(epsg_of(zone), 4326, always_xy=True).transform(
            (x + 0.5) * piece, (y + 0.5) * piece
        )
        q, count = np.unique(square_of(lon, lat), return_counts=True)
        i = np.clip(np.searchsorted(square, q), 0, len(square) - 1)
        there = square[i] == q
        area[i[there]] += count[there] * piece**2
    lat = np.radians(90 - (square // COLUMNS + 0.5 + OFFSET) / GRID)
    return np.minimum(area / ((111_195 / GRID) ** 2 * np.cos(lat)), 1)


def ground_of_outlines(shapes: list[dict], square: np.ndarray, fine: int = 8) -> np.ndarray:
    """Share of each square inside any of many small outlines, by `fine` x `fine` points in it."""
    from collections import defaultdict

    from rasterio import Affine
    from rasterio.features import rasterize

    size = 600  # squares, 5 degrees
    blocks = defaultdict(list)
    for g in shapes:
        lon, lat = np.asarray(g["coordinates"][0], float)[:, :2].T
        x = np.floor(((lon.min(), lon.max()) + np.float64(180)) * GRID - OFFSET).astype(int)
        y = np.floor((90 - np.array([lat.max(), lat.min()])) * GRID - OFFSET).astype(int)
        for row in range(max(y[0], 0) // size, min(y[1], ROWS - 1) // size + 1):
            for column in range(max(x[0], 0) // size, min(x[1], COLUMNS - 1) // size + 1):
                blocks[row, column].append(g)
    grid = np.zeros((ROWS, COLUMNS), np.float32)
    step = 1 / GRID / fine
    for (row, column), mine in blocks.items():
        north, west = 90 - (row * size + OFFSET) / GRID, (column * size + OFFSET) / GRID - 180
        dots = np.zeros((size * fine, size * fine), np.uint8)
        rasterize(((g, 1) for g in mine), out=dots, transform=Affine(step, 0, west, 0, -step, north))
        share = dots.reshape(size, fine, size, fine).mean((1, 3), dtype=np.float32)
        part = grid[row * size : (row + 1) * size, column * size : (column + 1) * size]
        part[:] = share[: part.shape[0], : part.shape[1]]
    return grid.ravel()[square]


def epsg_of(zone: str) -> int:
    if zone.isdigit():
        return int(zone)
    return (32600 if zone[-1].upper() == "N" else 32700) + int(zone[:-1])


def regions(people: Path, codes: list[str]) -> list[str]:
    """The United Nations' region of each country, the Americas in two."""
    known = {}
    parts = [f["properties"] for f in json.loads((people / "raw" / "ne.geojson").read_text())["features"]]
    # Where most of its people live speaks for the country: France is not in South America for French Guiana.
    for p in sorted(parts, key=lambda p: -(p["POP_EST"] or 0)):
        region = p["REGION_UN"]
        if region == "Americas":
            region = p["SUBREGION"] if p["SUBREGION"] == "Northern America" else "Latin America"
        for k in ("ADM0_A3", "SU_A3", "ISO_A3_EH"):
            known.setdefault(p[k], region)
    known |= {"XKX": "Europe", "PSE": "Asia", "ESH": "Africa", "SSD": "Africa"}
    return [known.get(c, "other") for c in codes]


class Homes:
    """Every populated square, and what there is of it: a share from 0 to 1 for each measure, covered and claimed."""

    def __init__(self, atlas: Path, people: Path):
        t = pq.read_table(people / "cells.parquet", columns=["key", "population", "country", "city_id"])
        t = t.combine_chunks()
        order = np.argsort(t["key"].to_numpy())
        self.square = t["key"].to_numpy()[order]
        self.people = t["population"].to_numpy()[order]
        country = t["country"].chunk(0)
        self.codes = country.dictionary.to_pylist()
        self.country = country.indices.to_numpy(zero_copy_only=False)[order]
        self.city = t["city_id"].fill_null(-1).to_numpy()[order]
        self.shown = country_of_square(self.square) < 0
        self.sure: dict[str, np.ndarray] = {}
        self.claim: dict[str, np.ndarray] = {}
        for name, parts in areas().items():
            sure = burn([p for p, claimed in parts if not claimed], self.square)
            self.sure[name] = sure.astype(np.float32)
            self.claim[name] = (burn([p for p, claimed in parts if claimed], self.square) & ~sure).astype(
                np.float32
            )
        tiles = ground_of_tiles(self.square).astype(np.float32)
        for name in ("aerial_1m", "aerial_1m_commercial"):
            self.sure[name] = np.maximum(self.sure[name], tiles)
        # Single pictures of drones and satellites: claims, and in a row of their own to show what they add.
        singles = dynamic.outlines()
        for name, finest, commercial in (
            ("aerial_30cm", 0.3, False),
            ("aerial_1m", 1, False),
            ("aerial_1m_commercial", 1, True),
        ):
            share = ground_of_outlines(
                [
                    o["geometry"]
                    for o in singles
                    if o["gsd_m"] <= finest and (o["commercial"] or not commercial)
                ],
                self.square,
            )
            self.claim[name] = np.maximum(self.claim[name], share)
            self.sure[f"single_{name}"], self.claim[f"single_{name}"] = np.zeros_like(share), share
        for name in ("aerial_30cm", "aerial_1m", "aerial_1m_commercial"):
            self.claim[name] = np.maximum(self.claim[name] - self.sure[name], 0)
        near = pq.read_table(atlas / "near100.parquet")
        street = near["street"].to_numpy().astype(float)
        i = np.clip(np.searchsorted(self.square, near["square"].to_numpy()), 0, len(self.square) - 1)
        there = self.square[i] == near["square"].to_numpy()
        for name, metres in (
            ("street_100m", near["any_walk"].to_numpy() + near["any_photo"].to_numpy()),
            ("street_100m_360", near["any_walk"].to_numpy()),
        ):
            share = np.divide(metres, street, out=np.zeros(len(street)), where=street > 0)
            self.sure[name] = np.zeros(len(self.square), np.float32)
            self.sure[name][i[there]] = np.minimum(share[there], 1)
            self.claim[name] = np.zeros(len(self.square), np.float32)
        some = ("aerial_1m", "heights", "model_textured", "model_plain", "street_100m")
        best = np.maximum.reduce([self.sure[n] for n in some])
        hoped = np.maximum.reduce([self.sure[n] + self.claim[n] for n in some])
        self.sure["only_10m"] = 1 - hoped  # nothing even if every claim holds
        self.claim["only_10m"] = hoped - best  # nothing unless a claim holds
        self.sure["only_10m_picture"] = 1 - np.minimum(self.sure["aerial_1m"] + self.claim["aerial_1m"], 1)
        self.claim["only_10m_picture"] = self.claim["aerial_1m"]

    def average(self, group: np.ndarray, size: int, keep: np.ndarray | None = None) -> dict:
        ok = group >= 0 if keep is None else (group >= 0) & keep
        g, p = group[ok], self.people[ok]
        people = np.bincount(g, p, size)
        out = {"people": people}
        for kind, table in (("covered", self.sure), ("claimed", self.claim)):
            for name, share in table.items():
                total = np.bincount(g, p * share[ok], size)
                out[f"{name}.{kind}"] = np.divide(total, people, out=np.zeros(size), where=people > 0)
        return out


def rows(table: dict, label) -> list[dict]:
    return [
        label(i) | {n: float(v[i]) for n, v in table.items()}
        for i in np.flatnonzero(table["people"] > 0).tolist()
    ]


def report(h: Homes, people: Path) -> dict:
    zero = np.zeros(len(h.square), np.int64)
    names = sorted(set(regions(people, h.codes)))
    region = np.array([names.index(r) for r in regions(people, h.codes)])[h.country]
    t = pq.read_table(people / "countries.parquet").to_pydict()
    plain = dict(zip(t["iso3"], t["name"], strict=True)) | PLAIN
    city = {c["city_id"]: c for c in pq.read_table(people / "cities.parquet").to_pylist()}
    by_city = rows(
        h.average(h.city, max(city) + 1),
        lambda i: {"id": i, "name": city[i]["name"], "country": city[i]["country"]},
    )
    for c in by_city:
        c["nothing"] = c["people"] * (c["only_10m.covered"] + c["only_10m.claimed"])
        c["shown"] = c["country"] not in LEFT_OUT
    return {
        "sources": len(sources.catalog()),
        "world": rows(h.average(zero, 1), lambda i: {"name": "World"})[0],
        "shown": rows(h.average(zero, 1, h.shown), lambda i: {"name": "Countries shown"})[0],
        "regions": rows(h.average(region, len(names)), lambda i: {"name": names[i]}),
        "countries": rows(
            h.average(h.country, len(h.codes)),
            lambda i: {"iso3": h.codes[i], "name": plain.get(h.codes[i], h.codes[i])},
        ),
        "cities": sorted(by_city, key=lambda c: -c["nothing"]),
    }


def main() -> None:
    atlas, people, out = map(Path, sys.argv[1:4])
    h = Homes(atlas, people)
    r = report(h, people)
    out.write_text(json.dumps(r, indent=1, ensure_ascii=False))
    print(table(r))
    if len(sys.argv) > 4:
        from .worldmap import today

        today(h, people / "raw" / "ne.geojson", r, Path(sys.argv[4]))


def table(r: dict) -> str:
    """Covered + claimed, in per cent of the people, as Markdown."""
    lines = ["| share of people | " + " | ".join(x["name"] for x in (r["world"], *r["regions"])) + " |"]
    lines.append("|---|" + "---|" * (1 + len(r["regions"])))
    for name in (n.partition(".")[0] for n in r["world"] if n.endswith(".covered")):
        cells = [
            f"{100 * x[name + '.covered']:.1f} + {100 * x[name + '.claimed']:.1f}"
            for x in (r["world"], *r["regions"])
        ]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
