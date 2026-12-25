"""The coverage number, exactly as written down in docs/board/atlas/method.md.

python -m agentmap.atlas.coverage <atlas folder> <people folder>

The world is worked through in blocks of 16 x 16 squares that hold pictures. A block loads pictures and streets a
little beyond its edge and counts only the pieces of street whose centre lies inside, so that nothing is counted
twice and nothing is cut off. Writes coverage.parquet: metres of street per square, by tier.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from .index import Layer
from .layout import NO_TIME, SCALE, layers_in
from .streets import GRID, OFFSET, metres_per_degree, square_of

BLOCK = 16  # squares
COLUMNS = 360 * GRID
PIECE = 10.0  # metres of street judged at once
STEP = 5.0  # metres between the points by which a picture finds its street
NEAR = 15.0  # a picture belongs to the nearest street within this distance
ALONG = 15.0  # and covers this much of it in both directions
CLEAR, SHARP = 10.0, 30.0  # pixels per degree
MARGIN = 0.002  # degrees of latitude, more than any distance above needs
YEARS = 5
# What is counted, in metres per square. `any_*` is the naive rule: any picture within reach, whichever street.
MEASURES = ("street", "walk", "sharp", "photo", "walk_recent", "any_walk", "any_photo")


def pieces_of(lon: np.ndarray, lat: np.ndarray, start: np.ndarray, step: float):
    """Points in the middle of each `step` of each line, in metres of a local plane.

    Returns x, y, the line's number, the distance along it and the length that the point stands for.
    """
    edge = np.ones(len(lon), bool)
    edge[start[1:] - 1] = False
    of_point = np.repeat(np.arange(len(start) - 1), np.diff(start))
    long = np.zeros(len(lon))
    a = np.flatnonzero(edge)
    long[a + 1] = np.hypot(lon[a + 1] - lon[a], lat[a + 1] - lat[a])
    along = np.cumsum(long)
    begin = along[start[:-1]]
    total = along[start[1:] - 1] - begin
    n = np.maximum(np.round(total / step), 1).astype(np.int64)
    line = np.repeat(np.arange(len(n)), n)
    width = total / n
    s = (np.arange(len(line)) - np.repeat(np.cumsum(n) - n, n) + 0.5) * width[line]
    # Where along all lines laid end to end; find the edge that holds it.
    j = np.clip(np.searchsorted(along, begin[line] + s, side="right"), start[line] + 1, start[line + 1] - 1)
    share = np.divide(begin[line] + s - along[j - 1], long[j], out=np.zeros(len(j)), where=long[j] > 0)
    share = np.clip(share, 0, 1)
    assert (of_point[j] == line).all()
    x = lon[j - 1] + share * (lon[j] - lon[j - 1])
    y = lat[j - 1] + share * (lat[j] - lat[j - 1])
    return x, y, line, s, width[line]


def covered(piece_line, piece_s, picture_line, picture_s, along: float) -> np.ndarray:
    """For each piece (sorted by line, then s): is there a picture on its line within `along`?"""
    if not len(picture_line):
        return np.zeros(len(piece_line), bool)
    far = 1e7  # longer than any street, so that lines never touch in one number
    pictures = np.sort(picture_line * far + picture_s)
    at = piece_line * far + piece_s
    i = np.searchsorted(pictures, at - along)
    return (i < len(pictures)) & (pictures[np.minimum(i, len(pictures) - 1)] <= at + along)


def judge(pictures: dict[str, np.ndarray], streets, near: float = NEAR, along: float = ALONG):
    """Pieces of the streets with, for each, whether each tier covers it. Everything in metres of one plane.

    `pictures`: x, y and the masks walk, sharp, recent. `streets`: x, y, start of each line.
    """
    x, y, line, s, metres = pieces_of(*streets, PIECE)
    px, py, pline, ps, _ = pieces_of(*streets, STEP)
    out = {n: np.zeros(len(x), bool) for n in MEASURES[1:]}
    if len(pictures["x"]) and len(px):
        at = np.column_stack([pictures["x"], pictures["y"]])
        distance, nearest = cKDTree(np.column_stack([px, py])).query(at, distance_upper_bound=near)
        on = np.isfinite(distance)
        walk = pictures["walk"]
        for name, mask in (
            ("walk", walk),
            ("sharp", pictures["sharp"]),
            ("photo", np.ones(len(walk), bool)),
            ("walk_recent", walk & pictures["recent"]),
        ):
            k = nearest[on & mask]
            out[name] = covered(line, s, pline[k], ps[k], along)
        out["photo"] &= ~out["walk"]
        here = np.column_stack([x, y])
        for name, mask in (("any_walk", walk), ("any_photo", ~walk)):
            if mask.any():
                out[name] = np.isfinite(cKDTree(at[mask]).query(here, distance_upper_bound=near)[0])
        out["any_photo"] &= ~out["any_walk"]
    return x, y, metres, out


class Streets:
    def __init__(self, layer: Path):
        self.layer = layer
        t = pq.read_table(layer / "leaves.parquet")
        self.leaves = {n: t[n].to_numpy() for n in t.column_names}
        self.files: dict[int, pq.ParquetFile] = {}

    def box(self, west: float, south: float, east: float, north: float):
        """Longitudes, latitudes and starts of all lines that touch the box."""
        w, s, e, n = (round(v * SCALE) for v in (west, south, east, north))
        b = self.leaves
        hit = (b["west"] <= e) & (b["east"] >= w) & (b["south"] <= n) & (b["north"] >= s)
        xs, ys, counts = [], [], []
        for i in np.flatnonzero(hit).tolist():
            f = int(b["file"][i])
            if f not in self.files:
                self.files[f] = pq.ParquetFile(self.layer / "data" / f"{f:04d}.parquet")
            t = self.files[f].read_row_group(int(b["group"][i]), columns=["lon", "lat"], use_threads=False)
            lon, lat = t["lon"].combine_chunks(), t["lat"].combine_chunks()
            start = lon.offsets.to_numpy().astype(np.int64)
            x, y = lon.values.to_numpy(), lat.values.to_numpy()
            if len(start) < 2:
                continue
            a = start[:-1]
            touch = np.maximum.reduceat(x, a) >= w
            touch &= np.minimum.reduceat(x, a) <= e
            touch &= np.maximum.reduceat(y, a) >= s
            touch &= np.minimum.reduceat(y, a) <= n
            if touch.any():
                keep = np.repeat(touch, np.diff(start))
                xs.append(x[keep])
                ys.append(y[keep])
                counts.append(np.diff(start)[touch])
        if not xs:
            return np.empty(0), np.empty(0), np.zeros(1, np.int64)
        start = np.concatenate([[0], np.cumsum(np.concatenate(counts))])
        return np.concatenate(xs) / SCALE, np.concatenate(ys) / SCALE, start


_world: tuple[list[Layer], Streets, float, float] | None = None


def _start(layers: list[str], streets: str, near: float, along: float) -> None:
    global _world
    _world = [Layer(p) for p in layers], Streets(Path(streets)), near, along


def edges(row: int, column: int, rows: int = 1, columns: int = 1) -> tuple[float, float, float, float]:
    """West, south, east, north of some squares."""
    return (
        (column + OFFSET) / GRID - 180,
        90 - (row + rows + OFFSET) / GRID,
        (column + columns + OFFSET) / GRID - 180,
        90 - (row + OFFSET) / GRID,
    )


def block(job: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Squares of one block and metres in them, one column per measure."""
    layers, streets, near, along = _world
    row, column = job[0] * BLOCK, job[1] * BLOCK
    west, south, east, north = edges(row, column, BLOCK, BLOCK)
    middle = (south + north) / 2
    wide = MARGIN / np.cos(np.radians(min(abs(middle) + 0.2, 89)))
    lon, lat, start = streets.box(west - wide, south - MARGIN, east + wide, north + MARGIN)
    if not len(lon):
        return np.empty(0, np.int64), np.empty((0, len(MEASURES)))
    ex, ny = metres_per_degree(np.array(middle))
    parts = []
    recent = (datetime.now(UTC).timestamp() - YEARS * 31_557_600) * 1000
    for layer in layers:
        raw = layer.box(west - wide, south - MARGIN, east + wide, north + MARGIN)
        if raw is None:
            continue
        pano, detail = layer.by_kind["pano"], layer.by_kind["px_per_degree"]
        # A source that states no sizes: the smallest width found in a random sample of its panoramas.
        least = layer.manifest.get("sampled_panorama_width", {}).get("least")
        if least:
            detail = np.where(pano & np.isnan(detail), least / 360, detail)
        pano, detail = pano[raw["kind"]], detail[raw["kind"]]
        with np.errstate(invalid="ignore"):
            walk = pano & (detail >= CLEAR)
            sharp = pano & (detail >= SHARP)
        parts.append(
            {
                "x": (raw["lon"] / SCALE - west) * ex,
                "y": (raw["lat"] / SCALE - middle) * ny,
                "walk": walk,
                "sharp": sharp,
                "recent": (raw["t"] >= recent) & (raw["t"] != NO_TIME),
            }
        )
    if not parts:
        return np.empty(0, np.int64), np.empty((0, len(MEASURES)))
    pictures = {n: np.concatenate([p[n] for p in parts]) for n in parts[0]}
    x, y, metres, tiers = judge(pictures, ((lon - west) * ex, (lat - middle) * ny, start), near, along)
    lon, lat = x / ex + west, y / ny + middle
    square = square_of(lon, lat)
    r, c = square // COLUMNS, square % COLUMNS
    inside = (r >= row) & (r < row + BLOCK) & (c >= column) & (c < column + BLOCK)
    squares, back = np.unique(square[inside], return_inverse=True)
    metres = metres[inside]
    out = [np.bincount(back, metres)]
    out += [np.bincount(back, metres * tiers[n][inside], len(squares)) for n in MEASURES[1:]]
    return squares, np.column_stack(out) if len(squares) else np.empty((0, len(MEASURES)))


def squares_with_pictures(layers: list[Layer]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every square that has a picture, with the number of pictures and of panoramas."""
    squares, pictures, panoramas = [], [], []
    for layer in layers:
        for i, f in enumerate(layer.manifest["files"]):
            t = pq.read_table(
                f"{layer.root}/data/{layer.manifest['files'][i]['name']}", columns=["lon", "lat", "kind"]
            )
            assert len(t) == f["rows"]
            q = square_of(t["lon"].to_numpy() / SCALE, t["lat"].to_numpy() / SCALE)
            u, back, n = np.unique(q, return_inverse=True, return_counts=True)
            squares.append(u)
            pictures.append(n)
            panoramas.append(np.bincount(back, layer.by_kind["pano"][t["kind"].to_numpy()]))
    u, back = np.unique(np.concatenate(squares), return_inverse=True)
    return u, np.bincount(back, np.concatenate(pictures)), np.bincount(back, np.concatenate(panoramas))


def measure(
    atlas: Path,
    workers: int = 4,
    near: float = NEAR,
    along: float = ALONG,
    part: float = 1.0,
    layers: list[str] | None = None,
) -> pa.Table:
    """Metres per square and tier, for all squares with streets in blocks with pictures. `part` samples blocks,
    `layers` names the sources to use."""
    have = {p.name: str(p) for p in layers_in(atlas)}
    folders = [have[n] for n in layers or have]
    square, count, panoramas = squares_with_pictures([Layer(p) for p in folders])
    blocks = np.unique(np.column_stack([square // COLUMNS // BLOCK, square % COLUMNS // BLOCK]), axis=0)
    if part < 1:
        blocks = blocks[np.random.default_rng(1).random(len(blocks)) < part]
    began = time.time()
    done = []
    with mp.get_context("spawn").Pool(
        workers, _start, (folders, str(atlas / "streets"), near, along)
    ) as pool:
        for i, d in enumerate(pool.imap(block, blocks.tolist(), chunksize=16), 1):
            done.append(d)
            if i % 2000 == 0 or i == len(blocks):
                print(f"{i}/{len(blocks)} blocks, {time.time() - began:.0f} s", flush=True)
    squares = np.concatenate([d[0] for d in done])
    metres = np.concatenate([d[1] for d in done])
    t = {"square": squares} | {n: metres[:, i].astype(np.float32) for i, n in enumerate(MEASURES)}
    i = np.clip(np.searchsorted(square, squares), 0, len(square) - 1)
    there = square[i] == squares
    t["pictures"] = np.where(there, count[i], 0).astype(np.int64)
    t["panoramas"] = np.where(there, panoramas[i], 0).astype(np.int64)
    return pa.table(t).sort_by("square")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("atlas", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--near", type=float, default=NEAR)
    p.add_argument("--along", type=float, default=ALONG)
    p.add_argument("--part", type=float, default=1.0)
    p.add_argument("--layers", nargs="+", help="only these sources")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    t = measure(a.atlas, a.workers, a.near, a.along, a.part, a.layers)
    pq.write_table(t, a.out or a.atlas / "coverage.parquet", compression="zstd")
    total = {n: float(np.sum(t[n].to_numpy().astype(float))) / 1000 for n in MEASURES}
    print({n: f"{v:,.0f} km" for n, v in total.items()})


if __name__ == "__main__":
    main()
