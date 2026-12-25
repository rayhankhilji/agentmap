"""Every street on Earth, from Overture Maps, as a layer like the pictures: the denominator of the coverage number.

python -m agentmap.atlas.streets <folder> [--workers 4]

Reads only geometry and class of the 73 GB release from its public bucket. Gives
    streets/data/*.parquet + leaves.parquet   the streets one can walk (WALK), as lists of 1e-7 degrees
    streets/lengths.parquet                   metres of every class in every 30 arc-second square

Overture transportation: ODbL 1.0, (c) OpenStreetMap contributors, Overture Maps Foundation.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import re
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from agentmap.core import AgentMapError
from agentmap.core import http as web

from .layout import SCALE, cut, key_of
from .remote import RemoteFile

BUCKET = "https://overturemaps-us-west-2.s3.us-west-2.amazonaws.com/"
WALK = (
    "trunk",
    "primary",
    "secondary",
    "tertiary",
    "unclassified",
    "residential",
    "living_street",
    "pedestrian",
)
OTHER = ("motorway", "service", "track", "footway", "path", "steps", "cycleway", "bridleway", "unknown")
CLASSES = WALK + OTHER
GRID = 120  # squares per degree
OFFSET = 0.05  # of a square
ROWS_AT_ONCE = 6  # row groups per request
FILE_STREETS = 1_500_000
LEAF_STREETS = 8_192


def square_of(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Number of the 30 arc-second square: rows from the north pole, columns from 180 degrees west.

    The squares are those of the population raster, which lie OFFSET south and east of whole degrees.
    """
    column = np.floor((lon + 180) * GRID - OFFSET).astype(np.int64) % (360 * GRID)
    row = np.clip(np.floor((90 - lat) * GRID - OFFSET).astype(np.int64), 0, 180 * GRID - 1)
    return row * (360 * GRID) + column


def metres_per_degree(lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """East and north, on the WGS84 ellipsoid."""
    p = np.radians(lat)
    east = 111_412.84 * np.cos(p) - 93.5 * np.cos(3 * p) + 0.118 * np.cos(5 * p)
    return east, 111_132.92 - 559.82 * np.cos(2 * p) + 1.175 * np.cos(4 * p)


def lengths(
    lon: np.ndarray, lat: np.ndarray, start: np.ndarray, code: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Metres per (square, class), as square * 32 + class and metres. Long edges are cut into parts of 50 m."""
    edge = np.ones(len(lon), bool)
    edge[start[1:] - 1] = False
    a = np.flatnonzero(edge)
    of = np.repeat(np.arange(len(start) - 1), np.diff(start))[a]
    dlon, dlat = lon[a + 1] - lon[a], lat[a + 1] - lat[a]
    east, north = metres_per_degree((lat[a] + lat[a + 1]) / 2)
    long = np.hypot(dlon * east, dlat * north)
    parts = np.maximum(np.ceil(long / 50), 1).astype(np.int64)
    i = np.repeat(np.arange(len(a)), parts)
    share = (np.arange(len(i)) - np.repeat(np.cumsum(parts) - parts, parts) + 0.5) / parts[i]
    where = square_of(lon[a][i] + share * dlon[i], lat[a][i] + share * dlat[i]) * 32 + code[of][i]
    key, back = np.unique(where, return_inverse=True)
    return key, np.bincount(back, (long / parts)[i])


def files_of(release: str | None = None) -> tuple[str, list[str]]:
    with web.client() as c:
        if release is None:
            text = c.get(BUCKET, params={"list-type": "2", "prefix": "release/", "delimiter": "/"}).text
            release = max(re.findall(r"<Prefix>release/([^<]+)/</Prefix>", text))
        prefix = f"release/{release}/theme=transportation/type=segment/"
        text = c.get(BUCKET, params={"list-type": "2", "prefix": prefix}).text
    if "<IsTruncated>true" in text:
        raise AgentMapError("the list of Overture files is longer than one page")
    return release, [BUCKET + k for k in re.findall(r"<Key>([^<]+\.parquet)</Key>", text)]


def decode(wkb: pa.Array) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Longitudes, latitudes and where each line starts, from little-endian WKB line strings."""
    if wkb.null_count:
        raise AgentMapError("Overture: a street has no geometry")
    offsets = np.frombuffer(wkb.buffers()[1], np.int32, len(wkb) + 1, wkb.offset * 4).astype(np.int64)
    data = np.frombuffer(wkb.buffers()[2], np.uint8)
    head = data[offsets[:-1, None] + np.arange(9)]
    if not (head[:, :5] == (1, 2, 0, 0, 0)).all():
        raise AgentMapError("Overture: a street is not a plain line")
    count = head[:, 5:9].copy().view("<u4").ravel().astype(np.int64)
    if not (np.diff(offsets) == 9 + 16 * count).all():
        raise AgentMapError("Overture: a line has a length that does not fit")
    keep = np.ones(offsets[-1] - offsets[0], bool)
    keep[(offsets[:-1, None] - offsets[0] + np.arange(9)).ravel()] = False
    xy = data[offsets[0] : offsets[-1]][keep].view("<f8").reshape(-1, 2)
    return xy[:, 0], xy[:, 1], np.concatenate([[0], np.cumsum(count)])


def _take(job: tuple[int, str, str]) -> int:
    number, url, folder = job
    done = Path(folder) / f"{number:04d}.lengths"
    if done.exists():
        return 0
    f = RemoteFile(url)
    p = pq.ParquetFile(f, pre_buffer=True)
    keys, metres = [], []
    writer = None
    tmp = Path(folder) / f"{number:04d}.tmp"
    for g in range(0, p.num_row_groups, ROWS_AT_ONCE):
        t = p.read_row_groups(
            range(g, min(g + ROWS_AT_ONCE, p.num_row_groups)), columns=["subtype", "class", "geometry"]
        )
        t = t.filter(pc.equal(t["subtype"], "road")).combine_chunks()
        for b in t.to_batches():
            named = pc.index_in(b["class"].fill_null("unknown"), pa.array(CLASSES))
            code = named.fill_null(CLASSES.index("unknown")).to_numpy(zero_copy_only=False).astype(np.uint8)
            geometry = b["geometry"]
            geometry = geometry.storage if isinstance(geometry, pa.ExtensionArray) else geometry
            lon, lat, start = decode(geometry.cast(pa.binary()))
            k, m = lengths(lon, lat, start, code)
            keys.append(k)
            metres.append(m)
            walk = code < len(WALK)
            points = np.repeat(walk, np.diff(start))
            n = np.diff(start)[walk]
            offsets = pa.array(np.concatenate([[0], np.cumsum(n)]).astype(np.int32))
            x = np.round(lon[points] * SCALE / 10).astype(np.int32) * 10  # 11 cm is enough for a street
            y = np.round(lat[points] * SCALE / 10).astype(np.int32) * 10
            first = offsets.to_numpy()[:-1]
            key = key_of(x[first], y[first])
            order = pa.array(np.argsort(key, kind="stable"))
            out = pa.table(
                {
                    "key": key,
                    "class": code[walk],
                    "lon": pa.ListArray.from_arrays(offsets, x),
                    "lat": pa.ListArray.from_arrays(offsets, y),
                }
            ).take(order)
            if writer is None:
                encoding = {n: "DELTA_BINARY_PACKED" for n in ("key", "lon.list.element", "lat.list.element")}
                writer = pq.ParquetWriter(
                    tmp, out.schema, compression="zstd", use_dictionary=["class"], column_encoding=encoding
                )
            writer.write_table(out)
    writer.close()
    tmp.replace(Path(folder) / f"{number:04d}.streets")
    k, back = np.unique(np.concatenate(keys), return_inverse=True)
    pq.write_table(pa.table({"key": k, "metres": np.bincount(back, np.concatenate(metres))}), tmp)
    tmp.replace(done)
    return f.received


def fetch(folder: Path, workers: int, release: str | None = None, first: int | None = None) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    note = folder / "release.json"
    if note.exists():  # a census that is resumed stays with its release: two of them must not be mixed
        begun = json.loads(note.read_text())
        if release not in (None, begun):
            raise AgentMapError(
                f"{folder} holds pieces of Overture {begun}, not {release}: use an empty folder"
            )
        release = begun
    release, urls = files_of(release)
    note.write_text(json.dumps(release))
    began, received = time.time(), 0
    jobs = [(i, u, str(folder)) for i, u in enumerate(urls)][:first]
    with mp.get_context("spawn").Pool(workers) as pool:
        for i, n in enumerate(pool.imap_unordered(_take, jobs), 1):
            received += n
            print(f"{i}/{len(jobs)} files, {received / 1e9:.1f} GB, {time.time() - began:.0f} s", flush=True)
    return release


def _join(job: tuple[list[str], int, int | None, str]) -> dict[str, np.ndarray]:
    """Write one file of streets: those whose first point lies in one range of keys. Returns the bounds of its leaves."""
    paths, low, high, out = job
    parts = []
    for path in paths:
        t = pq.read_table(path, columns=["key", "class", "lon", "lat"])
        key = t["key"].to_numpy()
        want = key >= np.uint64(low)
        if high is not None:
            want &= key < np.uint64(high)
        if want.any():
            parts.append(t.filter(pa.array(want)))
    t = pa.concat_tables(parts).combine_chunks()
    key = t["key"].to_numpy()
    order = np.argsort(key, kind="stable")
    t = t.take(pa.array(order)).combine_chunks()
    cuts = cut(key[order], LEAF_STREETS)
    encoding = {n: "DELTA_BINARY_PACKED" for n in ("lon.list.element", "lat.list.element")}
    t = t.drop_columns(["key"])
    with pq.ParquetWriter(
        out,
        t.schema,
        compression="zstd",
        compression_level=6,
        use_dictionary=["class"],
        column_encoding=encoding,
    ) as w:
        for a, b in zip(cuts, cuts[1:], strict=False):
            w.write_table(t.slice(a, b - a), row_group_size=LEAF_STREETS * 64)
    lon, lat = t["lon"].combine_chunks(), t["lat"].combine_chunks()
    at = lon.offsets.to_numpy()[np.array(cuts[:-1])]
    x, y = lon.values.to_numpy(), lat.values.to_numpy()
    return {
        "rows": np.diff(cuts),
        "west": np.minimum.reduceat(x, at),
        "south": np.minimum.reduceat(y, at),
        "east": np.maximum.reduceat(x, at),
        "north": np.maximum.reduceat(y, at),
    }


def join(pieces: Path, layer: Path, workers: int) -> dict:
    paths = sorted(pieces.glob("*.streets"))
    shift = np.uint64(32)
    cells, counts, spans = [], [], []
    for p in paths:
        key = pq.read_table(p, columns=["key"])["key"].to_numpy()
        spans.append((int(key.min()), int(key.max())))
        c, n = np.unique(key >> shift, return_counts=True)
        cells.append(c)
        counts.append(n)
    cell, back = np.unique(np.concatenate(cells), return_inverse=True)
    count = np.bincount(back, np.concatenate(counts)).astype(np.int64)
    keys = cell << shift
    lows = keys[np.array(cut(keys, FILE_STREETS, count, depth=16)[:-1])].tolist()
    (layer / "data").mkdir(parents=True, exist_ok=True)
    jobs = []
    for i, low in enumerate(lows):
        high = lows[i + 1] if i + 1 < len(lows) else None
        use = [
            str(p) for p, (a, b) in zip(paths, spans, strict=True) if b >= low and (high is None or a < high)
        ]
        jobs.append((use, low, high, str(layer / "data" / f"{i:04d}.parquet")))
    with mp.get_context("spawn").Pool(workers) as pool:
        done = pool.map(_join, jobs, chunksize=1)
    leaves = {n: np.concatenate([d[n] for d in done]) for n in done[0]}
    each = [len(d["rows"]) for d in done]
    leaves["file"] = np.repeat(np.arange(len(done)), each)
    leaves["group"] = np.concatenate([np.arange(n) for n in each])
    pq.write_table(pa.table(leaves), layer / "leaves.parquet")
    tables = [pq.read_table(p) for p in sorted(pieces.glob("*.lengths"))]
    t = pa.concat_tables(tables)
    key, back = np.unique(t["key"].to_numpy(), return_inverse=True)
    metres = np.bincount(back, t["metres"].to_numpy())
    pq.write_table(
        pa.table(
            {"square": key // 32, "class": (key % 32).astype(np.uint8), "metres": metres.astype(np.float32)}
        ),
        layer / "lengths.parquet",
        compression="zstd",
    )
    km = {name: round(float(metres[key % 32 == i].sum()) / 1000) for i, name in enumerate(CLASSES)}
    about = {
        "source": "Overture Maps transportation",
        "release": json.loads((pieces / "release.json").read_text()),
        "license": "ODbL-1.0",
        "attribution": "(c) OpenStreetMap contributors, Overture Maps Foundation",
        "streets": int(leaves["rows"].sum()),
        "km": km,
    }
    (layer / "manifest.json").write_text(json.dumps(about, indent=1))
    return about


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--first", type=int, help="only so many files, for a trial")
    a = p.parse_args()
    pieces = a.folder / "streets" / "pieces"
    fetch(pieces, a.workers, first=a.first)
    print(json.dumps(join(pieces, a.folder / "streets", a.workers), indent=1))


if __name__ == "__main__":
    main()
