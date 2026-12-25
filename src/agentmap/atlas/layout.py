"""How pictures lie on disk: one layer per source, plain Parquet, ordered by place.

    <atlas>/<source>/manifest.json      version, licence note, list of files with checksum and bounds
    <atlas>/<source>/leaves.parquet     bounds of every row group: the only index, small enough to keep in memory
    <atlas>/<source>/kinds.parquet      camera, size, field of view, licence, producer, address template
    <atlas>/<source>/data/<hash>.parquet

One row is one picture. What rarely changes from one picture to the next (camera, licence, producer, how its
address is made) is a `kind`, and a row holds only its number. Rows are cut into leaves of at most LEAF_ROWS by a
quadtree over longitude and latitude; one leaf is one Parquet row group, so a question about a place reads one to
four of them, from a disk or by range requests from any plain file host. Inside a leaf, pictures are ordered by
sequence and time, so that neighbours differ little and delta encoding makes them small.

Files are cells of the same quadtree and are named after their content. A weekly update therefore leaves every file
alone in whose cell nothing happened, and a mirror fetches only the names it does not have.
"""

from __future__ import annotations

import hashlib
import os
import uuid
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

LEAF_ROWS = 16_384
FILE_ROWS = 4_000_000
SCALE = 10_000_000  # degrees are stored as whole numbers of 1e-7: about 1 cm
NO_HEADING = 65_535
NO_TIME = -(2**62)
NO_ACCURACY = 65_535

COLUMNS = {
    "seq": "sequence as the source names it",
    "lon": "1e-7 degrees",
    "lat": "1e-7 degrees",
    "t": "milliseconds since 1970, UTC",
    "heading": "tenths of a degree clockwise from north; 65535 unknown",
    "accuracy": "stated horizontal error in cm; 65535 unknown",
    "size": "bytes of the original in units of 16 KiB",
    "kind": "row of kinds.parquet",
    "copy": "1 if another upload of the same exposure is here, at least as large",
    "id": "as the source names it, in bytes: manifest `names` says how (uuid, int, text)",
}
KIND = pa.schema(
    [
        ("instance", pa.string()),
        ("license", pa.string()),
        ("producer", pa.string()),
        ("make", pa.string()),
        ("model", pa.string()),
        ("width", pa.int32()),
        ("height", pa.int32()),
        ("hfov", pa.int16()),
        ("full", pa.string()),
        ("medium", pa.string()),
        ("small", pa.string()),
    ]
)


def pack(names: list, how: str, width: int = 24) -> pa.Array:
    """Names of pictures or sequences as bytes: "uuid" 16, "int" 8 (big-endian), "text" `width`.

    The width of text must be the same in a whole layer; a longer name is an error, not cut.
    """
    if how == "uuid":
        data, width = bytes.fromhex("".join(names).replace("-", "")), 16
    elif how == "int":
        data, width = np.array(names, dtype=np.int64).astype(">i8").tobytes(), 8
    else:
        raw = [n.encode() for n in names]
        data = b"".join(n.ljust(width, b"\0") for n in raw)
    if len(data) != width * len(names):
        raise ValueError(f"a name is not a {how}")
    return pa.FixedSizeBinaryArray.from_buffers(pa.binary(width), len(names), [None, pa.py_buffer(data)])


def bytes_of(column: pa.ChunkedArray) -> np.ndarray:
    """A column of names as a numpy array of the same width. Heeds that a slice shares the buffer of the whole."""
    c = column.combine_chunks()
    c = c.chunk(0) if isinstance(c, pa.ChunkedArray) else c
    width = c.type.byte_width
    return np.frombuffer(c.buffers()[1], dtype=f"V{width}", count=len(c), offset=c.offset * width)


def unpack(name: bytes, how: str) -> str:
    if how == "uuid":
        return str(uuid.UUID(bytes=name))
    return str(int.from_bytes(name, "big")) if how == "int" else name.rstrip(b"\0").decode()


def spread(x: np.ndarray) -> np.ndarray:
    """Put a zero bit before each of 32 bits."""
    x = x.astype(np.uint64)
    for shift, mask in (
        (16, 0x0000FFFF0000FFFF),
        (8, 0x00FF00FF00FF00FF),
        (4, 0x0F0F0F0F0F0F0F0F),
        (2, 0x3333333333333333),
        (1, 0x5555555555555555),
    ):
        x = (x | (x << np.uint64(shift))) & np.uint64(mask)
    return x


def key_of(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Interleaved bits of longitude and latitude (1e-7 degrees): numbers close by are places close by."""
    x = spread(lon.astype(np.int64) + 180 * SCALE)
    y = spread(lat.astype(np.int64) + 90 * SCALE)
    return x | (y << np.uint64(1))


def cut(keys: np.ndarray, most: int, counts: np.ndarray | None = None, depth: int = 32) -> list[int]:
    """Where to cut sorted keys so that each part is a few sibling cells with at most `most` pictures.

    Returns positions from 0 to len(keys). With `counts`, each key stands for that many pictures.
    A cell that cannot be split further may hold more.
    """
    total = np.arange(len(keys) + 1) if counts is None else np.concatenate([[0], np.cumsum(counts)])
    cuts = [0]

    def split(a: int, b: int, prefix: int, level: int) -> None:
        if total[b] - total[a] <= most or level == depth or b - a <= 1:
            cuts.append(b)
            return
        shift = 62 - 2 * level
        edges = [a, b]
        inner = np.array([(prefix * 4 + q) << shift for q in (1, 2, 3)], dtype=np.uint64)
        edges[1:1] = (a + np.searchsorted(keys[a:b], inner)).tolist()
        start = a
        for q in range(4):
            lo, hi = edges[q], edges[q + 1]
            if lo == hi:
                continue
            if total[hi] - total[lo] > most:
                if start < lo:
                    cuts.append(lo)
                split(lo, hi, prefix * 4 + q, level + 1)
                start = hi
            elif total[hi] - total[start] > most:
                cuts.append(lo)
                start = lo
        if start < b:
            cuts.append(b)

    if len(keys):
        split(0, len(keys), 0, 0)
    return cuts


def mark_copies(t: pa.Table, pixels: np.ndarray) -> np.ndarray:
    """1 where another upload has the same exposure at least as large: same place to the cm, time to the ms, heading.

    To hide a picture that is not a copy is worse than to miss one, so it also has to be from another sequence (a
    burst can fall into one second), of about the same file size (within 10 %), and with a time that is not a whole
    minute (some contributors give only the date, and take several pictures of one spot).
    """
    time, heading, size = (t[n].to_numpy() for n in ("t", "heading", "size"))
    place = key_of(t["lon"].to_numpy(), t["lat"].to_numpy())
    seq = bytes_of(t["seq"])
    order = np.lexsort((-pixels.astype(np.int64), heading, time, place))
    p, s, h = place[order], time[order], heading[order]
    new = np.ones(len(order), bool)
    new[1:] = (p[1:] != p[:-1]) | (s[1:] != s[:-1]) | (h[1:] != h[:-1])
    best = order[np.flatnonzero(new)[np.cumsum(new) - 1]]  # the largest of each group
    same = (seq[order] != seq[best]) & (s % 60_000 != 0) & (s != NO_TIME)
    same &= np.abs(size[order].astype(int) - size[best]) <= np.maximum(size[best] * 0.1, 1)
    out = np.zeros(len(order), dtype=np.uint8)
    out[order] = same
    return out


def write_part(t: pa.Table, folder: Path) -> tuple[dict, dict[str, np.ndarray]]:
    """Write one file. Returns its manifest entry and the bounds of its leaves."""
    t = t.combine_chunks()
    lon, lat = t["lon"].to_numpy(), t["lat"].to_numpy()
    keys = key_of(lon, lat)
    by_key = np.argsort(keys, kind="stable")
    cuts = cut(keys[by_key], LEAF_ROWS)
    leaf = np.empty(len(keys), dtype=np.int64)
    leaf[by_key] = np.repeat(np.arange(len(cuts) - 1), np.diff(cuts))
    seq = bytes_of(t["seq"])
    # Big-endian integers sort exactly like the bytes, and much faster.
    seq = seq.view(">u8").reshape(len(keys), -1)
    order = np.lexsort((t["t"].to_numpy(), *(seq[:, i] for i in range(seq.shape[1] - 1, -1, -1)), leaf))
    t = t.take(pa.array(order)).combine_chunks().select(list(COLUMNS))
    numbers = [n for n in COLUMNS if n not in ("seq", "id")]
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f".{os.getpid()}.tmp"
    with pq.ParquetWriter(
        tmp,
        t.schema,
        compression="zstd",
        compression_level=6,
        use_dictionary=["seq", "accuracy"],
        column_encoding={n: "DELTA_BINARY_PACKED" for n in numbers if n != "accuracy"},
        write_statistics=["lon", "lat", "t"],
        store_schema=False,
    ) as w:
        for a, b in zip(cuts, cuts[1:], strict=False):
            w.write_table(t.slice(a, b - a), row_group_size=LEAF_ROWS * 64)
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    name = f"{digest[:20]}.parquet"
    entry = {"name": name, "rows": len(t), "bytes": tmp.stat().st_size, "sha256": digest}
    tmp.replace(folder / name)
    at = np.array(cuts[:-1])
    lon, lat, when = (t[n].to_numpy() for n in ("lon", "lat", "t"))
    leaves = {
        "rows": np.diff(cuts).astype(np.int32),
        "west": np.minimum.reduceat(lon, at),
        "south": np.minimum.reduceat(lat, at),
        "east": np.maximum.reduceat(lon, at),
        "north": np.maximum.reduceat(lat, at),
        "newest": np.maximum.reduceat(when, at),
    }
    return entry, leaves


def layers_in(root: Path) -> list[Path]:
    """Folders of the picture layers in an atlas folder. The streets of the coverage number lie beside them."""
    return sorted(p.parent for p in root.glob("*/manifest.json") if p.parent.name != "streets")
