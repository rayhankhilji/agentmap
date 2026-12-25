"""OpenStreetView-5M: 5.1 million pictures all over the world, thinned out of Mapillary for research and published as
files.  python -m agentmap.atlas.sources.osv5m <atlas folder>

https://huggingface.co/datasets/osv5m/osv5m, CC BY-SA 4.0; credit goes to the contributor of each picture.
Ordinary photos 512 pixels high, mostly dashcams. The list has no heading, no camera and no size in pixels, so those
stay unknown. A picture lies in one of 103 zip files; its address here is `<zip>#<id>.jpg`, to be read by range.
Ids are Mapillary's: once Mapillary itself is a layer, these are copies.
"""

from __future__ import annotations

import io
import struct
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv

from agentmap.core import AgentMapError

from ..build import join, spool
from ..layout import KIND, NO_ACCURACY, NO_HEADING, SCALE, pack
from ..remote import RemoteFile

NAME = "osv5m"
BASE = "https://huggingface.co/datasets/osv5m/osv5m/resolve/main/"
ZIPS = {"train": 98, "test": 5}
READ = ["id", "latitude", "longitude", "sequence", "captured_at", "creator_username"]


def members(file) -> dict[int, int]:
    """Picture ids in a zip file and their sizes in bytes, from its directory alone."""
    file.seek(-65_557, 2)
    tail = file.read(65_557)
    at = tail.rfind(b"PK\x05\x06")
    if at < 0:
        raise AgentMapError("OpenStreetView-5M: a zip file has no directory")
    count, size, start = struct.unpack("<HII", tail[at + 10 : at + 20])
    if 0xFFFF == count or 0xFFFFFFFF in (size, start):  # zip64: the true numbers are in a second record
        big = tail.rfind(b"PK\x06\x06")
        count, size, start = struct.unpack("<QQQ", tail[big + 32 : big + 56])
    file.seek(start)
    data = file.read(size)
    out, at = {}, 0
    for _ in range(count):
        if data[at : at + 4] != b"PK\x01\x02":
            raise AgentMapError("OpenStreetView-5M: the directory of a zip file is broken")
        length, name, extra, comment = struct.unpack("<I3H", data[at + 24 : at + 34])
        path = data[at + 46 : at + 46 + name].decode()
        if path.endswith(".jpg"):
            out[int(path.rpartition("/")[2][:-4])] = length
        at += 46 + name + extra + comment
    return out


def normalize(t: pa.Table, where: dict[str, np.ndarray], split: str) -> tuple[pa.Table, pa.Table, int]:
    """Rows, kinds, and how many pictures were left out because no zip file holds them.

    `where`: sorted `id` with `zip` and `bytes`.
    """
    ids = t["id"].to_numpy()
    at = np.clip(np.searchsorted(where["id"], ids), 0, len(where["id"]) - 1)
    there = where["id"][at] == ids
    t, at, ids = t.filter(pa.array(there)), at[there], ids[there]
    lat, lon = t["latitude"].to_numpy(), t["longitude"].to_numpy()
    time = t["captured_at"].to_numpy()
    if not (np.abs(lat) <= 90).all() or not (np.abs(lon) <= 180).all() or time.min(initial=10**12) < 10**11:
        raise AgentMapError("OpenStreetView-5M: a position or time is not what the list promised")
    who = pc.dictionary_encode(t["creator_username"].combine_chunks(), null_encoding="encode")
    code = where["zip"][at] * len(who.dictionary) + who.indices.to_numpy(zero_copy_only=False)
    code, kind = np.unique(code, return_inverse=True)
    n = len(code)
    path = [f"{BASE}images/{split}/{z:02d}.zip#{{id}}.jpg" for z in (code // len(who.dictionary)).tolist()]
    given = {
        "instance": [NAME] * n,
        "license": ["CC-BY-SA-4.0"] * n,
        "producer": who.dictionary.take(pa.array(code % len(who.dictionary))),
        "full": path,
    }
    kinds = pa.table(
        {f.name: pa.array(given[f.name], f.type) if f.name in given else pa.nulls(n, f.type) for f in KIND}
    )
    rows = pa.table(
        {
            "seq": pack(t["sequence"].fill_null("").to_pylist(), "text", 40),
            "lon": np.round(lon * SCALE).astype(np.int32),
            "lat": np.round(lat * SCALE).astype(np.int32),
            "t": time.astype(np.int64),
            "heading": np.full(len(ids), NO_HEADING, np.uint16),
            "accuracy": np.full(len(ids), NO_ACCURACY, np.uint16),
            "size": np.ceil(where["bytes"][at] / 16384).astype(np.uint16),
            "kind": kind.astype(np.int32),
            "id": pack(ids, "int"),
        }
    )
    return rows, kinds, int((~there).sum())


def build(atlas: Path) -> dict:
    layer = atlas / NAME
    pieces = layer / "pieces"
    pieces.mkdir(parents=True, exist_ok=True)
    versions, lost, number = {}, 0, 0
    for split, zips in ZIPS.items():
        found = {"id": [], "zip": [], "bytes": []}
        for z in range(zips):
            inside = members(RemoteFile(f"{BASE}images/{split}/{z:02d}.zip"))
            found["id"].append(np.fromiter(inside.keys(), np.int64))
            found["bytes"].append(np.fromiter(inside.values(), np.int64))
            found["zip"].append(np.full(len(inside), z))
            print(f"{split} {z}: {len(inside)} pictures", flush=True)
        where = {k: np.concatenate(v) for k, v in found.items()}
        order = np.argsort(where["id"])
        where = {k: v[order] for k, v in where.items()}
        file = RemoteFile(f"{BASE}{split}.csv")
        versions[split] = file.etag
        reader = csv.open_csv(
            io.BufferedReader(file, 32 * 2**20),
            read_options=csv.ReadOptions(block_size=32 * 2**20),
            parse_options=csv.ParseOptions(newlines_in_values=True),
            convert_options=csv.ConvertOptions(
                include_columns=READ,
                column_types={"id": pa.int64(), "captured_at": pa.int64()}
                | {"sequence": pa.string(), "creator_username": pa.string()},
            ),
        )
        for batch in reader:
            rows, kinds, missing = normalize(pa.Table.from_batches([batch]), where, split)
            lost += missing
            if len(rows):
                spool(rows, kinds, pieces, f"{number:04d}")
                number += 1
    about = {"source": NAME, "names": ["int", "text"], "upstream": versions, "listed_without_picture": lost}
    return join(pieces, layer, about, 2)


if __name__ == "__main__":
    made = build(Path(sys.argv[1]))
    print({k: made[k] for k in ("pictures", "bytes", "copies", "listed_without_picture")})
