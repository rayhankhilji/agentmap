"""Overture Maps, read straight from the public bucket.

One small table lists every file with its box, and each row group has min/max statistics of the boxes inside, so a place
costs a few range requests, not a download. Requests are unsigned: ambient AWS credentials are ignored.
"""

from __future__ import annotations

import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agentmap.core import AgentMapError

from ..grid import Bounds
from ..net import cache_dir, fetch, put_atomic

STAC = "https://stac.overturemaps.org"
FALLBACK_RELEASE = "2026-12-16.0"
SHIPPED = Path(__file__).with_name("overture_files.json.gz")  # its list of files, boxes rounded outwards
PATIENCE_S = 5

THEMES = {
    "building": "buildings",
    "building_part": "buildings",
    "segment": "transportation",
    "water": "base",
    "land": "base",
    "land_use": "base",
    "infrastructure": "base",
}


def latest_release() -> str:
    """The newest release whose list of files can be had now.

    The catalogue often asks for a pause of a minute. Then a list from before does: the newest one on disk, or the one
    that ships with the package. Overture deletes old releases, so the shipped one must be renewed every month or two.
    """
    try:
        catalog = json.loads(fetch(f"{STAC}/catalog.json", max_age_days=1, patience=PATIENCE_S))
        names = [x["href"].rstrip("/").split("/")[-2] for x in catalog["links"] if x["rel"] == "child"]
        release = max(names, default=FALLBACK_RELEASE)
        _boxes(release)
        return release
    except AgentMapError:
        had = [p.parent.name for p in (cache_dir() / "overture").glob("*/index.json")]
        return max([*had, FALLBACK_RELEASE])


def _boxes(release: str) -> dict[str, list]:
    """Type -> [bucket path, box] of every file of a release."""
    index = cache_dir() / "overture" / release / "index.json"
    if index.exists():
        return json.loads(index.read_text())
    if release == FALLBACK_RELEASE:
        return json.loads(gzip.decompress(SHIPPED.read_bytes()))
    boxes = _index(fetch(f"{STAC}/{release}/collections.parquet", patience=PATIENCE_S))
    put_atomic(index, json.dumps(boxes).encode())
    return boxes


def _files(release: str, kind: str, where: Bounds) -> list[str]:
    """Bucket paths of the files whose box touches `where`."""
    return [
        path for path, (w, s, e, n) in _boxes(release).get(kind, []) if where.intersects(Bounds(s, w, n, e))
    ]


def _index(table: bytes) -> dict[str, list]:
    """Type -> [bucket path, box] of every file, from the one table that lists them all."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    out: dict[str, list] = {}
    for r in pq.read_table(pa.BufferReader(table), columns=["collection", "assets", "bbox"]).to_pylist():
        path = r["assets"]["aws"]["href"].split(".amazonaws.com/")[1]
        box = [r["bbox"][k] for k in ("xmin", "ymin", "xmax", "ymax")]
        out.setdefault(r["collection"], []).append([path, box])
    return out


def read(kind: str, where: Bounds, release: str | None = None) -> list[dict]:
    """Every feature of a type whose box touches `where`; `geometry` is a shapely geometry in degrees."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from pyarrow import fs

    release = release or latest_release()
    name = f"{kind}_{where.south:.6f}_{where.west:.6f}_{where.north:.6f}_{where.east:.6f}.parquet"
    cached = cache_dir() / "overture" / release / name
    if cached.exists():
        return _rows(pq.read_table(cached))

    s3 = fs.S3FileSystem(anonymous=True, region="us-west-2")
    limits = {"xmin": where.east, "xmax": where.west, "ymin": where.north, "ymax": where.south}

    def one(path: str) -> pa.Table:
        f = pq.ParquetFile(s3.open_input_file(f"overturemaps-us-west-2/{path}"), pre_buffer=True)
        names = [f.metadata.schema.column(i).path for i in range(f.metadata.num_columns)]
        column = {k: names.index(f"bbox.{k}") for k in limits}
        wanted = []
        for g in range(f.metadata.num_row_groups):
            stats = {k: f.metadata.row_group(g).column(i).statistics for k, i in column.items()}
            if all(
                s is None
                or not s.has_min_max
                or (s.min <= limits[k] if k.endswith("min") else s.max >= limits[k])
                for k, s in stats.items()
            ):
                wanted.append(g)
        table = f.read_row_groups(wanted)
        box = table["bbox"].combine_chunks()
        mask = None
        for k, v in limits.items():
            test = (pc.less_equal if k.endswith("min") else pc.greater_equal)(pc.struct_field(box, k), v)
            mask = test if mask is None else pc.and_(mask, test)
        return table.filter(mask)

    try:
        files = _files(release, kind, where)
        with ThreadPoolExecutor(4) as pool:
            tables = list(pool.map(one, files))
    except (OSError, pa.ArrowException) as e:
        raise AgentMapError(f"Overture {release} could not be read: {e}") from e
    if not tables:
        return []
    table = pa.concat_tables(tables, promote_options="default")
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink)
    put_atomic(cached, sink.getvalue().to_pybytes())
    return _rows(table)


def _rows(table) -> list[dict]:
    import shapely

    shapes = shapely.from_wkb(table["geometry"].to_pylist())
    rows = table.drop(["geometry", "bbox"]).to_pylist()
    for row, shape in zip(rows, shapes, strict=True):
        row["geometry"] = shape
        if row.get("source_tags") is not None:
            row["source_tags"] = dict(row["source_tags"])
    return rows
