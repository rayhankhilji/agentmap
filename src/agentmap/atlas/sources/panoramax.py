"""Panoramax: the weekly GeoParquet of all picture metadata, read remotely, only the needed columns.

https://api.panoramax.xyz/llms.txt asks for exactly this instead of crawling the API. The export has no pitch, no
roll and no blur measure; those are one API call per picture, when a picture is really used.
Licences are per picture: Licence Ouverte 2.0 (etalab-2.0) or CC BY-SA 4.0. What is derived from the CC BY-SA part
of this metadata has to stay open too (Licence Ouverte 2.0, CC BY 4.0 or ODbL 1.0, says the same page).
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from agentmap.core import AgentMapError

from ..layout import KIND, NO_ACCURACY, NO_HEADING, NO_TIME, SCALE, pack
from ..remote import RemoteFile

NAME = "panoramax"
WRAPPED = 2**32 / 100
LOOK_UP = "https://api.panoramax.xyz/api/search?ids={id}"
URL = "https://api.panoramax.xyz/data/geoparquet/panoramax.parquet"
READ = [
    "id",
    "bbox.xmin",
    "bbox.ymin",
    "collection",
    "datetime",
    "license",
    "original_file:size",
    "quality:horizontal_accuracy",
    "view:azimuth",
    "pers:interior_orientation.camera_manufacturer",
    "pers:interior_orientation.camera_model",
    "pers:interior_orientation.field_of_view",
    "pers:interior_orientation.sensor_array_dimensions",
    "assets.list.element.href",
    "providers.list.element.name",
    "instance.name",
]


class Export:
    def __init__(self, url: str = URL, footer: pq.FileMetaData | None = None):
        self.file = RemoteFile(url)
        self.parquet = pq.ParquetFile(self.file, metadata=footer, pre_buffer=True)
        self.footer = self.parquet.metadata

    @property
    def version(self) -> dict:
        return {"url": self.file.url, "modified": self.file.modified, "etag": self.file.etag}

    def bounds(self) -> np.ndarray:
        """West, south, east, north of every row group, in degrees."""
        first = self.footer.row_group(0)
        at = {first.column(j).path_in_schema: j for j in range(first.num_columns)}
        out = np.empty((self.footer.num_row_groups, 4))
        for g in range(len(out)):
            row = self.footer.row_group(g)
            stat = {n: row.column(at[f"bbox.{n}"]).statistics for n in ("xmin", "ymin", "xmax", "ymax")}
            out[g] = stat["xmin"].min, stat["ymin"].min, stat["xmax"].max, stat["ymax"].max
        return out

    def read(self, group: int) -> tuple[pa.Table, pa.Table]:
        return normalize(self.parquet.read_row_group(group, columns=READ))


def headings(stated: np.ndarray) -> np.ndarray:
    """Tenths of a degree from north, NaN where none is stated. Some pictures carry a negative angle whose hundredths
    were read as an unsigned number, about 42,949,663 for -10 degrees: taken modulo 360 that would look right and be
    wrong by 127 degrees. Others count on past 360, up to 450; those mean what they say."""
    stated = np.where(stated > WRAPPED - 361, stated - WRAPPED, stated)
    with np.errstate(invalid="ignore"):
        return np.round(stated % 360 * 10) % 3600


def raw_ids(column: pa.Array) -> pa.Array:
    """Text UUIDs as 16 bytes."""
    try:
        return pack(column.to_pylist(), "uuid")
    except (ValueError, TypeError) as e:
        raise AgentMapError("Panoramax: an id is not a UUID; the export has changed") from e


def templates(ids: pa.Array, urls: pa.Array) -> tuple[np.ndarray, list[str | None]]:
    """How addresses are made from ids: a number per row, and patterns with {id} or {split} in them.

    Every address is compared with what its pattern gives, so none is assumed. One instance puts a hash of the
    content behind the id. That cannot be a pattern, so those get None: the address has to be looked up.
    """
    cuts = [(0, 2), (2, 4), (4, 6), (6, 8), (9, 36)]
    split = pc.binary_join_element_wise(*(pc.utf8_slice_codeunits(ids, a, b) for a, b in cuts), "/")
    number = np.full(len(ids), -1, dtype=np.int32)
    found: list[str | None] = []
    hashed = pc.match_substring_regex(urls, r"-[0-9a-f]{20,}(\.[a-z]+)?$").fill_null(False)
    hashed = hashed.to_numpy(zero_copy_only=False).astype(bool)
    if hashed.any():
        number[hashed] = 0
        found.append(None)
    while (left := np.flatnonzero(number < 0)).size:
        i = int(left[0])
        url = urls[i].as_py()
        if not url or len(found) > 300:
            raise AgentMapError("Panoramax: picture addresses no longer follow a pattern")
        pattern = url.replace(split[i].as_py(), "{split}").replace(ids[i].as_py(), "{id}")
        name, column = ("{split}", split) if "{split}" in pattern else ("{id}", ids)
        if pattern.count(name) != 1:
            raise AgentMapError(f"Panoramax: an address does not hold the picture's id once: {url}")
        before, after = pattern.split(name)
        made = pc.binary_join_element_wise(before, column, after, "")
        same = pc.equal(made, urls).to_numpy(zero_copy_only=False).astype(bool)
        number[same & (number < 0)] = len(found)
        found.append(pattern)
    return number, found


def normalize(t: pa.Table) -> tuple[pa.Table, pa.Table]:
    """Rows and kinds as `atlas.layout` wants them. `kind` numbers the kinds of this table only."""
    t = t.combine_chunks()

    def column(name: str) -> pa.Array:
        c = t[name]
        return c.chunk(0) if c.num_chunks else pa.array([], c.type)

    n = len(t)
    ids, box, camera = column("id"), column("bbox"), column("pers:interior_orientation")
    lon, lat = (pc.struct_field(box, f).to_numpy(zero_copy_only=False) for f in ("xmin", "ymin"))
    if not (np.isfinite(lon).all() and np.isfinite(lat).all()):
        raise AgentMapError("Panoramax: a picture has no position; the export has changed")
    time = column("datetime").cast(pa.timestamp("ms"), safe=False).cast(pa.int64())
    heading = column("view:azimuth").cast(pa.float64())
    heading = headings(heading.to_numpy(zero_copy_only=False))
    accuracy = column("quality:horizontal_accuracy").cast(pa.float64()).to_numpy(zero_copy_only=False) * 100
    size = column("original_file:size").cast(pa.float64()).fill_null(0).to_numpy() / 16384

    assets = column("assets")
    if not (pc.list_value_length(assets).to_numpy(zero_copy_only=False) == 3).all():
        raise AgentMapError("Panoramax: a picture does not have three renditions; the export has changed")
    urls = pc.struct_field(assets.flatten(), "href")
    fields: dict[str, pa.Array] = {}
    for i, name in enumerate(("full", "medium", "small")):
        number, patterns = templates(ids, urls.take(pa.array(np.arange(i, 3 * n, 3))))
        fields[name] = pa.array(patterns, pa.string()).take(pa.array(number))
    size_px = pc.list_slice(pc.struct_field(camera, "sensor_array_dimensions"), 0, 2, 1, True)
    width_height = size_px.flatten() if not size_px.null_count else None
    if width_height is None or len(width_height) != 2 * n:
        pairs = [(v + [None, None])[:2] if v else [None, None] for v in size_px.to_pylist()]
        width_height = pa.array([x for pair in pairs for x in pair], pa.int32())
    producers = column("providers")
    lengths = pc.list_value_length(producers).fill_null(0).to_numpy(zero_copy_only=False)
    names = pc.struct_field(producers.flatten(), "name")
    first = pa.array(np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64), mask=lengths == 0)
    fields |= {
        "instance": pc.struct_field(column("instance"), "name"),
        "license": column("license"),
        "producer": names.take(first),
        "make": pc.struct_field(camera, "camera_manufacturer"),
        "model": pc.struct_field(camera, "camera_model"),
        "width": width_height.take(pa.array(np.arange(0, 2 * n, 2))),
        "height": width_height.take(pa.array(np.arange(1, 2 * n, 2))),
        "hfov": pc.struct_field(camera, "field_of_view"),
    }
    every = pa.table({f.name: fields[f.name].cast(f.type) for f in KIND})
    code = np.zeros(n, dtype=np.int64)
    for f in KIND:
        d = pc.dictionary_encode(fields[f.name], null_encoding="encode")
        code = code * len(d.dictionary) + d.indices.to_numpy(zero_copy_only=False)
        code = np.unique(code, return_inverse=True)[1]
    _, at, kind = np.unique(code, return_index=True, return_inverse=True)

    def whole(values: np.ndarray, missing: int) -> np.ndarray:
        limit = missing - 1
        return np.where(np.isfinite(values), np.clip(np.nan_to_num(values), 0, limit), missing).astype(
            np.uint16
        )

    rows = pa.table(
        {
            "seq": raw_ids(column("collection")),
            "lon": np.round(lon * SCALE).astype(np.int32),
            "lat": np.round(lat * SCALE).astype(np.int32),
            "t": time.fill_null(NO_TIME),
            "heading": whole(heading, NO_HEADING),
            "accuracy": whole(np.ceil(accuracy), NO_ACCURACY),
            "size": whole(np.ceil(size), 65_535),
            "kind": kind.astype(np.int32),
            "id": raw_ids(ids),
        }
    )
    return rows, every.take(pa.array(at)).combine_chunks()
