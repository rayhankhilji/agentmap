"""Vegbilder: pictures of Norway's state and county roads by Statens vegvesen, listed from its map server.

    python -m agentmap.atlas.sources.vegbilder /root/atlas-more                    # panoramas, 2021 to 2025
    python -m agentmap.atlas.sources.vegbilder /root/atlas-more --planar --years 2024 2025

There is no bulk file: the entry at https://dataut.vegvesen.no/en/dataset/vegbilder names only the viewer. A layer
is therefore cut by time into windows of at most PAGE pictures, counted first, and each window is one request for
six columns as CSV. Windows do not overlap and their counts have to add up to the count of the layer, so nothing is
missed or doubled. (Paging by startIndex has no fixed order here and becomes slow.)

Licence: NLOD, https://data.norge.no/nlod/en/2.0. Unless the licensor says otherwise, attribution reads "Contains
data under the Norwegian licence for Open Government data (NLOD) distributed by Statens vegvesen".

A picture's address is signed and expires after ten hours, so it is not here: LOOK_UP gives a fresh one.
The source does not state picture sizes nor, for planar pictures, a field of view; they stay unknown.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pv

from agentmap.core import AgentMapError

from ..layout import NO_TIME
from .wfs import Service, degrees, one_kind, only, tenths, text

NAME = "vegbilder"
URL = "https://ogckart-sn1.atlas.vegvesen.no/vegbilder_1_0/ows"
LOOK_UP = (
    URL + "?service=WFS&version=2.0.0&request=GetFeature&typeNames=vegbilder_1_0:{layer}"
    "&outputFormat=application/json&propertyName=URL,URLPREVIEW&featureID={id}"
)  # {layer} is the part of the id before its first dot
YEARS = (2021, 2022, 2023, 2024, 2025)
PAGE = 100_000
BOX = (4.0, 57.5, 32.0, 71.5)
ATTRIBUTION = "Contains data under the Norwegian licence for Open Government data (NLOD) distributed by Statens vegvesen"
ASK = {
    "outputFormat": "csv",
    "srsName": "EPSG:4326",
    "propertyName": "TIDSPUNKT,RETNING,POSISJON,FELTKODE",  # the server adds those it calls mandatory
}
READ = [
    "FID",
    "TIDSPUNKT",
    "FYLKENUMMER",
    "VEGKATEGORI",
    "VEGSTATUS",
    "VEGNUMMER",
    "FELTKODE",
    "RETNING",
    "POSISJON",
]
ID_BYTES, SEQUENCE_BYTES = 80, 32


def layer_name(year: int, planar: bool = False) -> str:
    return f"Vegbilder_{year}" if planar else f"Vegbilder_360_{year}"


def years(service: Service) -> list[int]:
    """The years that have a layer of panoramas now, empty ones left out."""
    body = service.ask("", request="GetCapabilities")
    found = sorted({int(y) for y in re.findall(rb"vegbilder_1_0:Vegbilder_360_(\d{4})<", body)})
    if not found:
        raise AgentMapError("Vegbilder: no layer of panoramas is listed; the source has changed")
    return [y for y in found if service.hits(layer_name(y))]


def read_csv(body: bytes) -> pa.Table:
    """The answer with every column as text."""
    head = body[: body.find(b"\n")].decode().strip().split(",")
    if missing := [n for n in READ if n not in head]:
        raise AgentMapError(f"Vegbilder: no column {missing[0]}; the source has changed")
    options = pv.ConvertOptions(column_types={n: pa.string() for n in head}, strings_can_be_null=False)
    return pv.read_csv(io.BytesIO(body), convert_options=options).combine_chunks()


def utc(local: pa.Array) -> np.ndarray:
    """Norwegian clock time to milliseconds UTC. The hour that comes twice in October stays unknown."""
    try:
        naive = pc.strptime(local, format="%Y-%m-%dT%H:%M:%S", unit="ms")
        first, second = (
            pc.assume_timezone(naive, "Europe/Oslo", ambiguous=a, nonexistent="raise").cast(pa.int64())
            for a in ("earliest", "latest")
        )
    except pa.ArrowInvalid as e:
        raise AgentMapError(f"Vegbilder: TIDSPUNKT is not Norwegian clock time: {e}") from e
    first, second = first.to_numpy(zero_copy_only=False), second.to_numpy(zero_copy_only=False)
    return np.where(first == second, first, NO_TIME).astype(np.int64)


def normalize(t: pa.Table, layer: str) -> tuple[pa.Table, pa.Table]:
    """Rows and kinds as `atlas.layout` wants them, from one CSV answer about `layer`. Pictures at latitude and
    longitude 0 have no position (some planar ones of 2020) and are left out.

    A sequence is what one county's road, lane and day have in common: "46-EV39-1-2024-05-02".
    """
    found = re.fullmatch(r"Vegbilder_(360_)?(\d{4})", layer)
    if not found:
        raise AgentMapError(f"not a layer of Vegbilder: {layer}")
    pano = bool(found[1])
    t = t.filter(pc.invert(pc.is_in(t["POSISJON"], pa.array(["POINT (0 0)", "POINT (0.0 0.0)"]))))
    n = len(t)
    column = {name: t[name].combine_chunks() for name in t.column_names}
    column = {k: c.chunk(0) if isinstance(c, pa.ChunkedArray) else c for k, c in column.items()}
    if "BILDETYPE" in column:
        only(column["BILDETYPE"], {"360" if pano else "Planar"}, layer)
    elif pano:
        raise AgentMapError(f"{layer}: no column BILDETYPE; the source has changed")

    clock = column["TIDSPUNKT"]
    road = pc.binary_join_element_wise(column["VEGKATEGORI"], column["VEGSTATUS"], "")
    # Ids begin with the layer and the time, with dots in it. Where the column says midnight and the id another hour
    # of that day (one picture of 2026), the time stays unknown.
    said = pc.utf8_slice_codeunits(column["FID"], 0, len(layer) + 20)
    start = pc.binary_join_element_wise(layer, pc.replace_substring(clock, ":", "."), ".")
    same = pc.equal(said, start)
    same_day = pc.equal(
        pc.utf8_slice_codeunits(said, 0, len(layer) + 11), pc.utf8_slice_codeunits(start, 0, len(layer) + 11)
    )
    no_hour = pc.and_(pc.invert(same), pc.and_(same_day, pc.ends_with(clock, "T00:00:00")))
    if not pc.all(pc.or_(same, no_hour)).as_py():
        raise AgentMapError(f"{layer}: an id does not begin with its layer and time; the source has changed")
    if pano:
        # One id of 2021 has a road number without its leading zeros.
        parts = pc.extract_regex(
            column["FID"], r"^[^.]+\.[^_]+_(?P<road>[A-Z]{2})0*(?P<number>\d+)_.+_360_(?P<lane>[^_]+)$"
        )
        given = {"road": road, "number": column["VEGNUMMER"], "lane": column["FELTKODE"]}
        if parts.null_count or not all(
            pc.all(pc.equal(pc.struct_field(parts, k), v)).as_py() for k, v in given.items()
        ):
            raise AgentMapError(f"{layer}: an id does not hold its road and lane; the source has changed")

    point = pc.extract_regex(column["POSISJON"], r"^POINT \((?P<lon>[-0-9.]+) (?P<lat>[-0-9.]+)\)$")
    if point.null_count:
        i = pc.index(point.is_valid(), False).as_py()
        raise AgentMapError(f"{layer}: {column['FID'][i]} has no position: {column['POSISJON'][i]}")
    lon, lat = (
        pc.struct_field(point, k).cast(pa.float64()).to_numpy(zero_copy_only=False) for k in ("lon", "lat")
    )
    heading = pc.if_else(pc.equal(column["RETNING"], ""), None, column["RETNING"]).cast(pa.float64())
    sequence = pc.binary_join_element_wise(
        column["FYLKENUMMER"],
        pc.binary_join_element_wise(road, column["VEGNUMMER"], ""),
        column["FELTKODE"],
        pc.utf8_slice_codeunits(clock, 0, 10),
        "-",
    )
    rows = pa.table(
        {
            "seq": text(sequence.to_pylist(), SEQUENCE_BYTES),
            **degrees(lon, lat, BOX, layer),
            "t": np.where(no_hour.to_numpy(zero_copy_only=False), NO_TIME, utc(clock)),
            "heading": tenths(heading.to_numpy(zero_copy_only=False), layer),
            "accuracy": np.full(n, 65_535, np.uint16),
            "size": np.zeros(n, np.uint16),
            "kind": np.zeros(n, np.int32),
            "id": text(column["FID"].to_pylist(), ID_BYTES),
        }
    )
    kinds = one_kind(
        instance="vegbilder.atlas.vegvesen.no",
        license="NLOD-2.0",
        producer="Statens vegvesen",
        hfov=360 if pano else None,
    )
    return rows, kinds


def _between(a: datetime | None, b: datetime | None) -> str:
    """The server reads these times as UTC, although it answers in Norwegian time."""
    parts = [f"TIDSPUNKT >= '{a.isoformat()}'"] if a else []
    return " AND ".join(parts + ([f"TIDSPUNKT < '{b.isoformat()}'"] if b else []))


def windows(service: Service, layer: str, page: int = PAGE) -> list[list]:
    """[from, until, pictures] for the whole layer, each with at most `page` pictures."""
    year = int(layer[-4:])
    begin, end = datetime(year, 1, 1), datetime(year + 1, 1, 1)
    out = []

    def split(a: datetime | None, b: datetime | None, count: int) -> None:
        if count == 0:
            return
        if count <= page:
            out.append([a and a.isoformat(), b and b.isoformat(), count])
            return
        if a is None or b is None or b - a <= timedelta(seconds=1):
            raise AgentMapError(f"{layer}: {count} pictures from {a} until {b} cannot be cut further")
        middle = a + timedelta(seconds=int((b - a).total_seconds()) // 2)
        left = service.hits(layer, _between(a, middle))
        split(a, middle, left)
        split(middle, b, count - left)

    total = service.hits(layer)
    inside = service.hits(layer, _between(begin, end))
    split(begin, end, inside)
    if inside != total:  # clocks that were wrong
        split(None, begin, service.hits(layer, _between(None, begin)))
        split(end, None, service.hits(layer, _between(end, None)))
    if sum(w[2] for w in out) != total:
        raise AgentMapError(f"{layer}: {total} pictures, but {sum(w[2] for w in out)} have a time")
    return out


def fetch(pieces: Path, layers: list[str], service: Service, page: int = PAGE) -> dict:
    """Every window as a piece. The plan and the pieces that are there are kept, so a stopped run continues."""
    from ..build import spool

    pieces.mkdir(parents=True, exist_ok=True)
    note = pieces / "plan.json"
    plan = json.loads(note.read_text()) if note.exists() else {}
    if set(plan) - set(layers):
        raise AgentMapError(f"{pieces} belongs to another selection of layers; delete it or ask for the same")
    began = time.time()
    for layer in layers:
        if layer not in plan:
            made = datetime.now(UTC).isoformat(timespec="seconds")
            plan[layer] = {"counted": made, "windows": windows(service, layer, page)}
            note.write_text(json.dumps(plan))
        for i, (a, b, count) in enumerate(plan[layer]["windows"]):
            name = f"{layer}-{i:04d}"
            if (pieces / f"{name}.kinds").exists() or (pieces / f"{name}.none").exists():
                continue
            where = _between(a and datetime.fromisoformat(a), b and datetime.fromisoformat(b))
            t = read_csv(service.ask(layer, **ASK, cql_filter=where, count=str(count + 1)))
            if len(t) != count or pc.count_distinct(t["FID"]).as_py() != count:
                raise AgentMapError(f"{layer}: {count} pictures counted for {where}, {len(t)} received")
            rows, kinds = normalize(t, layer)
            if len(rows):
                spool(rows, kinds, pieces, name)
            else:
                (pieces / f"{name}.none").touch()
        print(
            f"{layer}: {sum(w[2] for w in plan[layer]['windows']):,} pictures, "
            f"{len(plan[layer]['windows'])} windows; so far {service.requests} requests, "
            f"{service.received / 1e6:.0f} MB, {time.time() - began:.0f} s",
            flush=True,
        )
    return {
        "url": URL,
        "modified": min(p["counted"] for p in plan.values()),
        "layers": {k: sum(w[2] for w in p["windows"]) for k, p in plan.items()},
    }


def build(atlas: Path, years: list[int] = YEARS, planar: bool = False, name: str | None = None) -> dict:
    from .. import build as builder

    layer = Path(atlas) / (name or (f"{NAME}-planar" if planar else NAME))
    upstream = fetch(layer / "pieces", [layer_name(y, planar) for y in years], Service(URL, "vegbilder_1_0"))
    about = {
        "source": NAME,
        "names": ["text", "text"],
        "upstream": upstream,
        "part": True,  # one kind of picture and some years, never all of Vegbilder
        "look_up": LOOK_UP,
        "license": "NLOD 2.0, https://data.norge.no/nlod/en/2.0",
        "attribution": ATTRIBUTION,
    }
    if not planar:  # 60 random panoramas on 25 December 2026: 59 of 8000 or 8192 pixels, one was gone (404)
        about["sampled_panorama_width"] = {"least": 8000, "opened": 59}
    # These rows are twice as wide as Panoramax's: smaller files keep the second pass under 2 GB.
    manifest = builder.join(layer / "pieces", layer, about, 0, file_rows=1_500_000)
    lost = sum(upstream["layers"].values()) - manifest["pictures"]
    print(f"{lost:,} pictures without a position or in a country left out")
    shutil.rmtree(layer / "pieces")
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("atlas", type=Path)
    p.add_argument("--years", type=int, nargs="+", default=list(YEARS))
    p.add_argument("--planar", action="store_true")
    a = p.parse_args()
    m = build(a.atlas, a.years, a.planar)
    print(f"{m['pictures']:,} pictures, {m['bytes'] / 1e6:.1f} MB, {m['copies']:,} copies")
