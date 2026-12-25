"""Chania, Crete: about 206,000 panoramas of the municipality, from its map server.

    python -m agentmap.atlas.sources.chania /root/atlas-more

Licence CC BY 4.0, stated for each of the three layers at
https://data.europa.eu/data/datasets/gis-chania-wms-chaniavec-mbm_poi_panoramic360_maverick (and `..._360_mx7`,
`...360_heron`). Attribution: the municipality of Chania (Δήμος Χανίων).

Three instruments, three conventions, each checked on every piece that is read:
- maverick (car): East/North in the Greek grid. Kappa runs counter-clockwise from east, so heading = 90 - Kappa.
  Along the track of all 19 missions this is within 2 degrees of the driving direction. GPS_Time counts the seconds
  of a week that is not named: the time stays unknown.
- mx7 (car): latitude and longitude, heading from north; the picture's centre looks BACK along the road.
- heron (on foot): Greek grid, kappa from north.
The geometry in GeoJSON is rounded to 100 m, and attributes in CSV are too: read attributes as JSON.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pyarrow as pa

from agentmap.core import AgentMapError

from ..layout import NO_TIME
from .wfs import Service, degrees, one_kind, tenths, text

NAME = "chania"
URL = "https://gisservices.chania.gr/geoserver/wfs"
PICTURES = "https://dtwin.chania.gr/panorama-data/"
BOX = (23.85, 35.40, 24.20, 35.65)
PAGE = 50_000
GPS_EPOCH, LEAP_S = 315_964_800, 18  # 6 January 1980; GPS is 18 s ahead of UTC since 2017
LAYERS = {
    "maverick": (
        "mbm_poi_panoramic360_maverick",
        ("id", "GPS_Time", "East", "North", "Kappa", "mission", "file_name", "comment"),
    ),
    "mx7": (
        "mbm_poi_panoramic_360_mx7",
        ("id", "gps_seconds_s", "latitude_deg", "longitude_deg", "heading_deg", "name_mission", "file_name"),
    ),
    "heron": (
        "mbm_poi_panoramic360_heron",
        ("id", "timestamp", "x", "y", "kappa", "folder_name", "file_name"),
    ),
}
FILE = {
    "maverick": r"2024/maverick/(M\d+)/F_\d+",
    "mx7": r"2024/mx7/pano_(\d{8}_\d+b?)_(\d+)_\d+",
    "heron": r"2024/heron/\d{6}_\d+",
}


def from_greek_grid(east: np.ndarray, north: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """GGRS87 / Greek Grid (EPSG:2100) to longitude and latitude in WGS 84, good to about a metre.

    Transverse Mercator backwards (Krueger's series), then the three published shifts of the datum.
    """
    a, f = 6_378_137.0, 1 / 298.257222101
    n = f / (2 - f)
    radius = a / (1 + n) * (1 + n**2 / 4 + n**4 / 64)
    xi, eta = north / (0.9996 * radius), (east - 500_000) / (0.9996 * radius)
    for_xi, for_eta = xi.copy(), eta.copy()
    beta = (n / 2 - 2 * n**2 / 3 + 37 * n**3 / 96, n**2 / 48 + n**3 / 15, 17 * n**3 / 480)
    for j, b in enumerate(beta, 1):
        for_xi -= b * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
        for_eta -= b * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
    chi = np.arcsin(np.sin(for_xi) / np.cosh(for_eta))
    lon = np.radians(24) + np.arctan2(np.sinh(for_eta), np.cos(for_xi))
    delta = (2 * n - 2 * n**2 / 3 - 2 * n**3, 7 * n**2 / 3 - 8 * n**3 / 5, 56 * n**3 / 15)
    lat = chi + sum(d * np.sin(2 * j * chi) for j, d in enumerate(delta, 1))
    e2 = f * (2 - f)
    v = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    x = v * np.cos(lat) * np.cos(lon) - 199.87
    y = v * np.cos(lat) * np.sin(lon) + 74.79
    z = v * (1 - e2) * np.sin(lat) + 246.62
    p = np.hypot(x, y)
    for _ in range(5):
        v = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
        lat = np.arctan2(z + e2 * v * np.sin(lat), p)
    return np.degrees(np.arctan2(y, x)), np.degrees(lat)


def off_track(order: np.ndarray, run: np.ndarray, lon, lat, heading) -> float | None:
    """How far headings point from the direction of travel, in degrees; None if too few pictures tell."""
    at = np.lexsort((order, run))
    lon, lat, heading, run = lon[at], lat[at], heading[at], run[at]
    east = (lon[2:] - lon[:-2]) * np.cos(np.radians(lat[1:-1])) * 111_320
    north = (lat[2:] - lat[:-2]) * 111_320
    moved = np.hypot(east, north)
    use = (run[2:] == run[:-2]) & (moved > 1.5) & (moved < 15)
    if use.sum() < 100:
        return None
    e = np.exp(1j * np.radians(heading[1:-1] - np.degrees(np.arctan2(east, north))))[use].mean()
    if abs(e) < 0.8:
        raise AgentMapError("Chania: headings no longer follow the direction of travel")
    return float(np.degrees(np.angle(e)) % 360)


def normalize(features: list[dict], instrument: str) -> tuple[pa.Table, pa.Table]:
    """Rows and kinds as `atlas.layout` wants them, from the properties of one layer. Entries whose comment says
    that there is no picture ("χωρίς εικόνα") are left out."""
    who, fields = f"Chania {instrument}", LAYERS[instrument][1]
    if missing := [n for n in fields if any(n not in f for f in features)]:
        raise AgentMapError(f"{who}: no field {missing[0]}; the source has changed")
    if instrument == "maverick":
        odd = {f["comment"] for f in features} - {None, "", "χωρίς εικόνα jpg"}
        if odd:
            raise AgentMapError(f"{who}: a comment nobody has read yet: {sorted(odd)[0]}")
        features = [f for f in features if not f["comment"]]

    def number(name: str) -> np.ndarray:
        values = np.array([f[name] for f in features], dtype=np.float64)
        if not np.isfinite(values).all():
            raise AgentMapError(f"{who}: {name} is missing")
        return values

    names, runs = [], []
    for f in features:
        url = f["file_name"] or ""
        name = url.removeprefix(PICTURES).removesuffix(".jpg")
        found = re.fullmatch(FILE[instrument], name)
        if not found or url != f"{PICTURES}{name}.jpg":
            raise AgentMapError(f"{who}: an address has changed its form: {url}")
        run = {
            "maverick": lambda f: f["mission"],
            "mx7": lambda f: f["name_mission"],
            "heron": lambda f: f["folder_name"],
        }[instrument](f)
        if instrument != "heron" and found[1] != run:
            raise AgentMapError(f"{who}: {url} is not of mission {run}")
        names.append(name)
        runs.append(f"{instrument}/{run}" + (f"_{found[2]}" if instrument == "mx7" else ""))

    if instrument == "mx7":
        lon, lat, heading = number("longitude_deg"), number("latitude_deg"), number("heading_deg")
        t = number("gps_seconds_s") + GPS_EPOCH - LEAP_S
    elif instrument == "heron":
        lon, lat = from_greek_grid(number("x"), number("y"))
        heading, t = number("kappa"), number("timestamp")
    else:
        lon, lat = from_greek_grid(number("East"), number("North"))
        heading, t = 90 - number("Kappa") % 360, None
    place = degrees(lon, lat, BOX, who)
    if instrument != "heron":  # walks have too few pictures to tell
        inner = np.array([int(re.search(r"\d+$", n)[0]) for n in names])
        order = number("GPS_Time") if t is None else inner
        off = off_track(order, np.array(runs), lon, lat, heading)
        expected = 0 if instrument == "maverick" else 180
        if off is not None and abs((off - expected + 180) % 360 - 180) > 10:
            raise AgentMapError(f"{who}: headings are {off:.0f} degrees off the track, not {expected}")
    if t is None:
        when = np.full(len(names), NO_TIME, np.int64)
    else:
        when = (t * 1000).astype(np.int64)
        for name, s in zip(names, t.tolist(), strict=True):
            day = datetime.fromtimestamp(s, UTC).strftime("%Y%m%d")
            if day[2:] not in name:
                raise AgentMapError(f"{who}: {name} was not taken on {day}; the clock has changed")
    n = len(names)
    rows = pa.table(
        {
            "seq": text(runs, 24),
            **place,
            "t": when,
            "heading": tenths(heading, who),
            "accuracy": np.full(n, 65_535, np.uint16),
            "size": np.zeros(n, np.uint16),
            "kind": np.zeros(n, np.int32),
            "id": text(names, 40),
        }
    )
    kinds = one_kind(
        instance="gisservices.chania.gr",
        license="CC-BY-4.0",
        producer="Δήμος Χανίων (Municipality of Chania)",
        model={"maverick": "Maverick", "mx7": "MX7", "heron": "HERON"}[instrument],
        hfov=360,
        full=PICTURES + "{id}.jpg",
    )
    return rows, kinds


def fetch(pieces: Path, service: Service | None = None, page: int = PAGE) -> dict:
    """Every layer in pages by number, kept as pieces. What is there already is not asked for again."""
    from ..build import spool

    service = service or Service(URL, "chaniavec")
    pieces.mkdir(parents=True, exist_ok=True)
    began, counted, left_out = datetime.now(UTC).isoformat(timespec="seconds"), {}, 0
    for instrument, (layer, fields) in LAYERS.items():
        total, seen, first = service.hits(layer), 0, 0
        while seen < total:
            if first > 100 * page:
                raise AgentMapError(
                    f"Chania {instrument}: {total} pictures counted, only {seen} found by number"
                )
            note = pieces / f"{instrument}-{first:08d}.json"
            if not note.exists():
                body = service.ask(
                    layer,
                    outputFormat="application/json",
                    propertyName=",".join(fields),
                    cql_filter=f"id>={first} AND id<{first + page}",
                )
                found = [f["properties"] for f in json.loads(body)["features"]]
                kept = 0
                if found:
                    rows, kinds = normalize(found, instrument)
                    kept = len(rows)
                    if kept:
                        spool(rows, kinds, pieces, note.stem)
                note.write_text(json.dumps({"found": len(found), "kept": kept}))
            count = json.loads(note.read_text())
            seen += count["found"]
            left_out += count["found"] - count["kept"]
            first += page
        if seen != total:
            raise AgentMapError(f"Chania {instrument}: {total} pictures counted, {seen} received")
        counted[layer] = total
    return {"url": URL, "modified": began, "layers": counted, "without_picture": left_out}


def build(atlas: Path) -> dict:
    from ..build import join

    layer = Path(atlas) / NAME
    service = Service(URL, "chaniavec")
    upstream = fetch(layer / "pieces", service)
    print(f"{service.requests} requests, {service.received / 1e6:.1f} MB")
    about = {
        "source": NAME,
        "names": ["text", "text"],
        "upstream": upstream,
        "part": False,
        "license": "CC BY 4.0, https://creativecommons.org/licenses/by/4.0/",
        "attribution": "Δήμος Χανίων (Municipality of Chania), CC BY 4.0",
        # The source states no sizes: 40 random panoramas were opened on 25 December 2026, all of 8000 x 4000.
        "sampled_panorama_width": {"least": 8000, "opened": 40},
    }
    manifest = join(layer / "pieces", layer, about, 0)
    shutil.rmtree(layer / "pieces")
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("atlas", type=Path)
    m = build(p.parse_args().atlas)
    print(f"{m['pictures']:,} pictures, {m['bytes'] / 1e6:.1f} MB, {m['copies']:,} copies")
