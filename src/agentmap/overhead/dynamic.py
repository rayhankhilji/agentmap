"""Archives that must be asked: what they hold at a point changes from week to week.

Each function takes a point and returns `Source`s that the ordinary readers can open.
"""

from __future__ import annotations

import functools
import gzip
import json
import lzma
import math
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from importlib.resources import files

import numpy as np

from agentmap.core import AgentMapError, LatLon, License, http

from . import proj
from .cog import Cog
from .model import Access, Source, Terms
from .net import client, get

EVENTS = "https://api.imagery.hotosm.org/stac/search"
SENTINEL = "https://earth-search.aws.element84.com/v1/search"

_CC = {
    "CC-BY-4.0": ("https://creativecommons.org/licenses/by/4.0/", False, True),
    "CC-BY-SA-4.0": ("https://creativecommons.org/licenses/by-sa/4.0/", True, True),
    "CC-BY-NC-4.0": ("https://creativecommons.org/licenses/by-nc/4.0/", False, False),
}
COPERNICUS = License(
    id="Copernicus-Sentinel",
    url="https://sentinel.esa.int/documents/247904/690755/Sentinel_Data_Legal_Notice",
    attribution="Contains modified Copernicus Sentinel data",
    commercial=True,
    derivatives=True,
)


def _search(url: str, body: dict, days: float) -> list[dict]:
    raw = http.get(
        url,
        data=json.dumps(body, sort_keys=True),
        headers={"Content-Type": "application/json"},
        max_age_s=days * http.DAY,
        client=client(),
    )
    return json.loads(raw)["features"]


def _https(href: str) -> str:
    m = re.match(r"s3://([^/]+)/(.*)", href)
    return f"https://{m[1]}.s3.amazonaws.com/{m[2]}" if m else href


def _day(p: dict) -> str | None:
    """The day of capture; None where the archive holds something impossible."""
    for key in ("end_datetime", "datetime", "start_datetime"):
        text = p.get(key)
        if text and "1930" < text[:4] and text[:10] <= f"{date.today() + timedelta(1)}":
            return text[:10]
    return None


_SATELLITES = r"digital ?globe|maxar|vantor|vantur|planet( lab|$)"
_AGENCIES = (
    r"denver regional council|intendencia de montevideo|phillidar|code for kusatsu|parks canada|city of kokomo|"
    r"comune di trento|\bigac\b|rochester institute of tech|civil air patrol|\binpe\b|conida|\besa\b|\bnasa\b|usgs"
)
_DRONES = (
    r"ebee|\bdji|mavic|phantom|\bm3[em]\b|drone|sensefly|parrot|\bfc\d{3,4}|wingtra|sony|p1\b|l1d|hasselblad"
)
_COPIED = r"google|\bbing\b|\besri\b|mapbox|yandex|nearmap|pl[eé]iades|airbus|cnes|\bspot ?[67]?\b|kompsat|superview|jilin"


def credible(platform: str | None, by: str, gsd: float, instruments: str = "", title: str = "") -> bool:
    """Whether the uploader of an OpenAerialMap picture can be its maker, so that the licence they gave is worth something.

    A drone at drone resolution can be anybody's. Aircraft and satellites need an agency or the operator under its own
    name, at a resolution that they fly: 15 cm "from a satellite" is a firm's sharpened product, whoever uploaded it."""
    if re.search(_COPIED, f"{by} {instruments} {title}", re.I):
        return False
    space = re.search(
        r"world ?view|\bwv ?\d|geo ?eye|\bge ?-?0?1\b|quickbird|rapideye|planetscope|skysat",
        instruments,
        re.I,
    )
    if re.search(_SATELLITES, by, re.I):
        return gsd >= 0.29
    if space:
        return False
    if platform in ("uav", "kite", "balloon") or re.search(_DRONES, instruments, re.I):
        return gsd <= 0.3
    if not re.search(_AGENCIES, by, re.I):
        return False
    return gsd >= (0.04 if platform == "aircraft" else 0.29)


def events(at: LatLon) -> list[Source]:
    """OpenAerialMap (drones, aircraft, satellites) and the disaster releases of Maxar, Vantor and Planet."""
    body = {
        "collections": ["openaerialmap", "maxar-opendata", "vantor-opendata", "planet-opendata"],
        "intersects": {"type": "Point", "coordinates": [at.lon, at.lat]},
        "limit": 200,
    }
    return [s for f in _search(EVENTS, body, 7) if (s := _event(f, at))]


def outlines() -> list[dict]:
    """Every picture that `events` can offer, as of `read`: the outline and what `_event` says of it.

    `box`: only the corners of the picture are known, not its shape. A picture in several pieces has several rows.
    The outline is the uploader's, and a picture can be empty towards its edges: a claim, not a proof."""
    raw = (files(__package__) / "events.json.gz").read_bytes()
    keys = ("geometry", "gsd_m", "captured", "kind", "license", "commercial", "programme", "box")
    rows = [dict(zip(keys, r, strict=True)) for r in json.loads(gzip.decompress(raw))["rows"]]
    return [{**r, "geometry": {"type": "Polygon", "coordinates": [r["geometry"]]}} for r in rows]


def _event(f: dict, at: LatLon) -> Source | None:
    """One record as a source, None if it is no picture that may be offered."""
    p, assets = f["properties"], f.get("assets") or {}
    # Maxar states one licence for its whole programme, not in every record.
    id = p.get("license") or ("CC-BY-NC-4.0" if f["collection"] == "maxar-opendata" else None)
    asset = assets.get("visual") or next(
        (
            a
            for a in assets.values()
            if "tiff" in (a.get("type") or "") and "original" not in a.get("roles", [])
        ),
        None,
    )
    w, s, e, n = f["bbox"]
    gsd = p.get("gsd") or 0
    # Some uploads give the size in degrees, or cover half the world by mistake.
    if id not in _CC or not asset or not 0.005 <= gsd <= 60 or e - w > 5 or n - s > 5:
        return None
    if p.get("oam:product_type") in ("elevation", "pseudocolor", "multispectral"):
        return None
    by = p.get("oam:producer_name") or "unknown"
    told = " ".join(p.get("instruments") or []), p.get("title") or ""
    if f["collection"] == "openaerialmap" and not credible(p.get("oam:platform_type"), by, gsd, *told):
        return None
    # Satellite firms release pictures without commercial use; volunteers often label the copies otherwise.
    if re.search(_SATELLITES, by, re.I):
        id = "CC-BY-NC-4.0"
    url, share_alike, commercial = _CC[id]
    programme = {
        "openaerialmap": "OpenAerialMap",
        "maxar-opendata": "Maxar Open Data Program",
        "vantor-opendata": "Vantor Open Data Program",
        "planet-opendata": "Planet disaster data",
    }[f["collection"]]
    platform = p.get("oam:platform_type")
    return Source(
        id=re.sub(r"[^a-z0-9]+", "-", f"{f['collection']}-{f['id']}".lower()).strip("-"),
        name=programme,
        publisher=by,
        area={"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]},
        gsd_m=round(gsd, 3),
        captured=_day(p),
        kind={"satellite": "satellite", "aircraft": "aerial"}.get(platform, "drone"),
        license=License(
            id=id,
            url=url,
            attribution=f"{by} / {programme}",
            share_alike=share_alike,
            commercial=commercial,
            derivatives=True,
        ),
        terms=Terms(url=url, quote=id, read=date(2026, 12, 25), store=True),
        access=Access(kind="cog", url=_https(asset["href"])),
        tests=[(at.lat, at.lon)],
        notes=json.dumps({k: v for k, v in p.items() if k.startswith("view:")})
        if "view:sun_azimuth" in p
        else None,
    )


# Sentinel-2 scene classes in which the ground is not seen: no data, defects, cloud shadow, clouds, cirrus.
_HIDDEN = (0, 1, 3, 8, 9, 10)


def sentinel2(
    at: LatLon, reach_m: float = 1500, since: date | None = None, until: date | None = None, most: int = 1
) -> list[Source]:
    """Recent Sentinel-2 pictures with light on the ground and no cloud, 10 m per pixel: the floor for all land.

    The very newest is often a snowed-in or nearly black winter scene, so half a year of age weighs as much as
    ten degrees of missing sun, and snow is taken only when a year has nothing else.
    """
    end = min(until or date.today(), date.today())
    found: list[Source] = []
    for years, cloud, snow in ((1, 15, False), (1, 40, True), (3, 60, True), (12, 95, True)):
        start = max(since or date(2015, 6, 1), end - timedelta(days=365 * years))
        body = {
            "collections": ["sentinel-2-l2a"],
            "intersects": {"type": "Point", "coordinates": [at.lon, at.lat]},
            "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z",
            "query": {"eo:cloud_cover": {"lt": cloud}},
            "sortby": [{"field": "properties.datetime", "direction": "desc"}],
            "limit": 80,
        }

        def order(f: dict) -> float:
            p = f["properties"]
            age = (end - date.fromisoformat(p["datetime"][:10])).days / 182
            return age + max(0.0, 35 - (p.get("view:sun_elevation") or 35)) / 10

        tried = 0
        for f in sorted(_search(SENTINEL, body, 1), key=order):
            if tried >= 8 or len(found) >= most:
                break
            tried += 1
            p, assets = f["properties"], f["assets"]
            if (
                "red" not in assets
                or "scl" not in assets
                or not _clear(_https(assets["scl"]["href"]), at, reach_m, snow)
            ):
                continue
            # The day the picture was taken is a fact of the picture, so it is part of the id.
            found.append(
                Source(
                    id="sentinel-2-" + p["datetime"][:10],
                    name="Sentinel-2",
                    publisher="European Union, Copernicus programme",
                    area=f["geometry"],
                    gsd_m=10,
                    captured=p["datetime"][:10],
                    kind="satellite",
                    license=COPERNICUS.model_copy(
                        update={
                            "attribution": f"Contains modified Copernicus Sentinel data {p['datetime'][:4]}"
                        }
                    ),
                    terms=Terms(
                        url=COPERNICUS.url,
                        quote="free, full and open",
                        read=date(2026, 12, 25),
                        store=True,
                    ),
                    access=Access(
                        kind="custom",
                        reader="reflectance",
                        url=_https(assets["red"]["href"]),
                        params={
                            "green": _https(assets["green"]["href"]),
                            "blue": _https(assets["blue"]["href"]),
                            "offset": "0" if p.get("earthsearch:boa_offset_applied", True) else "-1000",
                        },
                    ),
                    tests=[(at.lat, at.lon)],
                )
            )
        if len(found) >= most:
            break
    return found


def _clear(url: str, at: LatLon, reach_m: float, snow: bool = True) -> bool:
    try:
        f = Cog(url)
        x, y = proj.project(f.epsg, at.lat, at.lon)
        got = f.window(x - reach_m, y - reach_m, x + reach_m, y + reach_m, 20)
    except AgentMapError:
        return False
    # A place at the edge of a tile is whole in the neighbouring one.
    if got is None or got[0].shape[0] * got[0].shape[1] < 0.95 * (reach_m / 10) ** 2:
        return False
    classes = got[0][..., 0]
    if not snow and float((classes == 11).mean()) > 0.1:
        return False
    return float(np.isin(classes, _HIDDEN).mean()) < 0.02


def reflectance(a: Access, w):
    """Sentinel-2 from its measured reflectance. The ready-made colour file burns out over deserts and white roofs."""
    from .readers import Raster

    def band(url: str):
        f = Cog(url)
        k = proj.units_per_metre(f.epsg, w.center.lat, w.center.lon)
        return f.epsg, f.window(*w.box(f.epsg), w.step * k)

    with ThreadPoolExecutor(3) as pool:
        bands = list(pool.map(band, (a.url, a.params["green"], a.params["blue"])))
    if any(b is None for _, b in bands):
        raise AgentMapError("the file does not reach this place")
    epsg, (first, valid, left, top, sx, sy) = bands[0]
    v = np.concatenate([b[0].astype(np.float32) for _, b in bands], 2)
    valid = valid & (v > 0).all(2)
    v = np.clip((v + float(a.params["offset"])) / 10_000, 0, None)
    return Raster(tone(v, 0.55), valid, epsg, left, top, sx, sy)


def tone(v: np.ndarray, white: float) -> np.ndarray:
    """Reflectance to a picture: one fixed curve for all places, so that two pictures can be compared.

    Dark ground is lifted, and what is brighter than `white` still keeps its shape.
    """
    v = v / white
    v = v * (1 + v / 2.25) / (1 + v)  # rolls off towards white instead of clipping
    return (np.clip(v / 0.7222, 0, 1) ** (1 / 2.0) * 255 + 0.5).astype(np.uint8)


# ---- Satellogic EarthView: 1 m, 2022, three million scattered tiles -----------------------------------------

EARTHVIEW = "https://satellogic-earthview.s3.us-west-2.amazonaws.com/"
TILE = 384


@functools.cache
def _earthview() -> dict[str, np.ndarray]:
    """UTM zone -> upper left corners of its tiles, sorted by easting and northing."""
    raw = lzma.decompress((files(__package__) / "satellogic.xz").read_bytes())
    head, _, body = raw.partition(b"\n\n")
    zones = [(z, int(n)) for z, n in (line.split() for line in head.decode().splitlines())]
    total = sum(n for _, n in zones)
    steps = np.frombuffer(body, np.uint8).reshape(2, 4, total).transpose(0, 2, 1).copy().view("<i4")[..., 0]
    out, i = {}, 0
    for zone, n in zones:
        out[zone] = np.cumsum(steps[:, i : i + n], axis=1).T
        i += n
    return out


def _tiles_in(zone: str, left: float, bottom: float, right: float, top: float) -> list[tuple[int, int]]:
    corners = _earthview().get(zone)
    if corners is None:
        return []
    a, b = np.searchsorted(corners[:, 0], (left - TILE, right))
    near = corners[a : b + 1]
    hit = (
        (near[:, 0] < right) & (near[:, 0] + TILE > left) & (near[:, 1] > bottom) & (near[:, 1] - TILE < top)
    )
    return [(int(x), int(y)) for x, y in near[hit]]


def _zone(at: LatLon) -> tuple[str, int]:
    epsg = proj.utm(at.lat, at.lon)
    return f"{epsg % 100:02d}{'N' if at.lat >= 0 else 'S'}", epsg


def _days(zone: str, tile: tuple[int, int]) -> dict[str, str]:
    """Day -> address of the colour file of one tile."""
    region = f"data/json/zone={zone}/region={tile[0]}_{tile[1]}/"
    raw = get(EARTHVIEW, {"list-type": "2", "prefix": region}).decode()
    found = {}
    for key in re.findall(r"<Key>([^<]+_metadata\.json)</Key>", raw):
        day = re.search(r"date=(\d{4}-\d\d-\d\d)", key)
        if day:
            path = key.replace("data/json", "data/tif", 1).replace("_metadata.json", "_VISUAL.tif")
            found[day[1]] = EARTHVIEW + path
    return found


def earthview(at: LatLon) -> list[Source]:
    """Satellogic EarthView, one source for each day on which it saw the point."""
    zone, epsg = _zone(at)
    x, y = (float(v) for v in proj.project(epsg, at.lat, at.lon))
    days = {d: u for t in _tiles_in(zone, x, y, x, y) for d, u in _days(zone, t).items()}
    url = "https://satellogic-earthview.s3.us-west-2.amazonaws.com/stac/catalog.json"
    d = 0.004
    ring = [(-d, -d), (d, -d), (d, d), (-d, d), (-d, -d)]
    return [
        Source(
            id=f"satellogic-{day}",
            name="Satellogic EarthView",
            publisher="Satellogic",
            area={"type": "Polygon", "coordinates": [[[at.lon + i, at.lat + j] for i, j in ring]]},
            gsd_m=1.0,
            captured=day,
            kind="satellite",
            license=License(
                id="CC-BY-4.0",
                url=_CC["CC-BY-4.0"][0],
                attribution="Satellogic EarthView",
                commercial=True,
                derivatives=True,
            ),
            terms=Terms(
                url=url,
                quote="This dataset is licensed under CC BY 4.0.",
                read=date(2026, 12, 25),
                store=True,
            ),
            access=Access(
                kind="custom", reader="earthview_tiles", url=EARTHVIEW, params={"zone": zone, "day": day}
            ),
            tests=[(at.lat, at.lon)],
            notes=_angles(days[day]),
        )
        for day in sorted(days, reverse=True)
    ]


def _angles(picture: str) -> str | None:
    """Where the sun and the camera stood, for measuring heights from shadows."""
    try:
        raw = get(picture.replace("data/tif", "data/json", 1).replace("_VISUAL.tif", "_metadata.json"))
        p = json.loads(raw)["properties"]
    except (AgentMapError, ValueError, KeyError):
        return None
    return json.dumps({k: v for k, v in p.items() if k.startswith("view:")} | {"datetime": p.get("datetime")})


def earthview_tiles(a: Access, w):
    """The tiles of one day under a window, put together."""
    from .readers import Raster

    zone, day = a.params["zone"], a.params["day"]
    epsg = (32600 if zone[2] == "N" else 32700) + int(zone[:2])
    left, bottom, right, top = w.box(epsg)
    wanted = _tiles_in(zone, left, bottom, right, top)
    if len(wanted) > 150:
        raise AgentMapError("read in pictures of up to about 4 km")
    step = max(1.0, 2.0 ** math.floor(math.log2(max(w.step, 1))))
    nx, ny = math.ceil((right - left) / step), math.ceil((top - bottom) / step)
    left, top = math.floor(left), math.ceil(top)
    rgb, valid = np.zeros((ny + 1, nx + 1, 3), np.uint8), np.zeros((ny + 1, nx + 1), bool)

    def load(tile):
        url = _days(zone, tile).get(day)
        return url and Cog(url).window(left, top - ny * step, left + nx * step, top, step)

    with ThreadPoolExecutor(8) as pool:
        for got in pool.map(load, wanted):
            if not got:
                continue
            pixels, ok, x, y, _, _ = got
            i, j = round((top - y) / step), round((x - left) / step)
            i, j = max(i, 0), max(j, 0)
            h, v = min(pixels.shape[0], ny + 1 - i), min(pixels.shape[1], nx + 1 - j)
            if h <= 0 or v <= 0:
                continue
            new = ok[:h, :v] & ~valid[i : i + h, j : j + v]
            rgb[i : i + h, j : j + v][new] = pixels[:h, :v, :3][new]
            valid[i : i + h, j : j + v] |= new
    if not valid.any():
        raise AgentMapError("no tile of that day here")
    seen = np.clip(rgb - haze(rgb[valid]), 0, None) / 255
    return Raster(
        (np.clip(seen * 1.7, 0, 1) ** 0.75 * 255).astype(np.uint8), valid, epsg, left, top, step, step
    )


def haze(pixels: np.ndarray) -> np.ndarray:
    """Light that the air adds to each colour. Shadows are close to black; what they show of blue is air."""
    r, g, b = np.percentile(pixels, 0.5, axis=0)
    grey = 0.4 * min(r, g, b)
    return np.array(
        [grey, grey + 0.7 * np.clip(g - r, 0, 30), grey + 0.7 * np.clip(b - r, 0, 80)], np.float32
    )
