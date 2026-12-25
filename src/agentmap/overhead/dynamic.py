"""Archives that must be asked: what they hold at a point changes from week to week.

Each function takes a point and returns `Source`s that the ordinary readers can open.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, date, datetime, timedelta

import numpy as np

from agentmap.core import AgentMapError, LatLon, License, http

from . import proj
from .cog import Cog
from .model import Access, Source, Terms
from .net import client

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


def events(at: LatLon) -> list[Source]:
    """OpenAerialMap (drones, aircraft, satellites) and the disaster releases of Maxar, Vantor and Planet."""
    body = {
        "collections": ["openaerialmap", "maxar-opendata", "vantor-opendata", "planet-opendata"],
        "intersects": {"type": "Point", "coordinates": [at.lon, at.lat]},
        "limit": 200,
    }
    found = []
    for f in _search(EVENTS, body, 7):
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
            continue
        if p.get("oam:product_type") in ("elevation", "pseudocolor", "multispectral"):
            continue
        by = p.get("oam:producer_name") or "unknown"
        url, share_alike, commercial = _CC[id]
        programme = {
            "openaerialmap": "OpenAerialMap",
            "maxar-opendata": "Maxar Open Data Program",
            "vantor-opendata": "Vantor Open Data Program",
            "planet-opendata": "Planet disaster data",
        }[f["collection"]]
        platform = p.get("oam:platform_type")
        found.append(
            Source(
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
        )
    return found


# Sentinel-2 scene classes in which the ground is not seen: no data, defects, cloud shadow, clouds, cirrus.
_HIDDEN = (0, 1, 3, 8, 9, 10)


def sentinel2(
    at: LatLon, reach_m: float = 1500, since: date | None = None, until: date | None = None, most: int = 1
) -> list[Source]:
    """The newest Sentinel-2 pictures without a cloud over the place, 10 m per pixel: the floor for all land."""
    end = min(until or date.today(), date.today())
    found: list[Source] = []
    for years, cloud in ((1, 10), (3, 60), (12, 95)):
        start = max(since or date(2015, 6, 1), end - timedelta(days=365 * years))
        body = {
            "collections": ["sentinel-2-l2a"],
            "intersects": {"type": "Point", "coordinates": [at.lon, at.lat]},
            "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z",
            "query": {"eo:cloud_cover": {"lt": cloud}},
            "sortby": [{"field": "properties.datetime", "direction": "desc"}],
            "limit": 25,
        }
        tried = 0
        for f in _search(SENTINEL, body, 1):
            if tried >= 8 or len(found) >= most:
                break
            tried += 1
            p, assets = f["properties"], f["assets"]
            if (
                "visual" not in assets
                or "scl" not in assets
                or not _clear(_https(assets["scl"]["href"]), at, reach_m)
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
                    access=Access(kind="cog", url=_https(assets["visual"]["href"])),
                    tests=[(at.lat, at.lon)],
                )
            )
        if len(found) >= most:
            break
    return found


def _clear(url: str, at: LatLon, reach_m: float) -> bool:
    try:
        f = Cog(url)
        x, y = proj.project(f.epsg, at.lat, at.lon)
        got = f.window(x - reach_m, y - reach_m, x + reach_m, y + reach_m, 20)
    except AgentMapError:
        return False
    # A place at the edge of a tile is whole in the neighbouring one.
    if got is None or got[0].shape[0] * got[0].shape[1] < 0.95 * (reach_m / 10) ** 2:
        return False
    return float(np.isin(got[0][..., 0], _HIDDEN).mean()) < 0.02


def now() -> datetime:
    return datetime.now(UTC)
