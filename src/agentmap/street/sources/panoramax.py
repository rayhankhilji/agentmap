"""Panoramax: a federation of open street-level imagery, strongest in France. No key.

The vector tiles list every picture of a tile in one request, so they serve as the index; the STAC search
by id gives licence, exact pose and files for the pictures that are actually used. That is also what the
service asks for: no crawling of the search endpoint.
"""

from __future__ import annotations

import math
import threading
from datetime import datetime
from fractions import Fraction
from typing import Any

from agentmap.core import AgentMapError, Camera, LatLon, Projection, Provenance, View

from .. import mvt
from ..net import WEEK, Net
from .base import UNKNOWN_LICENSE, Area, Found, license_for

API = "https://api.panoramax.xyz/api"
ZOOM = 15
_BATCH = 40


def _number(value: Any) -> float | None:
    try:
        return float(Fraction(str(value)))
    except (ValueError, ZeroDivisionError):
        return None


WRAPPED = 2**32 / 100  # a negative angle in hundredths, stored in EXIF without its sign


def direction(value: float | None) -> tuple[float | None, str | None]:
    """A recorded heading as 0 to 360, and a doubt if it was no such angle. Wrapped negative ones are put right."""
    if value is None or not math.isfinite(value):
        return None, None
    if abs(value - WRAPPED) <= 361:
        return (value - WRAPPED) % 360, None
    doubt = (
        None if -360 <= value <= 360 else f"its source states the heading {value:g}, which is no direction"
    )
    return value % 360, doubt


class Panoramax:
    name = "panoramax"

    def __init__(self, net: Net):
        self.net = net

    def _from_atlas(self, area: Area, wait: bool) -> Found | None:
        """From Agent Map's own index, which reads the weekly export Panoramax offers for this purpose.

        The first question about a region takes it some seconds. Unless told to wait, this one is then answered
        by the live service while the index goes on loading for the next.
        """
        if not self.net.live:
            return None
        got: list = []

        def ask() -> None:
            try:
                from agentmap import atlas

                got.append(atlas.open().near(area.center.lat, area.center.lon, area.radius_m))
            except (ImportError, AgentMapError):
                pass

        thread = threading.Thread(target=ask, daemon=True)
        thread.start()
        thread.join(None if wait else 0.8)
        if not got:
            return None
        views = [v for v in got[0].views() if v.provenance.source == self.name]
        return Found(source=self.name, views=views)

    def index(self, area: Area) -> Found:
        """The live tiles do not name licences, so with a condition on those the index has to answer."""
        if found := self._from_atlas(area, wait=self.net.no_share_alike):
            return found
        w, s, e, n = area.bbox()
        x0, y0 = mvt.tile_of(n, w, ZOOM)
        x1, y1 = mvt.tile_of(s, e, ZOOM)
        views: dict[str, View] = {}
        tiles = [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]
        urls = [f"{API}/map/{ZOOM}/{x}/{y}.mvt" for x, y in tiles]
        files = self.net.files(urls, max_age=WEEK, suffix=".mvt", missing_ok=True)
        for (x, y), file in zip(tiles, files, strict=True):
            for f in mvt.decode(file.read_bytes(), ZOOM, x, y, {"pictures"}, (w, s, e, n)):
                lon, lat = f.lines[0][0]
                if area.contains(lat, lon):
                    view = self._from_tile(f.properties, LatLon(lat=lat, lon=lon))
                    views[view.id] = view
        return Found(source=self.name, views=list(views.values()))

    def _from_tile(self, p: dict[str, Any], position: LatLon) -> View:
        pano = p.get("type") == "equirectangular"
        density = p.get("h_pixel_density")
        return View(
            id=f"panoramax:{p['id']}",
            camera=Camera(
                position=position,
                position_error_m=p.get("gps_accuracy"),
                heading=direction(p.get("heading"))[0],
                projection=Projection.EQUIRECTANGULAR if pano else Projection.PERSPECTIVE,
                hfov=360 if pano else None,
            ),
            provenance=Provenance(
                source=self.name,
                source_id=p["id"],
                url=f"https://api.panoramax.xyz/#focus=pic&pic={p['id']}",
                license=UNKNOWN_LICENSE,
                captured_at=datetime.fromisoformat(p["ts"]) if p.get("ts") else None,
            ),
            width=density * 360 if pano and density else None,
            extra={
                "sequence": p.get("first_sequence"),
                "density": density,
                "camera_model": p.get("model"),
            },
        )

    def detail(self, views: list[View]) -> list[View]:
        ids = [v.provenance.source_id for v in views]
        items: dict[str, dict] = {}
        for i in range(0, len(ids), _BATCH):
            chunk = sorted(ids[i : i + _BATCH])
            found = self.net.json(f"{API}/search", params={"ids": ",".join(chunk), "limit": len(chunk)})
            items |= {f["id"]: f for f in found["features"]}
        return [self._from_item(items[i]) for i in ids if i in items]

    def _from_item(self, item: dict[str, Any]) -> View:
        p, exif = item["properties"], item["properties"].get("exif") or {}
        optics = p.get("pers:interior_orientation") or {}
        width, height = optics.get("sensor_array_dimensions") or (None, None)
        fov = optics.get("field_of_view")
        pano = fov == 360
        lon, lat = item["geometry"]["coordinates"][:2]
        alt = _number(exif.get("Exif.GPSInfo.GPSAltitude"))

        # The catalogue rounds the heading to whole degrees, which is half a metre at 30 m. EXIF often has
        # the exact value; it is used when it agrees, because owners can correct the catalogue afterwards.
        heading, doubt = direction(p.get("view:azimuth"))
        exact, _ = direction(_number(exif.get("Exif.GPSInfo.GPSImgDirection")))
        if heading is not None and exact is not None and abs((exact - heading + 180) % 360 - 180) <= 1:
            heading = exact

        # Not every record names its producer; the providers list always does.
        names = [q["name"] for q in item.get("providers", []) if "producer" in q.get("roles", [])]
        producer = names[-1] if names else p.get("geovisio:producer")
        assets = item["assets"]
        renditions = [{"width": 500, "url": assets["thumb"]["href"]}]
        if width is None or width > 2048:
            renditions.append({"width": 2048, "url": assets["sd"]["href"]})
        renditions.append({"width": width, "url": assets["hd"]["href"]})
        web = f"https://api.panoramax.xyz/#focus=pic&pic={item['id']}"
        return View(
            id=f"panoramax:{item['id']}",
            camera=Camera(
                position=LatLon(lat=lat, lon=lon, alt=alt),
                position_error_m=p.get("quality:horizontal_accuracy"),
                heading=heading,
                pitch=p.get("pers:pitch"),
                roll=p.get("pers:roll"),
                projection=Projection.EQUIRECTANGULAR if pano else Projection.PERSPECTIVE,
                hfov=fov,
            ),
            provenance=Provenance(
                source=self.name,
                source_id=item["id"],
                url=web,
                license=license_for(p.get("license", "unknown"), f"{producer}, via Panoramax"),
                captured_at=datetime.fromisoformat(p["datetime"]) if p.get("datetime") else None,
            ),
            width=width,
            height=height,
            remote_url=assets["hd"]["href"],
            extra={
                "sequence": item.get("collection"),
                "index": p.get("geovisio:rank_in_collection"),
                "density": p.get("panoramax:horizontal_pixel_density"),
                "camera_model": optics.get("camera_model"),
                "producer": producer,
                "renditions": renditions,
            }
            | ({"heading_doubt": doubt} if doubt else {}),
        )
