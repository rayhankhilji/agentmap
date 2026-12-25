"""Panoramas of the City of Amsterdam: every street and canal, most years since 2016, 8000 x 4000 px. No key.

Every picture is already levelled and turned: its centre is true north and its horizon is the middle row. The
record's heading, pitch and roll are those of the *vehicle*, and applying them to the picture would tilt it.
Checked on 25 December 2026:

* Rendered flat views of pictures with a vehicle roll of 8.0 and -5.1 and a pitch of -7.6 degrees show upright
  walls and a centred horizon. The vehicle's own roof is what leans in them, and it shows the signs: roll is
  positive when the vehicle leans right, pitch when its nose is up, the same as ours.
* 15 pairs taken within 20 cm of each other by different vehicles and years, with headings up to 180 degrees
  apart, line up without any turn, within about 1 degree (one pair 4).
* The sun stands in the pictures at the azimuth computed from place and time.

Some of the listed pictures, mostly from April 2023, have no files (HTTP 404); `detail` leaves them out.
"""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from typing import Any

from agentmap.core import Camera, LatLon, Projection, Provenance, View

from ..net import WEEK, Net
from .base import Area, Found, discs, license_for

API = "https://api.data.amsterdam.nl/panorama/panoramas/"
BBOX = (4.7287, 52.2779, 5.1077, 52.4311)  # municipality including Weesp, from the national boundary register
MAX_ALL_YEARS = 5000
MAX_REQUESTS = 40
NEWEST_RADIUS_M = 250  # the service refuses `newest_in_range` for more
_PAGE = 1000

# Dataset "Kernregistratie Panoramabeelden": https://data.overheid.nl/dataset/jtwywakh0dstkg
LICENSE = license_for("CC-BY-4.0", "Gemeente Amsterdam")


class Amsterdam:
    name = "amsterdam"

    def __init__(self, net: Net):
        self.net = net

    def index(self, area: Area, since: date | None = None, until: date | None = None) -> Found:
        w, s, e, n = area.bbox()
        if e < BBOX[0] or w > BBOX[2] or n < BBOX[1] or s > BBOX[3]:
            return Found(source=self.name)
        # Local days against times in UTC: a day more on both sides, and the caller compares exactly.
        days = {}
        if since:
            days["timestamp_after"] = str(since - timedelta(days=1))
        if until and until < date.max - timedelta(days=2):
            days["timestamp_before"] = str(until + timedelta(days=2))
        first = self._page(area, 1, **days)
        total, problem = first["count"], None
        pages = [first]
        if total <= MAX_ALL_YEARS:
            pages += [self._page(area, page, **days) for page in range(2, math.ceil(total / _PAGE) + 1)]
        else:
            # A city block holds thousands, so the nearest ones of all years would leave most of the area empty.
            problem = f"Amsterdam has {total} panoramas here; only the newest at each spot are listed"
            todo = [(disc, 1) for disc in discs(area, NEWEST_RADIUS_M)]
            pages = []
            while todo and len(pages) < MAX_REQUESTS:
                disc, page = todo.pop(0)
                pages.append(self._page(disc, page, newest_in_range="true", **days))
                if pages[-1]["count"] > page * _PAGE:
                    todo.insert(0, (disc, page + 1))
            problem += ", and only near the centre." if todo else "."
            problem += " A smaller area lists all years."
        views = {}
        for page in pages:
            for view in map(self._view, page["_embedded"]["panoramas"]):
                if view and area.contains(view.camera.position.lat, view.camera.position.lon):
                    views[view.id] = view
        return Found(source=self.name, views=list(views.values()), complete=problem is None, problem=problem)

    def _page(self, area: Area, page: int, **more: str) -> dict[str, Any]:
        params = {
            "near": f"{area.center.lon:.7f},{area.center.lat:.7f}",
            "radius": area.radius_m,
            "srid": 4326,
            "page_size": _PAGE,
            "page": page,
        }
        return self.net.json(API, params=params | more, max_age=WEEK)

    def _view(self, p: dict[str, Any]) -> View | None:
        if p["mission_type"] == "dp":  # a single test picture, taken inside an office
            return None
        lon, lat, alt = p["geometry"]["coordinates"]
        sequence, _, index = p["pano_id"].rpartition("_")
        vehicle = (p["heading"], p["pitch"], p["roll"])
        if vehicle == (0, 0, 0):  # the "recording_" series does not record them
            vehicle = (None, None, None)
        links = p["_links"]
        sizes = ((2000, "small"), (4000, "medium"), (8000, "full"))
        renditions = [{"width": w, "url": links[f"equirectangular_{size}"]["href"]} for w, size in sizes]
        return View(
            id=f"{self.name}:{p['pano_id']}",
            camera=Camera(
                # Metres above the WGS84 ellipsoid: boats on the canals, which lie at about -0.4 m NAP, are at
                # 43 to 46, and the ellipsoid is some 43 m below NAP here. Series since late 2024 carry 0.0.
                position=LatLon(lat=lat, lon=lon, alt=alt or None),
                heading=0,
                pitch=0,
                roll=0,
                projection=Projection.EQUIRECTANGULAR,
                hfov=360,
            ),
            provenance=Provenance(
                source=self.name,
                source_id=p["pano_id"],
                url=links["self"]["href"],
                license=LICENSE,
                captured_at=datetime.fromisoformat(p["timestamp"]),
            ),
            width=8000,
            height=4000,
            remote_url=renditions[-1]["url"],
            extra={
                "sequence": sequence,
                "index": int(index),
                "density": 8000 / 360,
                "producer": "Gemeente Amsterdam",
                "vehicle_heading": None if vehicle[0] is None else vehicle[0] % 360,
                "vehicle_pitch": vehicle[1],
                "vehicle_roll": vehicle[2],
                "on_water": p["surface_type"] == "W",
                "preview": links["cubic_img_preview"]["href"],
                "renditions": renditions,
            },
        )

    def detail(self, views: list[View]) -> list[View]:
        """The index already holds every field; what is left to find out is whether the files exist."""
        views = [v if "preview" in v.extra else self._by_id(v.provenance.source_id) for v in views]
        views = [v for v in views if v]
        with ThreadPoolExecutor(4) as pool:
            return [v for v, there in zip(views, pool.map(self._available, views), strict=True) if there]

    def _by_id(self, id: str) -> View | None:
        body = self.net.file(f"{API}{id}/", max_age=WEEK, missing_ok=True).read_bytes()
        return self._view(json.loads(body)) if body else None

    def _available(self, view: View) -> bool:
        # The preview is the smallest file and was missing exactly where the panorama was.
        file = self.net.file(view.extra["preview"], max_age=WEEK, suffix=".jpg", missing_ok=True)
        return file.stat().st_size > 0
