"""KartaView (formerly OpenStreetCam): crowd-sourced drives, thin but worldwide. No key.

Checked live on 24 December 2026 against Paris, Berlin, Cluj, Detroit, New York and Jakarta:

* `headers` is the direction the device recorded, -180 to 180 in older uploads; the site's own code calls it
  "originalHeading". It is a phone compass, often 10 to 20 degrees off. `heading` is "calculatedHeading":
  the direction to the next photo, whatever the camera pointed at. 270 there means the device did not move and
  0 that nothing was calculated. Only `headers` is reported as the heading; the other is
  `extra["track_heading"]`, which equals the view direction only if the camera looked along the road.
* The storageN.openstreetcam.org hosts did not answer; the same files come from cdn.kartaview.org. A good part
  of the older ones is gone there too (HTTP 500). Drives are lost whole: in 11 drives sampled, all photos tried
  were there or none. So one or two thumbnails decide about a drive, and lost ones are not listed.
* Around a point the API lists one photo of each drive, and not always the nearest: 1 near a sparse test
  point, where the drive itself has 48 within 500 m. So the area query only finds the drives; their photos come
  from the drive, which is listed in order, 150 a page, about 2 s each.
* Without a token 100 requests an hour are allowed, 1,000 with one: https://kartaview.org/doc, in the questions and
  answers, which a script draws. No header shows it. See `budget`.
* What `visibility: private` means is not documented. 14 of the 15 seen were unblurred ("ORIGINAL"). They are
  left out, as is everything that is archived or not through the blurring step yet.
"""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any

from agentmap.core import AgentMapError, Camera, LatLon, Projection, Provenance, View, distance

from .. import budget
from ..net import WEEK, Net
from .base import Area, Found, discs, license_for

API = "https://api.kartaview.org/2.0/photo/"
MAX_RADIUS_M = 500
MAX_REQUESTS = 20  # per area, of the 100 an hour that are allowed
MAX_DRIVES = 10  # of the most recent; Berlin has 298 within 500 m
_PAGE = 150

# "licensing the street images made available on KartaView [...] under Creative Commons Attribution-ShareAlike
# 4.0 International" and "We require that you use the credit [...]": https://kartaview.org/terms
LICENSE = license_for("CC-BY-SA-4.0", "© Grab and KartaView Contributors")


def _shared(area: Area) -> Area:
    """A slightly larger disc on a grid of about 200 m, so that a walk asks once and not at every step."""
    c = area.center
    snapped = LatLon(lat=round(c.lat / 0.002) * 0.002, lon=round(c.lon / 0.002) * 0.002)
    fits = distance(c, snapped) + area.radius_m <= MAX_RADIUS_M
    return Area(center=snapped, radius_m=MAX_RADIUS_M) if fits else area


def _known(value: Any) -> float | None:
    """The API writes 0 (sometimes -1 or nothing) for a number it does not have."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if number in (0, -1) else number


def _angle(value: Any) -> float | None:
    number = _known(value)
    return None if number is None else number % 360


class KartaView:
    name = "kartaview"

    def __init__(self, net: Net):
        self.net = net

    def index(self, area: Area) -> Found:
        views: dict[str, View] = {}
        problem = None
        todo = [(disc, 1) for disc in discs(_shared(area), MAX_RADIUS_M)]
        asked = 0
        seeds: dict[str, set[int]] = {}
        newest: dict[str, str] = {}
        while todo and problem is None:
            if asked == MAX_REQUESTS:
                problem = (
                    f"KartaView was asked {asked} times and still had more; of 100 an hour no more are spent on one list, "
                    "so photos are missing, mostly far from the centre. A smaller area is answered fully."
                )
                break
            disc, page = todo.pop(0)
            try:
                result = self._page(disc, page)
            except AgentMapError as e:
                if not asked:
                    raise
                problem = f"KartaView stopped answering after {asked} requests: {e}"
                break
            asked += 1
            for photo in result.get("data") or []:
                drive = photo["sequenceId"]
                seeds.setdefault(drive, set()).add(int(photo["sequenceIndex"]) // _PAGE + 1)
                newest[drive] = max(newest.get(drive, ""), photo.get("shotDate") or "")
                if area.contains(float(photo["lat"]), float(photo["lng"])):
                    view = self._view(photo)
                    if view:
                        views[view.id] = view
            if result.get("hasMoreData"):
                todo.insert(0, (disc, page + 1))
        drives = sorted(seeds, key=lambda d: newest[d], reverse=True)[:MAX_DRIVES]
        if problem is None and drives:
            with ThreadPoolExecutor(4) as pool:
                parts = list(pool.map(lambda d: self._drive(area, d, seeds[d]), drives))
            for drive, (part, _) in zip(drives, parts, strict=True):
                if part is None:
                    views = {k: v for k, v in views.items() if v.extra["sequence"] != drive}
                else:
                    views |= {v.id: v for v in part}
            problem = next((p for _, p in parts if p), None)
            if len(seeds) > len(drives) and not problem:
                problem = (
                    f"KartaView has {len(seeds)} drives here; the {len(drives)} most recent were read in full, "
                    "of the others one photo each."
                )
        return Found(source=self.name, views=list(views.values()), complete=problem is None, problem=problem)

    def _drive(self, area: Area, drive: str, pages: set[int]) -> tuple[list[View] | None, str | None]:
        """A drive's photos in the area, None if its files are lost: from the pages known to be near outwards, while photos stay near.

        A drive that leaves and comes back much later is seen again only if the area query named that part too.
        """
        near = Area(center=area.center, radius_m=max(area.radius_m, MAX_RADIUS_M) + 200)
        views: list[View] = []
        todo, seen = sorted(pages), set()
        while todo and len(seen) < 6:
            page = todo.pop(0)
            seen.add(page)
            params = {"sequenceId": drive, "itemsPerPage": _PAGE, "page": page}
            try:
                result = (
                    self.net.json(API, params=params, max_age=WEEK, keep=budget.DRIVE).get("result") or {}
                )
            except AgentMapError as e:
                return views, f"KartaView stopped answering within a drive: {e}"
            photos = result.get("data") or []
            if not photos:
                continue
            inside = [near.contains(float(p["lat"]), float(p["lng"])) for p in photos]
            for p in photos:
                if area.contains(float(p["lat"]), float(p["lng"])):
                    view = self._view(p)
                    if view:
                        views.append(view)
            if inside[0] and page > 1 and page - 1 not in seen:
                todo.append(page - 1)
            if inside[-1] and result.get("hasMoreData") and page + 1 not in seen:
                todo.append(page + 1)
        if views and self._gone(drive, views):
            return None, None
        return views, "a KartaView drive goes on beyond what was read" if todo else None

    def _gone(self, drive: str, views: list[View]) -> bool:
        """Whether the files of a drive are lost. They are lost whole, so one or two tell, and that is remembered."""
        marks = {
            gone: self.net.root / f"kartaview-{name}" / drive
            for gone, name in ((True, "lost"), (False, "kept"))
        }
        for gone, mark in marks.items():
            if mark.exists() and time.time() - mark.stat().st_mtime < 4 * WEEK:
                return gone
        try:
            gone = not any(
                self._available(v) for v in {v.id: v for v in (views[0], views[len(views) // 2])}.values()
            )
        except AgentMapError:  # not an answer about the file
            return False
        marks[gone].parent.mkdir(parents=True, exist_ok=True)
        marks[gone].touch()
        return gone

    def hfov(self, drive: str) -> float | None:
        """Horizontal field of view the phone reported for a whole drive."""
        try:
            found = (
                self.net.json(f"{API.removesuffix('photo/')}sequence/{drive}", keep=budget.PROBE).get(
                    "result"
                )
                or {}
            )
        except AgentMapError:
            return None
        return _known(((found.get("data") or {}).get("cameraParameters") or {}).get("hFoV"))

    def _page(self, disc: Area, page: int) -> dict[str, Any]:
        params = {
            "lat": f"{disc.center.lat:.6f}",
            "lng": f"{disc.center.lon:.6f}",
            "radius": math.ceil(disc.radius_m),
            "itemsPerPage": _PAGE,
            "page": page,
        }
        return self.net.json(API, params=params, max_age=WEEK, keep=budget.LIST).get("result") or {}

    def _view(self, p: dict[str, Any]) -> View | None:
        """None for a photo that is not meant for the public or whose geometry is unknown."""
        if (
            p["visibility"] != "public"
            or p["status"] != "active"
            or p["autoImgProcessingStatus"] != "FINISHED"
        ):
            return None
        width, height = int(p["width"]) or None, int(p["height"]) or None
        full = p["imageProcUrl"]
        if p["projection"] == "SPHERE" and p["isUnwrapped"] == "1":
            # The recorded size and the smaller files are those of a flat crop from the middle of the panorama.
            # The full file is the panorama, 13000 x 6500 in every case seen, but the record does not say so.
            pano, width, height, renditions = True, None, None, []
        elif p["projection"] == "PLANE":
            pano, renditions = False, []
            # Widths measured on landscape files only.
            if width and height and width >= height:
                renditions = [
                    {"width": w, "url": p[key]}
                    for w, key in ((200, "imageThUrl"), (1280, "imageLthUrl"))
                    if w < width
                ]
        else:
            return None
        renditions.append({"width": width, "url": full})
        track = _angle(p["heading"])
        return View(
            id=f"{self.name}:{p['id']}",
            camera=Camera(
                position=LatLon(lat=float(p["lat"]), lon=float(p["lng"])),
                position_error_m=_known(p["gpsAccuracy"]),
                heading=_angle(p["headers"]),
                projection=Projection.EQUIRECTANGULAR if pano else Projection.PERSPECTIVE,
                hfov=360 if pano else _known(p["fieldOfView"]),
            ),
            provenance=Provenance(
                source=self.name,
                source_id=p["id"],
                url=f"https://kartaview.org/details/{p['sequenceId']}/{p['sequenceIndex']}/track-info",
                license=LICENSE,
                # The device's local time. The record has no time zone, so none is claimed.
                captured_at=datetime.fromisoformat(p["shotDate"]) if p.get("shotDate") else None,
            ),
            width=width,
            height=height,
            remote_url=full,
            extra={
                "sequence": p["sequenceId"],
                "index": int(p["sequenceIndex"]),
                "track_heading": None if track == 270 else track,
                "thumbnail": p["imageThUrl"],
                "renditions": renditions,
            },
        )

    def detail(self, views: list[View]) -> list[View]:
        """The index already holds every field; what is left to find out is whether the files still exist."""
        views = [v if "sequence" in v.extra else self._by_id(v.provenance.source_id) for v in views]
        views = [v for v in views if v]
        drives: dict[str, list[View]] = {}
        for v in views:
            drives.setdefault(v.extra["sequence"], []).append(v)
        with ThreadPoolExecutor(4) as pool:
            gone = dict(zip(drives, pool.map(lambda d: self._gone(d, drives[d]), drives), strict=True))
        return [v for v in views if not gone[v.extra["sequence"]]]

    def _by_id(self, id: str) -> View | None:
        found = self.net.json(f"{API}{id}", max_age=WEEK).get("result") or {}
        return self._view(found["data"]) if found.get("data") else None

    def _available(self, view: View) -> bool:
        try:
            file = self.net.file(
                view.extra["thumbnail"], max_age=WEEK, suffix=".jpg", missing_ok=True, keep=budget.DRIVE
            )
        except AgentMapError as e:
            if "HTTP 500" in str(e):  # what the image server answers for a file it lost
                return False
            raise
        return file.stat().st_size > 0
