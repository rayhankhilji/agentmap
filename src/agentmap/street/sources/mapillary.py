"""Mapillary: the largest open collection of street-level imagery, worldwide. Needs a free token.

UNPROVEN AGAINST THE REAL SERVICE. There was no token when this was written, so it follows the documentation
(https://www.mapillary.com/developer/api-documentation) and the requests and camera model of the official
viewer (https://github.com/mapillary/mapillary-js), and is tested on hand-made answers only. In particular the
documentation names the Authorization header for the Entity API and does not say whether the tile server
accepts it as well; the alternative, the token in the URL, is not used here because URLs end up in logs.

The token is read from MAPILLARY_TOKEN and travels only in that header, which `Net` neither stores nor reports.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import numpy as np

from agentmap.core import AgentMapError, Camera, LatLon, Projection, Provenance, View

from .. import mvt
from ..net import WEEK, Net
from .base import Area, Found, license_for

GRAPH = "https://graph.mapillary.com/images"
TILES = "https://tiles.mapillary.com/maps/vtp/mly1_public/2"
ZOOM = 14  # the only level with single images
HOUR = 3600
NO_TOKEN = (
    "Mapillary was not asked because MAPILLARY_TOKEN is not set; "
    "a free token comes from https://www.mapillary.com/dashboard/developers."
)
_BATCH = 40
_FIELDS = (
    "id,geometry,computed_geometry,altitude,computed_altitude,compass_angle,computed_compass_angle,"
    "computed_rotation,camera_type,camera_parameters,exif_orientation,width,height,is_pano,captured_at,sequence,"
    "creator,make,model,quality_score,thumb_256_url,thumb_1024_url,thumb_2048_url,thumb_original_url"
)
_PROJECTIONS = {
    "perspective": Projection.PERSPECTIVE,
    "fisheye": Projection.FISHEYE,
    "equirectangular": Projection.EQUIRECTANGULAR,
    "spherical": Projection.EQUIRECTANGULAR,
}
# How the stored pixels are turned to be shown upright, by EXIF orientation.
_TURNS = {3: math.pi, 6: math.pi / 2, 8: -math.pi / 2}


def _license(who: str):
    # "All images on Mapillary are shared under a CC-BY-SA license", version 4.0:
    # https://help.mapillary.com/hc/en-us/articles/115001770409-Licenses
    return license_for("CC-BY-SA-4.0", f"{who}, via Mapillary")


def pose(rotation: Sequence[float], orientation: int = 1) -> tuple[float, float, float] | None:
    """Heading, pitch and roll in degrees from `computed_rotation`.

    The vector's direction is the axis and its length the angle of the rotation from the world (east, north, up)
    to the camera (right, down, forward). None if the camera looks straight up or down, where heading and roll
    are the same thing. The zero vector, a camera nobody oriented, is such a case.
    """
    vector = np.asarray(rotation, dtype=float)
    angle = float(np.linalg.norm(vector))
    x, y, z = vector / angle if angle else (0.0, 0.0, 1.0)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    to_camera = np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k
    turn = _TURNS.get(orientation, 0.0)
    c, s = math.cos(turn), math.sin(turn)
    right, _, forward = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ to_camera
    if math.hypot(forward[0], forward[1]) < 1e-3:
        return None
    heading = math.atan2(forward[0], forward[1])
    level_right = np.array([math.cos(heading), -math.sin(heading), 0])
    level_up = np.cross(level_right, forward)
    return (
        math.degrees(heading) % 360,
        math.degrees(math.asin(max(-1.0, min(1.0, forward[2])))),
        math.degrees(math.atan2(-(right @ level_up), right @ level_right)),
    )


def hfov(kind: Projection, parameters: Sequence[float] | None, width: int, height: int) -> float | None:
    """Field of view across `width`, the picture as shown. The focal length is in units of the longer side.

    Lens distortion (k1, k2) is not included: this is the angle of the undistorted picture.
    """
    if kind == Projection.EQUIRECTANGULAR:
        return 360
    if not parameters or parameters[0] <= 0 or not width or not height:
        return None
    half = width / max(width, height) / 2 / parameters[0]
    return min(math.degrees(2 * (half if kind == Projection.FISHEYE else math.atan(half))), 360)


def _angle(value: float | None) -> float | None:
    return value if value is not None and 0 <= value <= 360 else None


def _time(ms: int | None) -> datetime | None:
    return datetime.fromtimestamp(ms / 1000, UTC) if ms else None


class Mapillary:
    name = "mapillary"

    def __init__(self, net: Net):
        self.net = net

    def _headers(self) -> dict[str, str] | None:
        token = os.environ.get("MAPILLARY_TOKEN", "").strip()
        return {"Authorization": f"OAuth {token}"} if token else None

    def index(self, area: Area) -> Found:
        headers = self._headers()
        if headers is None:
            return Found(source=self.name, complete=False, problem=NO_TOKEN)
        w, s, e, n = area.bbox()
        x0, y0 = mvt.tile_of(n, w, ZOOM)
        x1, y1 = mvt.tile_of(s, e, ZOOM)
        views: dict[str, View] = {}
        tiles = [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]
        urls = [f"{TILES}/{ZOOM}/{x}/{y}" for x, y in tiles]
        files = self.net.files(urls, headers=headers, max_age=WEEK, suffix=".mvt", missing_ok=True)
        for (x, y), file in zip(tiles, files, strict=True):
            for f in mvt.decode(file.read_bytes(), ZOOM, x, y, {"image"}, (w, s, e, n)):
                lon, lat = f.lines[0][0]
                if area.contains(lat, lon):
                    view = self._from_tile(f.properties, LatLon(lat=lat, lon=lon))
                    views[view.id] = view
        return Found(source=self.name, views=list(views.values()))

    def _provenance(self, id: str, who: str, captured_at: int | None) -> Provenance:
        return Provenance(
            source=self.name,
            source_id=id,
            url=f"https://www.mapillary.com/app/?pKey={id}",
            license=_license(who),
            captured_at=_time(captured_at),
        )

    def _from_tile(self, p: dict[str, Any], position: LatLon) -> View:
        id, pano = str(p["id"]), bool(p.get("is_pano"))
        return View(
            id=f"{self.name}:{id}",
            camera=Camera(
                position=position,
                heading=_angle(p.get("compass_angle")),
                # A tile does not tell fisheye from perspective; `detail` does.
                projection=Projection.EQUIRECTANGULAR if pano else Projection.PERSPECTIVE,
                hfov=360 if pano else None,
            ),
            provenance=self._provenance(id, "Mapillary contributor", p.get("captured_at")),
            extra={"sequence": p.get("sequence_id"), "quality": p.get("quality_score")},
        )

    def detail(self, views: list[View]) -> list[View]:
        if not views:
            return []
        headers = self._headers()
        if headers is None:
            raise AgentMapError(NO_TOKEN)
        ids = [v.provenance.source_id for v in views]
        items: dict[str, dict] = {}
        for i in range(0, len(ids), _BATCH):
            params = {"image_ids": ",".join(sorted(ids[i : i + _BATCH])), "fields": _FIELDS}
            # Kept briefly because the picture URLs in the answer are signed and expire.
            found = self.net.json(GRAPH, params=params, headers=headers, max_age=HOUR)
            items |= {str(f["id"]): f for f in found["data"]}
        details = [self._from_item(items[i]) for i in ids if i in items]
        return [v for v in details if v]

    def _from_item(self, p: dict[str, Any]) -> View | None:
        kind = _PROJECTIONS.get(p.get("camera_type"))
        if kind is None:
            kind = Projection.EQUIRECTANGULAR if p.get("is_pano") else Projection.PERSPECTIVE
        geometry = p.get("computed_geometry") or p.get("geometry")
        if geometry is None:
            return None
        lon, lat = geometry["coordinates"][:2]

        # Sizes are those of the stored pixels, pictures are served upright.
        orientation = p.get("exif_orientation") or 1
        width, height = p.get("width"), p.get("height")
        if orientation >= 5:
            width, height = height, width

        rotation = p.get("computed_rotation")
        exact = pose(rotation, orientation) if rotation and len(rotation) == 3 else None
        compass = _angle(p.get("computed_compass_angle"))
        if compass is None:
            compass = _angle(p.get("compass_angle"))
        heading, pitch, roll = exact or (compass, None, None)

        renditions = [
            {"width": w, "url": p[f"thumb_{w}_url"]}
            for w in (256, 1024, 2048)
            if p.get(f"thumb_{w}_url") and (width is None or w < width)
        ]
        if p.get("thumb_original_url"):
            renditions.append({"width": width, "url": p["thumb_original_url"]})
        if not renditions:
            return None
        parameters = p.get("camera_parameters")
        fov = hfov(kind, parameters, width or 0, height or 0)
        who = (p.get("creator") or {}).get("username") or "Mapillary contributor"
        altitude = p.get("computed_altitude")
        return View(
            id=f"{self.name}:{p['id']}",
            camera=Camera(
                position=LatLon(lat=lat, lon=lon),
                heading=heading,
                pitch=pitch,
                roll=roll,
                projection=kind,
                hfov=fov,
            ),
            provenance=self._provenance(str(p["id"]), who, p.get("captured_at")),
            width=width,
            height=height,
            remote_url=renditions[-1]["url"],
            extra={
                "sequence": p.get("sequence"),
                "density": width / 360 if width and kind == Projection.EQUIRECTANGULAR else None,
                "camera_model": " ".join(filter(None, (p.get("make"), p.get("model")))) or None,
                "camera_parameters": parameters,
                "producer": who,
                "quality": p.get("quality_score"),
                # Above sea level, not above the ellipsoid as `LatLon.alt` is.
                "altitude_msl": p.get("altitude") if altitude is None else altitude,
                "renditions": renditions,
            },
        )
