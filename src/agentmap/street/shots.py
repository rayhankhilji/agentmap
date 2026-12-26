"""Turning a decision ("from this panorama, look there") into a file with its pose, source and licence."""

from __future__ import annotations

import contextlib
import hashlib
import io
import math
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from agentmap.core import AgentMapError, Camera, Projection, View, Workspace
from agentmap.core.picture import forget, picture

from . import optics, quality
from .net import Net

KIND = "views"
BYTES = 40  # that drawing a view takes for each of its pixels
COVER = ("kartaview",)  # sources that do not blur faces and number plates reliably


@dataclass(frozen=True)
class Wall:
    """A flat surface to draw square on. Local metres relative to the camera: x east, y north, z up."""

    corner: tuple[float, float, float]  # top left, as seen from the camera
    along: tuple[float, float]
    width_m: float
    height_m: float
    px_m: float  # metres per output pixel


@dataclass(frozen=True)
class Shot:
    """One picture to make. Without `heading` the source picture is taken as it is."""

    source: View
    name: str
    heading: float | None = None
    pitch: float = 0.0
    hfov: float = 90.0
    width: int = 1600
    height: int = 1200
    wall: Wall | None = None
    facts: dict[str, Any] = field(default_factory=dict)

    @property
    def id(self) -> str:
        look = (self.heading, self.pitch, self.hfov, self.width, self.height, self.wall)
        # As taken, the direction is the source's; it can become known, or better known, later.
        text = repr(
            look if self.heading is not None or self.wall else (self.width, self.source.camera.heading)
        )
        if self.source.extra.get("levelled") and (self.heading is not None or self.wall):
            c = self.source.camera
            text += repr((c.heading, c.pitch, c.roll))
        if "recorded_position" in self.source.extra:
            p = self.source.camera.position
            text += repr((round(p.lat, 7), round(p.lon, 7), self.source.camera.position_error_m))
        return f"street:{self.source.id}:{hashlib.sha256(text.encode()).hexdigest()[:10]}"

    @property
    def mark(self) -> str:
        """Ends the file name. It stands for the source picture as well as the view, so no two shots share a file."""
        return hashlib.sha256(self.id.encode()).hexdigest()[:10]


def rendition(view: View, width: int | None) -> dict[str, Any]:
    """The smallest file of a picture that is at least `width` wide, or the largest there is."""
    files = view.extra.get("renditions") or []
    if not files:
        raise AgentMapError(f"{view.id} has no file to download")
    if width:
        for f in files:
            if f["width"] and f["width"] >= width:
                return f
    return files[-1]


def source_file(net: Net, view: View, width: int | None = None) -> Path:
    return net.file(rendition(view, width)["url"], suffix=".jpg")


@contextlib.contextmanager
def _opened(path: Path, width: int, room: int) -> Iterator[Image.Image]:
    try:
        with picture(path, width, room=room) as image:
            yield image
    except AgentMapError as e:
        if isinstance(e.__cause__, OSError):  # fetch it again next time
            path.unlink(missing_ok=True)
        raise


def take(
    net: Net,
    ws: Workspace,
    shots: Iterable[Shot],
    folder: str,
    progress: Callable[[int, int, str], None] = lambda *_: None,
) -> tuple[list[View], list[str]]:
    """Make the pictures. Returns the views in the order asked for, and what went wrong.

    Pictures that are already in the workspace are not made again.
    """
    shots = list(shots)
    known = {v.id: v for v in ws.all(KIND, View)}
    # Files named otherwise come from a version in which two pictures could overwrite each other.
    done: dict[str, View] = {
        s.id: known[s.id]
        for s in shots
        if s.id in known
        and s.mark in known[s.id].path
        and ws.path(known[s.id].path).exists()
        # One from before faces were covered is made again.
        and (s.source.provenance.source not in COVER or "privacy" in known[s.id].extra)
    }
    by_source: dict[str, list[Shot]] = {}
    for s in shots:
        if s.id not in done:
            by_source.setdefault(s.source.id, []).append(s)
    problems: list[str] = []

    def work(group: list[Shot]) -> list[View]:
        return [_take(net, ws, s, folder) for s in group]

    count = len(done)
    with ThreadPoolExecutor(4) as pool:
        futures = [pool.submit(work, group) for group in by_source.values()]
        for future, group in zip(futures, by_source.values(), strict=True):
            try:
                views = future.result()
            except AgentMapError as e:
                problems.append(f"{group[0].source.id}: {e}")
                continue
            ws.put(KIND, *views)
            done |= {v.id: v for v in views}
            count += len(views)
            progress(count, len(shots), "rendering views")
    forget()  # a gigabyte of decoded panoramas is no use to what comes next
    # The facts of this request (step, side) win over those of the request that first made the picture.
    out = []
    for s in shots:
        if s.id in done:
            view = done[s.id]
            out.append(view.model_copy(update={"extra": view.extra | s.facts}))
    return out, problems


def _covered(image: Image.Image) -> tuple[Image.Image, dict[str, Any]]:
    """The picture with the faces and number plates that are detected covered, and what was done."""
    try:
        from agentmap.finds.blur import blur

        found = blur(image, panorama=False)
    except (ImportError, AgentMapError) as e:
        return image, {"not_covered": str(e) or "the `finds` extra is not installed"}
    facts = {"faces_covered": found.faces, "plates_covered": found.plates, "by": found.version}
    return found.picture, facts


def _take(net: Net, ws: Workspace, shot: Shot, folder: str) -> View:
    src, cam = shot.source, shot.source.camera
    extra: dict[str, Any] = {
        "camera_model": src.extra.get("camera_model"),
        "sequence": src.extra.get("sequence"),
        "levelled": src.extra.get("levelled"),
        "recorded_heading": src.extra.get("recorded_heading"),
        "heading_doubt": src.extra.get("heading_doubt"),
        "heading_from": src.extra.get("heading_from", "the picture's own record, not checked"),
        "heading_error_deg": src.extra.get("heading_error_deg"),
    }
    if "recorded_position" in src.extra:
        extra["recorded_position"] = src.extra["recorded_position"]
    if shot.wall:
        wall = shot.wall
        w, h = round(wall.width_m / wall.px_m), round(wall.height_m / wall.px_m)
        along, up = np.array([*wall.along, 0.0]), np.array([0.0, 0.0, 1.0])
        rays = partial(optics.plane_rays, np.zeros(3), np.array(wall.corner), along, up, w, h, wall.px_m)
        nearest = abs(wall.corner[0] * wall.along[1] - wall.corner[1] * wall.along[0])
        # Pixels per degree where the wall is closest to the camera; further out the source is the limit.
        wanted = nearest * math.radians(1) / wall.px_m
        # The picture plane is the wall, so it is seen as if facing it squarely, whatever the source did.
        facing = math.degrees(math.atan2(-wall.along[1], wall.along[0])) % 360
        camera = cam.model_copy(
            update={
                "projection": Projection.PERSPECTIVE,
                "hfov": None,
                "heading": round(facing, 2),
                "pitch": 0.0,
                "roll": 0.0,
            }
        )
        extra |= {"rectified": True, "metres_per_pixel": wall.px_m}
    elif shot.heading is not None:
        w, h = shot.width, shot.height
        rays = partial(optics.view_rays, shot.heading, shot.pitch, shot.hfov, w, h)
        camera = Camera(
            position=cam.position,
            position_error_m=cam.position_error_m,
            height_above_ground_m=cam.height_above_ground_m,
            heading=shot.heading % 360,
            pitch=shot.pitch,
            roll=0.0,
            hfov=shot.hfov,
        )
        wanted = optics.density(camera, w)
    else:
        rays, camera, wanted = None, cam, 0.0

    if rays is None:
        with _opened(source_file(net, src, shot.width), shot.width, 0) as source:
            size = min(1.0, shot.width / max(source.size))
            image = source.resize([max(1, round(n * size)) for n in source.size], Image.Resampling.LANCZOS)
    else:
        full = src.width or 4096
        needed = min(full, math.ceil(full * wanted / optics.density(cam, full)))
        with _opened(source_file(net, src, needed), needed, w * h * BYTES) as source:
            extra["source_px_per_degree"] = round(optics.density(cam, source.width), 1)
            image = optics.reproject(source, cam, rays(), wanted)  # made only now that there is room
    w, h = image.size
    extra["quality"] = quality.measure(image)
    covered = ""
    if src.provenance.source in COVER:
        image, extra["privacy"] = _covered(image)
        if "faces_covered" in extra["privacy"]:
            covered = ", faces and number plates covered where detected"
    when = src.provenance.captured_at
    stamp = when.strftime("%Y-%m") if when else "undated"
    toward = f"_h{round(camera.heading) % 360:03d}" if camera.heading is not None and not shot.wall else ""
    file = f"{folder}/{shot.name}_{stamp}{toward}_{shot.mark}.jpg"
    changed = "cropped and reprojected from the original" if rays is not None else "resized"
    changed += covered
    lic = src.provenance.license
    path = ws.write(
        "street", file, _jpeg(image, camera, lic.attribution, lic.id, src.provenance.url, changed)
    )
    return View(
        id=shot.id,
        camera=camera,
        provenance=src.provenance.model_copy(
            update={"parents": [src.id], "retrieved_at": datetime.now(UTC).replace(microsecond=0)}
        ),
        width=w,
        height=h,
        path=path,
        remote_url=src.remote_url,
        extra={k: v for k, v in (extra | {"changed": changed} | shot.facts).items() if v is not None},
    )


def _jpeg(
    image: Image.Image, camera: Camera, who: str | None, license: str, url: str | None, changed: str
) -> bytes:
    """The file itself carries source, licence and position, so it stays honest when copied elsewhere."""
    exif = Image.Exif()
    exif[0x010E] = f"{changed}; {url}".encode("ascii", "replace").decode()
    exif[0x8298] = f"{who or 'unknown author'}, {license}".encode("ascii", "replace").decode()
    if p := camera.position:

        def dms(x: float) -> tuple[float, float, float]:
            x = abs(x)
            return float(int(x)), float(int(x * 60 % 60)), round(x * 3600 % 60, 4)

        gps = {1: "N" if p.lat >= 0 else "S", 2: dms(p.lat), 3: "E" if p.lon >= 0 else "W", 4: dms(p.lon)}
        if camera.heading is not None:
            gps |= {16: "T", 17: round(camera.heading, 2)}
        exif[0x8825] = gps
    out = io.BytesIO()
    image.save(out, "JPEG", quality=92, subsampling=0, exif=exif)
    return out.getvalue()
