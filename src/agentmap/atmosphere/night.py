"""What shines at night: street lamps from the register, lights that already burned in the photo, lit
rooms."""

from __future__ import annotations

import cv2
import numpy as np

from agentmap.core import Frame, LatLon

from .detail import LUMA
from .develop import blackbody
from .lamps import StreetLamp
from .place import Kind
from .rays import project
from .relight import Lamp, Picture

POST, BRACKET = 5.5, 7.0  # usual heights in metres where the register gives none (assumed)


def set_lamps(lamps: list[StreetLamp], eye: LatLon, eye_height: float, picture: Picture) -> list[dict]:
    """Bring recorded lamps into the picture's space. Where a lamp's head is visible close to the recorded
    direction, the picture's position wins: registers and positioning are off by a metre or two."""
    frame = Frame(origin=LatLon(lat=eye.lat, lon=eye.lon, alt=0))
    w, h = picture.size
    found = cv2.connectedComponentsWithStats((picture.kind == Kind.LAMP).astype(np.uint8))
    count, heads, stats, _ = found
    out = []
    for lamp in lamps:
        if not lamp.lumens or not lamp.kelvin:
            continue
        east, north, _ = frame.to_local(lamp.position)
        wall = "onsole" in (lamp.mounting or "")
        high = lamp.height_m or (BRACKET if wall else POST)
        spot = np.array([east, north, high - eye_height])
        x, y = project(picture.camera, w, h, spot[None].astype(np.float32))
        glass = None
        for i in range(1, count):
            left, top, width, height, area = stats[i]
            if area < 60 or not np.isfinite(x[0]) or abs(left + width / 2 - x[0]) > 0.035 * w + width / 2:
                continue
            # The head is the wide part at the top of a post.
            part = heads[top : top + height, left : left + width] == i
            spread = part.sum(1)
            head = np.nonzero(spread > 0.6 * spread[: max(4, height // 3)].max())[0]
            head = head[head < max(4, height // 3)]
            rows = top + head
            mask = np.zeros((h, w), bool)
            mask[rows.min() : rows.max() + 1, left : left + width] = part[head.min() : head.max() + 1]
            p = np.median(picture.points[mask], 0)
            if 0.5 < np.linalg.norm(p) / np.linalg.norm(spot) < 1.6:
                spot, glass = p.astype(float), mask
                break
        out.append(
            {
                "lamp": Lamp(spot.astype(np.float32), lamp.lumens, blackbody(lamp.kelvin).astype(np.float32)),
                "glass": glass,
                "id": lamp.id,
            }
        )
    return out


def burning(picture: Picture, daylight_lux: float) -> np.ndarray:
    """Radiance in cd/m2 of bulbs, neon and lanterns that were on when the photo was taken.

    A pixel shines by itself if it is brighter than any surface could be in the light that reaches it. Values
    are a lower bound: the brightest clipped in the photo.
    """
    scale = picture.size[0] / 3840
    raw = np.pi * picture.own / picture.place.exposure / np.maximum(picture.before, 0.02)
    top = raw.max(-1)
    size = int(41 * scale) | 1
    small = cv2.resize(top, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    small = cv2.erode(cv2.GaussianBlur(small, (0, 0), size / 8), np.ones((3, 3)))
    around = cv2.resize(small, top.shape[::-1])
    own = picture.own
    bright = own.max(-1)
    warm = own[..., 0] > 1.35 * own[..., 2]
    near = np.ones((size // 4 | 1, size // 4 | 1))
    near_warm = cv2.dilate((warm & (top > 2.0 * around)).astype(np.uint8), near) > 0
    # Brighter than a perfect white surface could be in that light.
    lit = (top > 1.15) & (top > 2.3 * around) & (warm | ((bright > 0.8) & near_warm)) & (bright > 0.33)
    lit &= (picture.sky < 0.02) & ~np.isin(picture.kind, (Kind.PERSON, Kind.SKY))
    lit &= cv2.dilate((picture.sky > 0.5).astype(np.uint8), np.ones((size, size))) == 0
    count, label, stats, _ = cv2.connectedComponentsWithStats(lit.astype(np.uint8))
    area = stats[:, cv2.CC_STAT_AREA] / scale**2
    keep = (area > 6) & (area < 60000)
    keep[0] = False
    share = cv2.GaussianBlur(keep[label].astype(np.float32), (0, 0), 1.0)[..., None]
    return (own / picture.place.exposure * daylight_lux * share).astype(np.float32)


def bulbs(picture: Picture, shining: np.ndarray, limit: int = 24) -> list[Lamp]:
    """The burning lights as sources that light their surroundings, the strongest first, one per cluster."""
    luma = shining @ LUMA
    size = max(3, picture.size[0] // 160) | 1
    joined = cv2.dilate((luma > 50).astype(np.uint8), np.ones((size, size)))
    count, label = cv2.connectedComponents(joined)
    found = []
    pixel = (2 * np.tan(np.radians(picture.camera.hfov or 90) / 2) / picture.size[0]) ** 2
    for i in range(1, count):
        m = (label == i) & (luma > 50)
        p = np.median(picture.points[m], 0)
        candela = float((luma[m]).sum() * pixel * (p @ p))
        colour = shining[m].sum(0)
        colour = colour / (colour @ LUMA)
        toward = p * (1 - 0.12 / max(np.linalg.norm(p), 0.5))
        found.append(
            Lamp(toward.astype(np.float32), 4 * np.pi * candela, colour.astype(np.float32), 180.0, 0.05)
        )
    return sorted(found, key=lambda s: -s.lumens)[:limit]
