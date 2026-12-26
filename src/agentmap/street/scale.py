"""How far a camera really stood from a wall, measured from the next pictures of the same drive.

The scale of a straightened front is the distance to the wall. A recorded position is a metre or so off, and in a narrow
street that is 10 to 20 % of the size. Two pictures a few metres apart, both drawn onto the wall, only match when the
wall is put at its true distance. How far the drive went between them is known much better than where it was.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from PIL import Image

from agentmap.core import AgentMapError, View

from . import level, optics
from .net import Net
from .place import Facade, Place
from .plan import EYE, Viewpoints

STEPS = np.arange(-30, 31) / 10  # metres further away than recorded
WIDTH = 2048
PX = 0.06  # metres per pixel of the drawings that are compared
LOW, HIGH = 1.0, 8.0  # the part of the wall that is compared, above the pavement
SLACK = 5  # pixels to the side, for small errors in heading and in the way between the pictures
ROUGH = 3.0  # with positions no better than this, the way between two pictures is not known either
SURE = 0.45  # how well the drawings have to match


@dataclass(frozen=True, eq=False)
class Seen:
    """A piece of wall, which side of the way it is on, how far along, and the picture that shows it."""

    wall: Facade
    side: str
    at_m: float
    index: int
    compare: bool = True  # otherwise only what the other walls say about the drive is used


def measure(
    net: Net,
    vp: Viewpoints,
    place: Place,
    seen: Sequence[Seen],
    records: Callable[[list[View]], dict[str, View]],
) -> dict[Seen, float]:
    """Metres to add to the recorded distance between camera and wall. What cannot be measured is absent.

    `records` gives the full records, with files, of listed pictures.
    """
    try:
        import cv2  # noqa: F401
    except ImportError:
        return {}
    ready: dict[int, tuple[View, np.ndarray] | None] = {}
    pairs = {s: _neighbours(vp, s) if s.compare else [] for s in seen}
    wanted = {i for s, near in pairs.items() if near for i in (s.index, *near)}
    full = records([vp.views[i] for i in wanted])
    solved = level.apply(net, list(full.values()), place)

    def read(i: int) -> tuple[int, tuple[View, np.ndarray] | None]:
        view = full.get(vp.views[i].id)
        picture = view and _picture(net, view)
        return i, None if picture is None else (solved.get(view.id, view), picture)

    def compare(s: Seen) -> np.ndarray | None:
        near = [j for j in pairs[s] if ready.get(j)]
        if not near or not ready.get(s.index):
            return None
        return np.mean([_match(vp, s, ready[s.index], j, ready[j]) for j in near], axis=0)

    with ThreadPoolExecutor(4) as pool:
        ready = dict(pool.map(read, wanted))
        curves = dict(zip(seen, pool.map(compare, seen), strict=True))
    return combine(curves, vp.sequence)


def combine(curves: dict[Seen, np.ndarray | None], sequence: Sequence[str]) -> dict[Seen, float]:
    """The best distance for each wall, from its own match and that of the other walls the same drive saw nearby.

    A camera too far to the right is too far from the left wall and too near to the right one.
    """
    out = {}
    for s, own in curves.items():
        others = [
            (o, c) for o, c in curves.items() if c is not None and sequence[o.index] == sequence[s.index]
        ]
        if not others or (own is None and len(others) < 3):
            continue
        weight = np.array([np.exp(-(((o.at_m - s.at_m) / 25) ** 2)) for o, _ in others])
        turned = np.array([c if o.side == s.side else c[::-1] for o, c in others])
        drive = (weight[:, None] * turned).sum(0) / weight.sum()
        own = drive if own is None else own
        # One pair of pictures is good to about a metre at ten metres; the error of a drive changes slowly.
        both = own + min(weight.sum(), 4.0) * drive
        k = int(np.argmax(both))
        if 0 < k < len(STEPS) - 1 and max(own[k], drive[k]) >= SURE:
            out[s] = float(STEPS[k])
    return out


def _neighbours(vp: Viewpoints, s: Seen) -> list[int]:
    """Pictures of the drive before and after, further away along the wall the further the wall is."""
    if vp.error[s.index] > ROUGH:
        return []
    way = vp.xy - vp.xy[s.index]
    far = np.linalg.norm(way, axis=1)
    same = np.array([q == vp.sequence[s.index] for q in vp.sequence]) & vp.pano
    best = float(np.clip(0.8 * ((vp.xy[s.index] - s.wall.middle) @ s.wall.outward), 4, 9))
    out = []
    for sign in (1, -1):
        fit = np.flatnonzero(same & (far > 2) & (far < best + 3) & (sign * (way @ s.wall.along) > 1.5))
        if len(fit):
            out.append(int(fit[np.argmin(np.abs(far[fit] - best))]))
    return out


def _picture(net: Net, view: View) -> np.ndarray | None:
    files = view.extra.get("renditions") or []
    if not files:
        return None
    file = min(files, key=lambda r: abs((r["width"] or 1e9) - WIDTH))
    try:
        with Image.open(net.file(file["url"], suffix=".jpg")) as im:
            im.draft("L", (WIDTH, WIDTH // 2))
            return np.asarray(im.convert("L").resize((WIDTH, WIDTH // 2)))
    except (AgentMapError, OSError):
        return None


def _drawn(
    view: View, picture: np.ndarray, corner: np.ndarray, along: np.ndarray, width: float
) -> np.ndarray:
    """A piece of wall seen squarely, without the slow changes of light."""
    import cv2

    size = round(width / PX), round((HIGH - LOW) / PX)
    up, top = np.array([0.0, 0.0, 1.0]), np.array([*corner, HIGH - EYE])
    rays = optics.plane_rays(np.zeros(3), top, np.array([*along, 0.0]), up, *size, PX)
    u, v = (
        np.nan_to_num(m).astype(np.float32) for m in optics.pixels_of(rays, view.camera, (WIDTH, WIDTH // 2))
    )
    flat = cv2.remap(picture, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).astype(np.float32)
    return flat - cv2.GaussianBlur(flat, (0, 0), 12)


def _match(vp: Viewpoints, s: Seen, a: tuple, j: int, b: tuple) -> np.ndarray:
    """How well two pictures of a wall agree if it stands at each of STEPS."""
    import cv2

    wall, eye, other = s.wall, vp.xy[s.index], vp.xy[j]
    width = min(wall.width, 8.0)
    start = float(np.clip((eye - wall.left) @ wall.along - width / 2, 0, wall.width - width))
    left = wall.left + wall.along * start
    front = float((eye - wall.middle) @ wall.outward)
    out = np.full(len(STEPS), -1.0)
    for k, more in enumerate(STEPS):
        if front + more < 1.5:
            continue
        moved = left - wall.outward * more
        one = _drawn(*a, moved - eye, wall.along, width)
        two = _drawn(*b, moved - other, wall.along, width)
        match = cv2.matchTemplate(two, one[4:-4, SLACK:-SLACK], cv2.TM_CCOEFF_NORMED)
        # A wrong distance looks much like a shift, so of two that match as well the one that needs none is meant.
        out[k] = (match - 0.015 * np.abs(np.arange(match.shape[1]) - SLACK)).max()
    return out
