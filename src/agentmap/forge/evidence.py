"""Is each piece of a model really where the photo has one, and what does the photo show that the model lacks?

On a front full of lines every model line finds some neighbour, so counting found lines cannot tell a right window
from an invented one. A right one fits better where it stands than anywhere close by; an invented one does not.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .scene import family

TURNS = 12  # directions in which edges are kept apart
BLUR = 0.08  # metres: how near a photo edge must be to speak for a line
AWAY = (0.35, 1.6)  # metres: how far aside a piece is tried for comparison
BEATEN = 0.05  # a piece is unsupported when more than this share of the places aside fit as well


@dataclass
class Piece:
    """One separate thing in the picture, such as a single window."""

    part: str
    box: tuple[int, int, int, int]  # pixels: left, top, right, bottom
    beaten: float  # share of the places aside that fit the photo as well as its own
    length: int  # outline points
    middle: tuple[float, float, float] = (0, 0, 0)  # east, north, up in metres

    @property
    def supported(self) -> bool:
        return self.beaten <= BEATEN


def rows(found: list[Piece], most: int = 3) -> str:
    """In words, which rows of each part the photo bears out and which not, by height above the model's zero."""
    kinds: dict[str, list[Piece]] = {}
    for p in found:
        kinds.setdefault(p.part, []).append(p)
    worst = sorted(kinds, key=lambda k: -sum(p.length for p in kinds[k] if not p.supported))
    said = []
    for name in worst[:most]:
        levels: list[list[Piece]] = []
        for p in sorted(kinds[name], key=lambda p: p.middle[2]):
            if levels and p.middle[2] - levels[-1][-1].middle[2] < 0.6:
                levels[-1].append(p)
            else:
                levels.append([p])
        wrong = [r for r in levels if 2 * sum(p.supported for p in r) < len(r)]
        if wrong:
            at = ", ".join(f"{np.median([p.middle[2] for p in r]):.1f}" for r in wrong)
            count = f"{len(levels)} row{'s' * (len(levels) > 1)}"
            said.append(f"{name}: the model has {count}, the photo nothing alike at {at} m")
    return "; ".join(said)


def too_high(photo, pic, cam) -> float | None:
    """How far, in metres, open sky in the photo reaches down below the model's top edge. None where that cannot be
    seen. Only this way round it proves something: above a model that is too low another building may stand."""
    import cv2

    h, w = photo.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.2)
    force = np.hypot(cv2.Scharr(gray, cv2.CV_32F, 1, 0), cv2.Scharr(gray, cv2.CV_32F, 0, 1)) / 32
    top = np.where(pic.mask.any(0), pic.mask.argmax(0), -1)
    down = np.where((force[3:] > 2.5).any(0), (force[3:] > 2.5).argmax(0) + 3, h)
    level_top = np.abs(np.convolve(top, [1, 0, 0, 0, -1], "same")) < 8  # not the upright end of a wall
    use = np.flatnonzero(
        (top > 8) & (down > 8) & level_top
    )  # the first line met from above is where the open sky ends
    if len(use) < 0.15 * w:
        return None
    # Both edges as heights on the model's front: the ray's slope times the level distance.
    a, b = (cam.rays(np.column_stack([use, y[use]]) + 0.5) for y in (top, np.minimum(down, h - 1)))
    level = pic.depth[top[use], use] * np.hypot(a[:, 0], a[:, 1])
    gap = level * (a[:, 2] / np.hypot(a[:, 0], a[:, 1]) - b[:, 2] / np.hypot(b[:, 0], b[:, 1]))
    low, high = np.percentile(gap, (25, 75))
    return float(np.median(gap)) if high - low < 0.8 else None


def _apart(shape, x, y, chosen) -> np.ndarray:
    import cv2

    free = np.ones(shape, np.uint8)
    free[y[chosen], x[chosen]] = 0
    return (
        np.minimum(cv2.distanceTransform(free, cv2.DIST_L2, 3), 60.0)
        if chosen.any()
        else np.full(shape, 60.0, np.float32)
    )


def _ray(cam, pixel) -> np.ndarray:
    if hasattr(cam, "rays"):
        return cam.rays(pixel[None]).reshape(3)
    x, y = pixel.astype(int)
    d = cam.world()[min(y, cam.height - 1), min(x, cam.width - 1)] - np.asarray(cam.position)
    return d / np.linalg.norm(d)


def pieces(photo, pic, cam, lines, covered, least: int = 60) -> list[Piece]:
    """Try every separate piece of the model at its place and up to 1.6 m aside."""
    import cv2

    from .compare import _edge_distance

    h, w = photo.shape[:2]
    far = _edge_distance(photo, TURNS, 60.0)
    angle = np.degrees(np.arctan2(lines.normal[:, 1], lines.normal[:, 0])) % 180
    way = np.round(angle * TURNS / 180).astype(int) % TURNS
    x, y = (lines.pixel - 0.5).astype(int).T
    r = np.arange(-AWAY[1], AWAY[1] + 0.01, 0.08)
    right, up = (a.ravel() for a in np.meshgrid(r, r))
    off = np.hypot(right, up)
    here, aside = off < 0.2, (off > AWAY[0]) & (off <= AWAY[1])
    own = np.stack([_apart((h, w), x, y, way == i) for i in range(TURNS)])
    names = np.array([family(n) for n in pic.names] or [""], object)
    kind = np.where(lines.part >= 0, names[np.maximum(lines.part, 0)], "")
    out = []
    for name in sorted(set(kind[~covered]) - {""}):
        s = np.flatnonzero((kind == name) & ~covered)
        if len(s) < least:
            continue
        drawn = np.zeros((h, w), np.uint8)
        drawn[y[s], x[s]] = 1
        k = max(3, int(0.12 / np.median(lines.metres[s]))) | 1
        count, label = cv2.connectedComponents(cv2.dilate(drawn, np.ones((k, k), np.uint8)))
        which = label[y[s], x[s]]
        for j in range(1, count):
            t = s[which == j]
            if len(t) < least:
                continue
            box = (int(x[t].min()), int(y[t].min()), int(x[t].max()), int(y[t].max()))
            length = len(t)
            if length > 300:
                t = t[np.linspace(0, length - 1, 300).astype(int)]
            m = lines.metres[t]
            at = lines.pixel[t][None] + np.stack([right, -up], 1)[:, None] / m[None, :, None]
            i = np.clip(at.astype(int), 0, [w - 1, h - 1])
            look = way[t][None], i[..., 1], i[..., 0]
            fit = np.exp(-((far[look] * m / BLUR) ** 2)).mean(1)
            # Aside, a repeating ornament lands on its own neighbour: such places prove nothing.
            other = aside & (np.exp(-((own[look] * m / BLUR) ** 2)).mean(1) < 0.4)
            if other.sum() < 0.3 * aside.sum():
                continue
            mid = t[np.argmin(np.abs(lines.pixel[t] - np.median(lines.pixel[t], 0)).sum(1))]
            q = np.asarray(cam.position) + _ray(cam, lines.pixel[mid]) * lines.metres[mid] * cam.focal
            out.append(
                Piece(name, box, float((fit[other] >= fit[here].max()).mean()), length, tuple(map(float, q)))
            )
    return out


GROUND_FLOOR = 4.5  # metres above the foot of the model
LEAST = 8.0  # square metres of wall, as seen, that have to be left to judge


def lacking(photo, pic, cam, lines, covered, glass, foot: float) -> tuple[np.ndarray, float, float]:
    """Where the photo shows clear lines on the building and the model has none within 25 cm.

    Clear means as strong as the lines both agree on. Returns those pixels, and their length in metres per
    square metre of the surface that was judged, both as the camera sees them; first of all of it, then without the
    ground floor that begins at the height `foot`: goods, lettering, posters and people are no part of the building.
    The second is 0 where too little of the wall above is seen."""
    import cv2

    gray = cv2.GaussianBlur(cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.0)
    gx, gy = cv2.Scharr(gray, cv2.CV_32F, 1, 0) / 32, cv2.Scharr(gray, cv2.CV_32F, 0, 1) / 32
    force = np.hypot(gx, gy)
    x, y = (lines.pixel - 0.5).astype(int).T
    top = cv2.dilate(force, np.ones((3, 3), np.uint8))
    agreed = np.isfinite(lines.offset) & (np.abs(lines.offset) * lines.metres < 0.05)
    level = float(np.median(top[y[agreed], x[agreed]])) if agreed.sum() > 50 else np.inf
    edge = (cv2.Canny(gx.astype(np.int16), gy.astype(np.int16), level * 0.4, level, L2gradient=True) > 0) & (force > 0.6 * level)  # fmt: skip
    none = np.ones(pic.part.shape, np.uint8)
    none[y, x] = 0
    away = cv2.distanceTransform(none, cv2.DIST_L2, 3)
    size = np.median(lines.metres / np.maximum(pic.depth[y, x], 1e-3))
    metres = np.where(pic.mask, pic.depth, 0) * size  # per pixel
    behind = np.zeros(pic.part.shape, np.uint8)
    behind[y[covered], x[covered]] = 1
    behind = cv2.dilate(behind, np.ones((25, 25), np.uint8)) > 0
    yy, xx = np.nonzero(pic.mask)
    up = np.zeros(pic.part.shape)
    up[yy, xx] = cam.position[2] + pic.depth[yy, xx] * cam.rays(np.column_stack([xx, yy]) + 0.5)[:, 2] - foot
    area = pic.mask & ~glass & ~behind & (away * metres > 0.25)
    found = edge & area
    above = area & (up > GROUND_FLOOR)
    judged = float((metres[above] ** 2).sum())
    upper = float(metres[edge & above].sum() / judged) if judged > LEAST else 0.0
    return found, float(metres[found].sum() / max((metres[area] ** 2).sum(), 1.0)), upper
