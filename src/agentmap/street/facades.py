"""Every building front along a street, straightened, and drawn side by side at one scale."""

from __future__ import annotations

import io
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import partial
from itertools import pairwise

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from agentmap.core import AgentMapError, Gap, View, Workspace

from . import plan, scale, seen, sheet, shots
from .models import Front
from .place import Facade, Place

DEEP = 30.0  # metres from the centreline within which a wall belongs to the street
PIECE = 16.0  # metres of wall one camera shows without smearing the ends
FAULT = 0.5  # from here on another camera is tried
WORST = 1.0  # from here on an empty place is better
# Share of wall in the best two of the four lowest rows. Judged by eye: with `bare`, of 21 wrong fronts of ten random
# streets 3 remain; 2 of their 37 good ones go, and none of 49 in Lille, Lyon and Villeurbanne. Set on these.
WALLED = 0.4
OPEN = 0.8  # with this much wall nothing hides it
# How much better "lorry" has to fit than "shop front". In 98 tiles of one Paris street vans reached 0.036 and more,
# plain shop fronts 0.032 at most. In 99 tiles of another city it found a van's side, missed three vans that were
# half in the picture, and was wrong once.
SURE = 0.035
FINEST = 0.01  # metres per pixel: door numbers can be read, and a street takes a minute rather than two


@dataclass
class Stretch:
    facade: Facade
    side: str  # left or right of the way
    from_m: float
    to_m: float

    def part(self, a: float, b: float) -> Stretch:
        """What of it lies between two distances along the way."""
        whole = self.to_m - self.from_m
        ends = (a - self.from_m) / whole, (b - self.from_m) / whole
        if self.side == "right":  # who faces it has the way ahead on the left hand
            ends = 1 - ends[1], 1 - ends[0]
        f = self.facade
        return Stretch(Facade(f.at(ends[0]), f.at(ends[1]), f.height), self.side, a, b)

    @property
    def pieces(self) -> list[Facade]:
        """The front in parts for one camera each, drawn higher than mapped, since maps often end at the eaves."""
        f, n = self.facade, max(1, math.ceil(self.facade.width / PIECE))
        height = max(22.0, 1.2 * (f.height or 0) + 2)
        return [Facade(f.at(k / n), f.at((k + 1) / n), height) for k in range(n)]


def _reach(fine: np.ndarray, way: np.ndarray, p: np.ndarray) -> float:
    """How far along a way of one point per metre something stands."""
    k = int(np.argmin(np.linalg.norm(fine - p, axis=1)))
    return float(np.clip(k + np.clip((p - fine[k]) @ way[k], -0.5, 0.5), 0, len(fine) - 1))


def along(place: Place, line: np.ndarray) -> list[Stretch]:
    """The walls that face the street directly, in order of the way."""
    if not len(place.a):
        return []
    fine = plan.finely(line)
    way = np.gradient(fine, axis=0)
    way /= np.maximum(np.linalg.norm(way, axis=1), 1e-9)[:, None]
    s = place.b - place.a
    length = np.linalg.norm(s, axis=1)
    middle = (place.a + place.b) / 2
    lo, hi = fine.min(0) - DEEP, fine.max(0) + DEEP
    found: dict[tuple, tuple[float, Stretch]] = {}
    for i in np.flatnonzero((length > 0.8) & ((middle > lo) & (middle < hi)).all(1)):
        offset = fine - middle[i]
        k = int(np.argmin(np.linalg.norm(offset, axis=1)))
        away = float(np.linalg.norm(offset[k]))
        outward = np.array([s[i][1], -s[i][0]]) / length[i]
        if not 1 < away < DEEP or outward @ offset[k] / away < 0.8:
            continue
        if not place.clear(fine[k], np.array([[*middle[i], 4.0]]))[0]:
            continue
        left, right = place._stretch(int(i))
        key = tuple(np.round([*left, *right], 1))
        if key in found or np.linalg.norm(right - left) < 2.5:
            continue
        ends = sorted(_reach(fine, way, p) for p in (left, right))
        wide = float(np.linalg.norm(right - left))
        if (
            ends[1] - ends[0] > 1.2 * wide
        ):  # the way bends round it; a wall never takes more of it than its width
            mid = float(
                np.clip(_reach(fine, way, (left + right) / 2), ends[0] + wide / 2, ends[1] - wide / 2)
            )
            ends = [mid - wide / 2, mid + wide / 2]
        top = float(place.top[i])
        to_wall = -offset[k]
        side = "left" if way[k][0] * to_wall[1] - way[k][1] * to_wall[0] > 0 else "right"
        facade = Facade(left, right, top if math.isfinite(top) else None)
        if ends[1] - ends[0] >= 2:
            found[key] = away, Stretch(facade, side, *ends)
    # Of walls one behind the other, such as a set-back wing, the one at the pavement counts, and of the other
    # what shows beside it.
    out: list[Stretch] = []
    for _, new in sorted(found.values(), key=lambda t: t[0]):
        free = [(new.from_m, new.to_m)]
        for o in (o for o in out if o.side == new.side):
            free = [
                piece
                for a, b in free
                for piece in ((a, min(b, o.from_m)), (max(a, o.to_m), b))
                if piece[1] > piece[0]
            ]
        a, b = max(free, key=lambda f: f[1] - f[0], default=(0.0, 0.0))
        if b - a > max(2.0, 0.4 * (new.to_m - new.from_m)):
            out.append(new.part(a, b))
    return sorted(out, key=lambda w: (w.side, w.from_m))


def cameras(vp: plan.Viewpoints, place: Place, piece: Facade, most: int = 4) -> list[plan.Sight]:
    """Panoramas standing squarely in front of a piece of wall, best first, a few metres apart."""
    offset = vp.xy - piece.middle
    front, aside = offset @ piece.outward, offset @ piece.along
    away = np.hypot(front, aside)
    fine = np.minimum(vp.density * 57.3 / np.maximum(away, 1), 120) * (front / np.maximum(away, 1)) ** 2
    promising = np.argsort(-np.where(vp.pano & (front > 2) & (away < 45), fine, 0))[:25]
    good = [
        s
        for s in plan.sights(vp, place, piece, 45, promising)
        if s.visible > 0.6 and vp.pano[s.index] and abs(s.side) < 50
    ]
    good.sort(key=lambda s: -s.visible * min(s.px_per_m, 120) * math.cos(math.radians(s.side)) ** 2)
    out: list[plan.Sight] = []
    for s in good:
        if all(np.linalg.norm(vp.xy[s.index] - vp.xy[o.index]) > 3 for o in out):
            out.append(s)
        if len(out) == most:
            break
    return out


def _margin(width_px: float, metres_per_pixel: float) -> float:
    """Pixels on each side of a straightened piece that belong to its neighbours; see `plan.beside`."""
    return max(width_px * 0.04 / 1.08, 0.6 / metres_per_pixel)


def _own(image: Image.Image, metres_per_pixel: float) -> Image.Image:
    """A straightened piece with no more than 4 % of its neighbours, by which it is judged."""
    margin = _margin(image.width, metres_per_pixel)
    spare = max(0, round(margin - (image.width - 2 * margin) * 0.04))
    return image.crop((spare, 0, image.width - spare, image.height))


def tiles(image: Image.Image, metres_per_pixel: float) -> list[Image.Image]:
    """The wall from 1.5 to 4.5 m above the pavement in squares: above parked cars, where a lorry would stand."""
    foot = image.height - 1.0 / metres_per_pixel  # the picture begins a metre below the pavement
    top, bottom = foot - 4.5 / metres_per_pixel, foot - 1.5 / metres_per_pixel
    margin = image.width * 0.04 / 1.08
    n = max(1, round((image.width - 2 * margin) * metres_per_pixel / 3))
    x = np.linspace(margin, image.width - margin, n + 1)
    return [
        image.crop((round(a), round(top), round(b), round(bottom))) for a, b in zip(x, x[1:], strict=False)
    ]


def aside(vp: plan.Viewpoints, place: Place, front: Facade, name: str) -> shots.Shot | None:
    """The best view of a front by any camera, from the side or from afar, as it is seen and not straightened.

    It has to hold the front from the ground to above the ground floor and nearly all of its width, or there is none:
    a balcony is not a front. A flat picture is used whole; `extra["part"]` says between which fractions of its
    width the front lies.
    """
    best: tuple[float, shots.Shot] | None = None
    flat: list[tuple[float, plan.Sight, tuple[float, float]]] = []
    for s in plan.sights(vp, place, front, 60)[:25]:
        view = vp.views[s.index]
        if vp.pano[s.index]:
            if (found := _whole_front(vp, front, s, name)) and (best is None or found[0] > best[0]):
                best = found
            continue
        if not view.camera.hfov or view.camera.heading is None:
            continue
        away = [float(np.linalg.norm(p - vp.xy[s.index])) for p in (front.left, front.right)]
        half = math.tan(math.radians(min(view.camera.hfov, 150) / 2))
        # Held level, it has to show the foot of the wall at the near end, and the far end as more than a sliver.
        if max(away) > 5 * min(away) or 0.75 * half * min(away) < plan.EYE:
            continue
        ends, spots = [], []
        for p in (front.left, front.right):
            off = (plan.heading_of(p - vp.xy[s.index]) - view.camera.heading + 180) % 360 - 180
            x = math.tan(math.radians(max(-80.0, min(80.0, off)))) / half
            spots.append(0.5 + x / 2)
            ends.append(min(max(0.5 + x / 2, 0.0), 1.0))
        if ends[1] - ends[0] < 0.7 * (spots[1] - spots[0]):  # most of the front lies outside the picture
            continue
        flat.append((ends[1] - ends[0], s, (round(ends[0], 3), round(ends[1], 3))))
    if best:
        return best[1]
    wide, s, part = max(flat, key=lambda f: f[0], default=(0.0, None, None))
    if s is None or wide < 0.2:
        return None
    shot = plan.facade_shot(vp, front, s, name)
    return replace(shot, facts=shot.facts | {"part": part})


def mostly_wall(ws: Workspace, view: View) -> bool:
    """Whether the part of a view from the side that is to be the front shows wall, not pavement or a lorry.

    Phones do not record their tilt, so only the picture can tell. Without the model nothing is thrown away.
    """
    if not seen.available():
        return True
    with Image.open(ws.path(view.path)) as im:
        a, b = view.extra.get("part") or (0.0, 1.0)
        part = im.convert("RGB").crop((round(a * im.width), 0, max(round(b * im.width), 1), im.height))
    n = max(1, min(4, round(3 * part.width / part.height)))
    w, h = part.width / n, part.height / 3
    cells = [
        part.crop((round(x * w), round(y * h), round((x + 1) * w), round((y + 1) * h)))
        for y in range(3)
        for x in range(n)
    ]
    try:
        kinds = np.array(seen.kinds(cells)).reshape(3, n)
    except AgentMapError:
        return True
    # The lowest third may be street; of the rest most has to be wall.
    return bool((kinds[:2] == "wall").mean() >= 0.7)


def _whole_front(
    vp: plan.Viewpoints, front: Facade, s: plan.Sight, name: str
) -> tuple[float, shots.Shot] | None:
    """A view from a panorama that holds a front and the ground before it, and how good it is."""
    eye = vp.xy[s.index]
    a, b = (float(plan.heading_of(p - eye)) for p in (front.left, front.right))
    span = (b - a + 180) % 360 - 180
    if not 12 < span < 90 or s.visible < 0.7:
        return None
    ends = [float(np.linalg.norm(p - eye)) for p in (front.left, front.right)]
    if max(ends) > 5 * min(ends):  # the far end is a sliver
        return None
    hfov = max(span * 1.12, 40.0)
    middle = a + span / 2
    # Straight lines stay straight, so the ends of a wide view need the width of the wider half.
    f = 0.5 / math.tan(math.radians(hfov / 2))
    high = 2 * math.degrees(math.atan(0.375 / f))
    ground = math.degrees(math.atan2(plan.EYE, min(ends)))
    pitch = min(high / 2 - ground - 3, 25.0)
    if math.tan(math.radians(pitch + high / 2)) * min(ends) + plan.EYE < 4:
        return None
    shot = replace(plan.facade_shot(vp, front, s, name), heading=middle % 360, pitch=pitch, hfov=hfov)
    return span * s.visible * min(ends) / max(ends), shot


LEAN = 2.5  # degrees by which ledges may lean
MENDED = 12.0  # up to there the camera is turned by what they lean, and the picture judged again
BARE = "hardly any wall is seen where it should stand"
GREEN = "trees or a hedge stand before it"
UNSEEN = (BARE, GREEN)  # another camera pose or a view from the side does not help


def judge(ws: Workspace, views: Sequence[View]) -> None:
    """Note on each straightened view whether it leans, shows a wall at all, and how much a lorry or tree hides."""
    looked = seen.available()

    def told(asked: Sequence[View], cells, sure: float = 0.0) -> list[tuple[View, list[str]]]:
        """What the pieces of each of these pictures show, all asked at once."""
        parts, ends = [], [0]
        for v in asked:
            with Image.open(ws.path(v.path)) as im:
                im = _own(im, v.extra["metres_per_pixel"])
                parts += cells(im.convert("RGB"), v.extra["metres_per_pixel"])
            ends.append(len(parts))
        kinds = seen.kinds(parts, sure) if parts else []
        return [(v, kinds[a:b]) for v, (a, b) in zip(asked, pairwise(ends), strict=True)]

    def rows(kinds: list[str]) -> list[float]:
        half = len(kinds) // 2
        return [kinds[:half].count("wall") / half, kinds[half:].count("wall") / half]

    for v in views:
        with Image.open(ws.path(v.path)) as im:
            im = _own(im, v.extra["metres_per_pixel"])
            im = im.convert("RGB")
        v.extra["slant"] = slant(im)
        across = im.crop((0, im.height // 4, im.width, im.height)).transpose(Image.Transpose.ROTATE_90)
        v.extra["plumb"] = slant(across)
        metre = 1 / v.extra["metres_per_pixel"]
        v.extra["seen_height_m"] = round((im.height - skyline(im, metre)[0]) / metre - 1, 1)
        v.extra["green"] = green(im)
        v.extra["leafy"] = leafy(im, v.extra["metres_per_pixel"])
    if not looked:
        return
    try:
        walls = {
            v.id: (v, rows(k))
            for v, k in told([v for v in views if fault(v)[0] < WORST], partial(rows_of, start=0.5))
        }
        # Shop windows and garage doors do not look like a wall; what is above them does.
        plain = [v for v, r in walls.values() if sum(r) / 2 < 0.5]
        for v, k in told(plain, partial(rows_of, start=4.5)):
            walls[v.id][1].extend(rows(k))
        for v, r in walls.values():
            v.extra["wall"] = round(sum(sorted(r)[-2:]) / 2, 2)
            v.extra["wall_low"] = round(sum(r[:2]) / 2, 2)
            if v.extra["wall_low"] >= OPEN:
                v.extra["hidden"] = 0.0
        # Nothing of any size stands before a front that is nearly all wall.
        rest = [v for v, _ in walls.values() if "hidden" not in v.extra and fault(v)[0] < WORST]
        for v, k in told(rest, tiles, SURE):
            v.extra["hidden"] = round(sum(x in ("vehicle", "tree") for x in k) / len(k), 2)
    except AgentMapError:  # the model could not be fetched
        return


def rows_of(image: Image.Image, metres_per_pixel: float, start: float) -> list[Image.Image]:
    """Two rows of pieces of 2 m, the lower one from `start` metres above the pavement; at most three in a row."""
    metre = 1 / metres_per_pixel
    n = max(2, round(image.width / metre / 2))
    cells = []
    for low in (start, start + 2):  # the pavement is a metre above the lower edge
        top, bottom = (max(0, round(image.height - (h + 1) * metre)) for h in (low + 2, low))
        for k in range(n) if n <= 3 else np.linspace(0, n - 1, 3).round().astype(int):
            a, b = round(k * image.width / n), round((k + 1) * image.width / n)
            cells.append(image.crop((a, top, b, max(bottom, top + 1))))
    return cells


def vouch(pieces: Sequence[View]) -> None:
    """A plain piece without greenery is wall if another piece of the same front shows one."""
    if any(not bare(v.extra) and v.extra.get("wall", 0) > WALLED for v in pieces):
        for v in pieces:
            if bare(v.extra) and v.extra.get("green", 0) < 0.15:
                v.extra["wall"] = round(WALLED + 0.01, 2)


def bare(x: dict) -> bool:
    """Whether a picture shows hardly any wall. A high front without greenery may be plain, or all shop windows."""
    if x.get("wall", 1) > WALLED:
        return False
    return not (x.get("seen_height_m", 0) >= 20 and x["wall_low"] >= 0.1 and x.get("green", 0) < 0.15)


def green(image: Image.Image) -> float:
    """The share of a picture, without its top quarter, that is as green as leaves. House fronts had 0.27 at most."""
    small = np.asarray(image.convert("RGB").resize((200, 200)), np.float32)[50:]
    r, g, b = np.moveaxis(small, -1, 0)
    return round(float(((2 * g - r - b) > 0.06 * (r + g + b)).mean()), 2)


def leafy(image: Image.Image, metres_per_pixel: float) -> float | None:
    """The share of what stands against the sky, in half-metre cells, that is rough but has no straight edge near it.

    Walls have ledges, joints and window frames that run level or upright; trees and hedges have none.
    """
    import cv2

    k = metres_per_pixel / 0.03
    size = max(40, round(image.width * k)), max(40, round(image.height * k))
    small = image.convert("RGB").resize(size, Image.Resampling.BOX if k < 1 else Image.Resampling.BICUBIC)
    metre, cell = 1 / 0.03, 17
    grey = np.asarray(small.convert("L"))[skyline(small, metre)[0] : size[1] - round(metre)]
    high, wide = grey.shape[0] // cell, grey.shape[1] // cell
    if high < 3 or wide < 2:
        return None
    straight = np.zeros((high, wide), np.uint8)
    lines = cv2.createLineSegmentDetector().detect(np.ascontiguousarray(grey))[0]
    for x1, y1, x2, y2 in lines.reshape(-1, 4) if lines is not None else ():
        long = math.hypot(x2 - x1, y2 - y1)
        if long < 14 or 8 < math.degrees(math.atan2(abs(y2 - y1), abs(x2 - x1))) < 82:
            continue
        for t in np.linspace(0, 1, int(long / 6) + 2):
            row, column = int((y1 + (y2 - y1) * t) // cell), int((x1 + (x2 - x1) * t) // cell)
            if 0 <= row < high and 0 <= column < wide:
                straight[row, column] = 1
    near = cv2.dilate(straight, np.ones((3, 3), np.uint8)) > 0
    part = grey[: high * cell, : wide * cell].astype(np.float32)
    fine = (part - cv2.GaussianBlur(part, (0, 0), 3)) ** 2
    rough = np.sqrt(fine.reshape(high, cell, wide, cell).mean((1, 3))) > 6
    return round(float((rough & ~near).mean()), 2)


def slant(image: Image.Image) -> float | None:
    """How many degrees the ledges and window rows of a straightened front lean clockwise; None if that is unclear.

    A level camera at the recorded heading gives 0. The picture is sheared step by step; at the right step its
    ledges fall into the same rows, and the rows differ most from each other.
    """
    grey = np.asarray(image.convert("L").resize((240, max(80, 240 * image.height // image.width))), float)
    edges = np.abs(np.diff(grey[len(grey) // 6 : len(grey) * 4 // 5], axis=0))
    high, wide = edges.shape
    pad = wide // 6 + 2
    if high < 3 * pad:
        return None
    x = np.arange(wide) - wide / 2
    steps = np.arange(-16, 16.5, 1.0)
    rows = np.arange(pad, high - pad)[:, None]
    score = np.array(
        [
            edges[(rows + np.round(np.tan(np.radians(a)) * x)).astype(int), np.arange(wide)].mean(1).var()
            for a in steps
        ]
    )
    best = int(np.argmax(score))
    return float(steps[best]) if score[best] > 1.6 * np.median(score) else None


def _astray(x: dict) -> float:
    """How likely a picture shows the neighbour: a rough position, against the width of the front."""
    error = x.get("position_error_m") or 0
    # Weighing 1 or 2 m against narrow fronts too doubted nearly every house of an old town (Lille: 8 fronts hung, not 42).
    return min(0.95, 1.2 * error / max(x.get("facade_width_m") or 1, 1)) if error > scale.ROUGH else 0.0


def _doubt(x: dict) -> float:
    """How little is known about where the camera faced: ledges that run level, or edges that fit the map."""
    level, found = x.get("slant") is not None, x.get("levelled") or {}
    if not level and x.get("plumb") is None and found.get("agree", 0) < 0.6:
        return 1.0  # a road between hedges fits any map
    if found.get("clear", 0) > 0.05:
        return 0.0 if level else 0.3
    return 0.4 if level else 1.0


def fault(view: View) -> tuple[float, str]:
    """What speaks against a straightened picture, and why; from 1 on it is worse than an empty place."""
    x = view.extra
    reasons = [
        ((x.get("hidden") or 0) * 0.9, "a lorry or tree stands before it"),
        (max((x.get("leafy") or 0) * 2, 1.0 if (x.get("green") or 0) >= 0.5 else 0.0), GREEN),
        (1.0 if bare(x) else 0.0, BARE),
        (_astray(x), "the position of the camera is too rough to tell this house from the next"),
        (abs(x.get("slant") or 0) / LEAN, "its ledges lean, so the pose of the camera is wrong"),
        (abs(x.get("plumb") or 0) / 3.5, "its edges are not upright, so the pose of the camera is wrong"),
        (1.0 if x.get("seen_height_m", 9) < 2.2 else 0.0, "nothing as high as a house stands there"),
        (_doubt(x), "neither the picture nor its ledges confirm that the camera faced this wall"),
    ]
    worst = max(reasons, key=lambda r: r[0])
    return round(worst[0] + 0.1 * sum(r[0] for r in reasons), 2), worst[1]


def skyline(image: Image.Image, metre: float) -> tuple[int, bool]:
    """The row at which something broad begins to stand against the sky, and whether there is sky above it.

    `metre` is in pixels. Wires, poles, lamps and clouds do not count; a tree does. A plain bright wall at the top
    looks like sky, so this can miss a roof line that is cut off.
    """
    step = max(1.0, metre / 10)  # ten centimetres
    small = image.convert("RGB").resize(
        (max(8, round(image.width / step)), max(8, round(image.height / step))), Image.Resampling.BOX
    )
    rgb = np.asarray(small, float)
    grey = rgb.mean(2)
    dy, dx = (
        np.abs(np.diff(grey, axis=0, prepend=grey[:1])),
        np.abs(np.diff(grey, axis=1, prepend=grey[:, :1])),
    )
    blue = rgb[..., 2] - rgb[..., 0]
    even = np.maximum(dx, dy) < 9
    bright = (grey > 95) & ((blue > 12) | ((grey > 185) & (blue > -12)))
    deep = (blue > 40) & (grey > 45)
    # Straight up many cameras see nothing: black, with a soft edge towards the sky, and never below any house.
    nothing = np.logical_and.accumulate(grey < 40, axis=0)
    soft = np.zeros_like(nothing)
    for shift in range(1, 16):  # the edge is up to a metre and a half wide
        soft[shift:] |= nothing[:-shift]
    sky = even & (bright | deep) | nothing | (soft & (np.abs(blue) < 25) & nothing[:1])
    solid = Image.fromarray((~sky).astype(np.uint8) * 255)
    # What is thinner than half a metre goes; what remains gets its size back.
    solid = solid.filter(ImageFilter.MinFilter(5)).filter(ImageFilter.MaxFilter(5))
    share = (np.asarray(solid) > 0).mean(1)
    run = np.convolve(share > 0.2, np.ones(8), "valid") >= 7  # and stays for most of 80 cm
    first = int(np.argmax(run)) if run.any() else len(share)
    return min(image.height, round(first * step)), first >= 3


def join(
    ws: Workspace,
    parts: Sequence[View | None],
    widths: Sequence[float],
    name: str,
    apart: Sequence[int] = (),
) -> tuple[str, bool, str, tuple[float, float]]:
    """One picture of a front from its pieces, which share scale and height, with a metre of sky above.

    A piece without a picture stays grey. After the pieces in `apart` a line says that the next does not fit. Returns the path, whether the roof line is in the picture, the
    path of the same picture with more of the neighbours, and how many metres more on the left and on the right.
    """
    made = [v for v in parts if v]
    scale, height = made[0].extra["metres_per_pixel"], made[0].height
    images, ends = [], [0, 0]
    for k, (v, width) in enumerate(zip(parts, widths, strict=True)):
        if v is None:
            margin = 0.04 * width * ((k == 0) + (k == len(parts) - 1))
            images.append(Image.new("RGB", (round((width + margin) / scale), height), (70, 70, 70)))
            continue
        with Image.open(ws.path(v.path)) as im:
            margin = round(_margin(im.width, scale))
            left, right = 0 if k == 0 else margin, im.width - (0 if k == len(parts) - 1 else margin)
            spare = max(
                0, margin - round((im.width - 2 * margin) * 0.04)
            )  # more of the neighbours than the preview shows
            ends = [spare if k == 0 else ends[0], spare if k == len(parts) - 1 else ends[1]]
            images.append(im.convert("RGB").crop((left, 0, right, im.height)))
    whole = Image.new("RGB", (sum(i.width for i in images), height))
    x = 0
    for im in images:
        whole.paste(im, (x, 0))
        x += im.width
    looks = [skyline(im, 1 / scale) for im, v in zip(images, parts, strict=True) if v]
    sky, roof = min(rows for rows, _ in looks), all(seen for _, seen in looks)
    for k in apart:
        at, half = sum(i.width for i in images[: k + 1]), max(1, round(0.06 / scale))
        whole.paste((70, 70, 70), (at - half, 0, at + half, height))
    whole = whole.crop((0, max(0, round(sky - 1 / scale)), whole.width, whole.height))
    narrow = whole.crop((ends[0], 0, whole.width - ends[1], whole.height))
    licences = [v.provenance.license for v in made]
    credit = "; ".join(dict.fromkeys(x.attribution for x in licences if x.attribution))
    ids = ", ".join(dict.fromkeys(x.id for x in licences))
    told = made[0].camera, credit, ids, made[0].provenance.url, "straightened and joined"
    wide = None
    if any(ends):
        wide = ws.write("street", f"{name}-wide.jpg", shots._jpeg(whole, *told))
    path = ws.write("street", f"{name}.jpg", shots._jpeg(narrow, *told))
    return path, roof, wide or path, (round(ends[0] * scale, 3), round(ends[1] * scale, 3))


def _evened(image: Image.Image, scale: float) -> Image.Image:
    """The front as bright as its neighbours: a bright sky made the camera darken the house below it.

    Colours keep their hue. Where much of the wall is nearly white, its bright tones are drawn apart downwards;
    what the camera has burnt out stays white.
    """
    rgb = np.asarray(image, np.float32)
    grey = rgb.mean(2)
    wall = grey[min(skyline(image, scale)[0], len(grey) - 4) :]
    middle, light = float(np.median(wall)) / 255, float(np.percentile(wall, 90)) / 255
    if middle >= 0.38 or light > 0.85:
        if light > 0.8:
            tone = np.maximum(grey, 1) / 255
            gain = tone ** (0.8 * np.clip((tone - 0.45) / 0.4, 0, 1))
            return Image.fromarray(np.clip(rgb * gain[..., None], 0, 255).astype(np.uint8))
        return image
    gamma = max(math.log(0.40) / math.log(max(middle, 0.02)), 0.62)
    if light > 0.6:  # part of it is in the sun
        gamma = max(gamma, 0.85)
    gain = (np.maximum(grey, 1) / 255) ** (gamma - 1)
    gain = np.minimum(gain, 255 / np.maximum(rgb.max(2), 1))[..., None]
    return Image.fromarray(np.clip(rgb * gain, 0, 255).astype(np.uint8))


def _filling(image: Image.Image, width: int, height: int) -> Image.Image:
    """The middle of a picture, where its subject is, in a slot of that size."""
    k = max(width / image.width, height / image.height)
    if width > height * 1.6:  # a long front: all of it, rather than its middle
        k = width / image.width
    big = image.resize((max(1, round(image.width * k)), max(1, round(image.height * k))))
    x, y = max(0, (big.width - width) // 2), max(0, (big.height - height) // 2)
    return big.crop((x, y, min(big.width, x + width), min(big.height, y + height)))


def _wrapped(draw: ImageDraw.ImageDraw, box: tuple[int, int, int], text: str) -> None:
    """Small text from a corner on, broken to a width."""
    x, y, width = box
    line = ""
    for word in sheet.plain(text).split():
        if line and draw.textlength(f"{line} {word}", sheet._font(12)) > width:
            draw.text((x, y), line, sheet.MUTED, sheet._font(12))
            y, line = y + 15, ""
        line = f"{line} {word}".strip()
    draw.text((x, y), line, sheet.MUTED, sheet._font(12))


def elevation(
    ws: Workspace,
    fronts: Sequence[Front],
    side: str,
    name: str,
    title: str,
    crossings: Sequence[tuple[float, str]] = (),
    whys: dict[int, str] | None = None,
) -> list[str]:
    """One side of the street as one sees it when facing it, every metre the same size, two rows a sheet.

    `crossings` are the streets that leave on this side, by metres along the way; `whys` says for each front by number
    why it, or a part of it, has no picture.
    """
    whys = whys or {}
    row_m, width = 56.0, 1568
    scale = width / row_m
    end, first = max(f.to_m for f in fronts), min(f.from_m for f in fronts)
    # Who walks north and faces the left side has the way ahead on the right hand.
    placed = sorted(((f.from_m - first if side == "left" else end - f.to_m), f.number, f) for f in fronts)
    rows: list[tuple[float, list[tuple[float, Front]]]] = []
    for start, _, f in placed:  # no front is cut in two unless it is longer than a row
        if not rows or start + f.to_m - f.from_m - rows[-1][0] > row_m:
            rows.append((start, []))
        rows[-1][1].append((start, f))
    thumbs = {}
    for f in fronts:
        if f.preview:
            with Image.open(ws.path(f.preview)) as im:
                cut = round(im.width * 0.04 / (f.pieces + 0.08))
                im = im.convert("RGB").crop((cut, 0, im.width - cut, im.height))
                # As in any elevation, a wall at an angle to the street takes up less than its own width.
                size = (f.to_m - f.from_m) * scale, im.height * f.metres_per_pixel * scale
                thumbs[f.number] = _evened(im.resize((max(1, round(size[0])), max(1, round(size[1])))), scale)
    paths = []
    for page in range(0, len(rows), 2):
        part = rows[page : page + 2]
        high = [
            max([thumbs[f.number].height for _, f in r if f.number in thumbs], default=300) + 42
            for _, r in part
        ]
        image = Image.new("RGB", (width, 34 + sum(high)), sheet.PAPER)
        draw = ImageDraw.Draw(image)
        suffix = f"   {page // 2 + 1}/{(len(rows) + 1) // 2}" if len(rows) > 2 else ""
        draw.text((8, 9), sheet.plain(title) + suffix, sheet.INK, sheet._font(16))
        base = 34
        for (origin, row), h in zip(part, high, strict=True):
            base += h
            for at in range(math.ceil(first / 5) * 5, math.floor(end) + 1, 5):
                x = round(((at - first if side == "left" else end - at) - origin) * scale)
                if not 0 <= x < width:
                    continue
                draw.line((x, base - 38, x, base - (30 if at % 10 else 26)), fill=sheet.MUTED)
                if at % 10 == 0:
                    draw.text((x + 3, base - 34), f"{at} m", sheet.MUTED, sheet._font(10))
            # What is between the fronts.
            taken = sorted((f.from_m, f.to_m) for f in fronts)
            holes = [(a[1], b[0]) for a, b in pairwise(taken) if b[0] - a[1] > 4]
            for a, b in holes:
                left_end = (a - first if side == "left" else end - b) - origin
                if not 0 <= left_end < row_m:
                    continue
                x0, wide = round(left_end * scale), round(min(b - a, row_m - left_end) * scale)
                if any(
                    x0 < (s - origin + g.to_m - g.from_m) * scale - 2 and s >= origin
                    for s, g in row
                    if s - origin < left_end
                ):
                    continue
                here = [n for at, n in crossings if a - 3 <= at <= b + 3]
                text = ", ".join(dict.fromkeys(here)) or "no building mapped"
                _wrapped(draw, (x0 + 6, base - 38 - 34, wide - 12), text)
            for start, f in row:
                x, floor = round((start - origin) * scale), base - 38
                if f.number in thumbs:
                    thumb = thumbs[f.number]
                    image.paste(thumb, (x, floor - thumb.height))
                    for k in f.empty_parts:
                        part_w = thumb.width / f.pieces
                        if part_w > 60:
                            at = round(x + k * part_w) + 6, floor - thumb.height + 6, round(part_w) - 12
                            _wrapped(draw, at, whys.get(f.number, "no picture"))
                    if (f.hidden or 0) >= 0.3:
                        draw.text(
                            (x + 4, floor - thumb.height - 16), "partly hidden", sheet.MUTED, sheet._font(12)
                        )
                elif f.oblique:
                    slot = max(12, round((f.to_m - f.from_m) * scale) - 4)
                    with Image.open(ws.path(f.oblique)) as im:
                        a, b = f.oblique_part or (0.0, 1.0)
                        seen_part = im.convert("RGB").crop(
                            (
                                round(a * im.width),
                                0,
                                max(round(b * im.width), round(a * im.width) + 8),
                                im.height,
                            )
                        )
                    small = _filling(seen_part, slot, 260)
                    image.paste(small, (x + 2, floor - small.height))
                    if slot > 40:
                        note = "from the side" if slot > 80 else "aside"
                        draw.text((x + 4, floor - small.height - 16), note, sheet.MUTED, sheet._font(12))
                else:
                    corner = (x + max(4, round((f.to_m - f.from_m) * scale) - 2), floor)
                    draw.rectangle((x + 1, floor - 270, *corner), outline=sheet.MUTED)
                    if corner[0] - x > 60:
                        _wrapped(
                            draw, (x + 6, floor - 262, corner[0] - x - 12), whys.get(f.number, "no picture")
                        )
                text = f"{f.number}" + ("" if f.width_m < 6 else f"  {f.width_m:.0f} m wide")
                draw.text((x + 2, base - 19), text, sheet.MUTED, sheet._font(12))
        out = io.BytesIO()
        image.save(out, "JPEG", quality=88)
        tail = f"-{page // 2 + 1}" if len(rows) > 2 else ""
        paths.append(ws.write("street", f"{name}/{side}{tail}.jpg", out.getvalue()))
    return paths


def name_buildings(fronts: Sequence[Front], place: Place, line: np.ndarray, buildings: list) -> list[Gap]:
    """Give each front its building and that building's height; a gap for buildings at the street without a front.

    `place` has the outlines in the order of `buildings`, and `line` is the way in its metres.
    """
    shown = set()
    for f in fronts:
        h = math.radians(f.facing)
        inward = np.array([math.sin(h), math.cos(h)])
        n = next(
            (n for d in (1.0, 2.0, 3.5) if (n := place.building_at(place.xy(f.at) + inward * d)) is not None),
            None,
        )
        if n is None:
            continue
        shown.add(n)
        f.building, height = buildings[n].id, buildings[n].height
        if height and height.value:
            f.height_m = round(height.value, 1)
            error = f", ± {height.error:.1f} m" if height.error else ""
            f.height_from = f"{height.evidence.value}: {height.method or height.provenance.source}{error}"
    out = []
    fine = plan.finely(line)
    middle, long = (place.a + place.b) / 2, np.linalg.norm(place.b - place.a, axis=1)
    for n in sorted(set(place.owner.tolist()) - shown):
        near = [
            (float(away.min()), i, int(away.argmin()))
            for i in np.flatnonzero((place.owner == n) & (long > 1.5))
            if (away := np.linalg.norm(fine - middle[i], axis=1)).min() < 9
        ]
        near = [x for x in near if place.clear(fine[x[2]], np.array([[*middle[x[1]], 4.0]]))[0]]
        if near:
            _, i, k = min(near)
            what = f"a front of building {buildings[n].id}, near {k:.0f} m"
            why = "its walls near the way do not face it squarely, or it stands behind another front"
            out.append(Gap(what=what, why=why, where=place.world(middle[i])))
    return out


def missing(notes: Sequence[tuple[Front, str, str]]) -> list[Gap]:
    """One gap for each reason, naming every front it holds for."""
    by_reason: dict[str, list[tuple[Front, str]]] = {}
    for f, why, part in notes:
        by_reason.setdefault(why, []).append((f, part))
    return [
        Gap(
            what=("front " if len(fs) == 1 else f"{len(fs)} fronts: ")
            + ", ".join(f"{f.number}" + (f" ({part})" if part else "") for f, part in fs),
            why=why,
            where=fs[0][0].at,
        )
        for why, fs in by_reason.items()
    ]


def nearest(vp: plan.Viewpoints, front: Facade) -> str:
    """Why nothing stands squarely before a front."""
    if not vp.pano.any():
        return "there are no panoramas along here, only flat pictures"
    offset = vp.xy[vp.pano] - front.middle
    ahead = offset @ front.outward > 1
    if not ahead.any():
        return "no panorama was taken on this side of the wall"
    away = float(np.linalg.norm(offset[ahead], axis=1).min())
    if away > 30:
        return "the nearest panorama is more than 30 m away"
    return "the panoramas near it see it too slantingly or behind something"
