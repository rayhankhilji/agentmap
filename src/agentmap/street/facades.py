"""Every building front along a street, straightened, and drawn side by side at one scale."""

from __future__ import annotations

import io
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from agentmap.core import AgentMapError, Gap, View, Workspace

from . import plan, seen, sheet, shots
from .models import Front
from .place import Facade, Place

DEEP = 30.0  # metres from the centreline within which a wall belongs to the street
PIECE = 16.0  # metres of wall one camera shows without smearing the ends
FAULT = 0.3  # from here on another camera is tried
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

    @property
    def pieces(self) -> list[Facade]:
        """The front in parts for one camera each, drawn higher than mapped, since maps often end at the eaves."""
        f, n = self.facade, max(1, math.ceil(self.facade.width / PIECE))
        height = max(22.0, 1.2 * (f.height or 0) + 2)
        return [Facade(f.at(k / n), f.at((k + 1) / n), height) for k in range(n)]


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
        ends = sorted(int(np.argmin(np.linalg.norm(fine - p, axis=1))) for p in (left, right))
        top = float(place.top[i])
        to_wall = -offset[k]
        side = "left" if way[k][0] * to_wall[1] - way[k][1] * to_wall[0] > 0 else "right"
        facade = Facade(left, right, top if math.isfinite(top) else None)
        if ends[1] - ends[0] >= 2:
            found[key] = away, Stretch(facade, side, float(ends[0]), float(ends[1]))
    # Of walls one behind the other, such as a set-back wing, the one at the pavement counts.
    out: list[Stretch] = []
    for _, new in sorted(found.values(), key=lambda t: t[0]):
        covered = sum(
            max(0, min(new.to_m, o.to_m) - max(new.from_m, o.from_m)) for o in out if o.side == new.side
        )
        if covered < 0.5 * (new.to_m - new.from_m):
            out.append(new)
    return sorted(out, key=lambda w: (w.side, w.from_m))


def cameras(vp: plan.Viewpoints, place: Place, piece: Facade, most: int = 3) -> list[plan.Sight]:
    """Panoramas standing squarely in front of a piece of wall, best first, a few metres apart."""
    offset = vp.xy - piece.middle
    front, aside = offset @ piece.outward, offset @ piece.along
    away = np.hypot(front, aside)
    fine = np.minimum(vp.density * 57.3 / np.maximum(away, 1), 120) * (front / np.maximum(away, 1)) ** 2
    promising = np.argsort(-np.where(vp.pano & (front > 2) & (away < 45), fine, 0))[:25]
    good = [s for s in plan.sights(vp, place, piece, 45, promising) if s.visible > 0.6 and vp.pano[s.index]]
    good.sort(key=lambda s: -s.visible * min(s.px_per_m, 120) * math.cos(math.radians(s.side)) ** 2)
    out: list[plan.Sight] = []
    for s in good:
        if all(np.linalg.norm(vp.xy[s.index] - vp.xy[o.index]) > 3 for o in out):
            out.append(s)
        if len(out) == most:
            break
    return out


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


def judge(ws: Workspace, views: Sequence[View]) -> None:
    """Note on each straightened view how much a lorry or tree hides, and whether it leans."""
    parts, count = [], []
    for v in views:
        with Image.open(ws.path(v.path)) as im:
            im = im.convert("RGB")
        v.extra["slant"] = slant(im)
        new = tiles(im, v.extra["metres_per_pixel"])
        parts += new
        count.append(len(new))
    if not views or not seen.available():
        return
    try:
        kinds = seen.kinds(parts, SURE)
    except AgentMapError:  # the model could not be fetched
        return
    ends = np.cumsum(count)
    for v, a, b in zip(views, ends - count, ends, strict=True):
        mine = kinds[a:b]
        v.extra["hidden"] = round(sum(k in ("vehicle", "tree") for k in mine) / len(mine), 2)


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


def fault(view: View) -> float:
    """What speaks against a picture of a front: 0 for nothing, 1 for a house one cannot see or trust."""
    return (view.extra.get("hidden") or 0) + 0.12 * max(0.0, abs(view.extra.get("slant") or 0) - 2)


def _sky(image: Image.Image, metre: float) -> tuple[int, bool]:
    """How many rows from the top are nothing but sky, and whether the first half metre is mostly sky.

    A plain bright wall there looks the same, so this can miss a roof line that is cut off.
    """
    grey = np.asarray(image.convert("L").resize((200, image.height)), float)[:, 8:-8]
    plain = (np.abs(np.diff(grey, axis=1)) < 6).mean(1)
    light = np.median(grey, axis=1) > 90
    rows = (plain > 0.97) & light
    first = max(3, round(metre / 2))
    # Clouds and the seam between two cameras are not perfectly plain.
    return int(np.argmin(rows)) if not rows.all() else 0, bool(
        (plain[:first] > 0.9).mean() > 0.8 and light[0]
    )


def join(ws: Workspace, parts: Sequence[View | None], widths: Sequence[float], name: str) -> tuple[str, bool]:
    """One picture of a front from its pieces, which share scale and height, with a metre of sky above.

    A piece without a picture stays grey. Returns the path, and whether the roof line is in the picture.
    """
    made = [v for v in parts if v]
    scale, height = made[0].extra["metres_per_pixel"], made[0].height
    images = []
    for k, (v, width) in enumerate(zip(parts, widths, strict=True)):
        if v is None:
            margin = 0.04 * width * ((k == 0) + (k == len(parts) - 1))
            images.append(Image.new("RGB", (round((width + margin) / scale), height), (70, 70, 70)))
            continue
        with Image.open(ws.path(v.path)) as im:
            margin = round(im.width * 0.04 / 1.08)
            left, right = 0 if k == 0 else margin, im.width - (0 if k == len(parts) - 1 else margin)
            images.append(im.convert("RGB").crop((left, 0, right, im.height)))
    whole = Image.new("RGB", (sum(i.width for i in images), height))
    x = 0
    for im in images:
        whole.paste(im, (x, 0))
        x += im.width
    looks = [_sky(im, 1 / scale) for im, v in zip(images, parts, strict=True) if v]
    sky, roof = min(rows for rows, _ in looks), all(seen for _, seen in looks)
    whole = whole.crop((0, max(0, round(sky - 1 / scale)), whole.width, whole.height))
    licences = [v.provenance.license for v in made]
    credit = "; ".join(dict.fromkeys(x.attribution for x in licences if x.attribution))
    ids = ", ".join(dict.fromkeys(x.id for x in licences))
    data = shots._jpeg(whole, made[0].camera, credit, ids, made[0].provenance.url, "straightened and joined")
    return ws.write("street", f"{name}.jpg", data), roof


def elevation(ws: Workspace, fronts: Sequence[Front], side: str, name: str, title: str) -> list[str]:
    """One side of the street as one sees it when facing it, every metre the same size, two rows a sheet."""
    row_m, width = 56.0, 1568
    scale = width / row_m
    end, first = max(f.to_m for f in fronts), min(f.from_m for f in fronts)
    # Who walks north and faces the left side has the way ahead on the right hand.
    placed = sorted(((f.from_m - first if side == "left" else end - f.to_m), f.number, f) for f in fronts)
    rows: list[tuple[float, list[tuple[float, Front]]]] = []
    for start, _, f in placed:  # no front is cut in two unless it is longer than a row
        if not rows or start + f.width_m - rows[-1][0] > row_m:
            rows.append((start, []))
        rows[-1][1].append((start, f))
    thumbs = {}
    for f in fronts:
        if f.preview:
            with Image.open(ws.path(f.preview)) as im:
                cut = round(im.width * 0.04 / (f.pieces + 0.08))
                im = im.convert("RGB").crop((cut, 0, im.width - cut, im.height))
                size = f.width_m * scale, im.height * f.metres_per_pixel * scale
                thumbs[f.number] = im.resize((max(1, round(size[0])), max(1, round(size[1]))))
    paths = []
    for page in range(0, len(rows), 2):
        part = rows[page : page + 2]
        high = [
            max([thumbs[f.number].height for _, f in r if f.number in thumbs], default=300) + 26
            for _, r in part
        ]
        image = Image.new("RGB", (width, 34 + sum(high)), sheet.PAPER)
        draw = ImageDraw.Draw(image)
        suffix = f"   {page // 2 + 1}/{(len(rows) + 1) // 2}" if len(rows) > 2 else ""
        draw.text((8, 9), title + suffix, sheet.INK, sheet._font(16))
        base = 34
        for (origin, row), h in zip(part, high, strict=True):
            base += h
            for start, f in row:
                x, floor = round((start - origin) * scale), base - 22
                if f.number in thumbs:
                    image.paste(thumbs[f.number], (x, floor - thumbs[f.number].height))
                else:
                    corner = (x + round(f.width_m * scale) - 2, floor)
                    draw.rectangle((x + 1, floor - 270, *corner), outline=sheet.MUTED)
                    draw.text((x + 6, floor - 262), "none", sheet.MUTED, sheet._font(12))
                text = f"{f.number}  {f.from_m:.0f} m" + ("" if f.width_m < 6 else f"  {f.width_m:.0f} wide")
                draw.text((x + 2, floor + 3), text, sheet.MUTED, sheet._font(12))
        out = io.BytesIO()
        image.save(out, "JPEG", quality=88)
        tail = f"-{page // 2 + 1}" if len(rows) > 2 else ""
        paths.append(ws.write("street", f"{name}/{side}{tail}.jpg", out.getvalue()))
    return paths


def missing(f: Front, why: str, part: str = "") -> Gap:
    return Gap(what=f"{part}front {f.number}, {f.side} at {f.from_m:.0f} m", why=why, where=f.at)
