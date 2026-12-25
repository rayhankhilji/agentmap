"""Windows, doors, railings, balconies, shutters, awnings: ready to place, every size a parameter.

All of them are drawn around their bottom centre with z = 0 on the wall face. Names in `materials` are looked up in
the model, so one element can be painted many ways.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from agentmap.core import AgentMapError

from .facade import Element, ledge
from .geo import Geo
from .ops import bar, extrude, face, sweep, tube
from .scene import Material
from .shape import arc, ccw, moulding, offset, opening


def _poly(p):
    from shapely.geometry import Polygon

    return Polygon(p).buffer(0)


def _rings(shape) -> list[np.ndarray]:
    parts = getattr(shape, "geoms", [shape])
    return [ccw(np.array(p.exterior.coords)) for p in parts if p.geom_type == "Polygon" and p.area > 1e-5]


def panes(
    outline,
    columns: int | Sequence[float] = 2,
    rows: Sequence[float] = (),
    frame: float = 0.06,
    bar: float = 0.04,
    meeting: float | None = None,
    foot: float | None = None,
) -> list[np.ndarray]:
    """The glass areas of a window. `columns` is a count or the u positions of the uprights; `rows` are heights
    of cross bars. `meeting` is the width of the middle upright of a pair of casements, `foot` the bottom rail."""
    o = ccw(outline)
    lo, hi = o.min(0), o.max(0)
    inner = _poly(offset(o, -frame))
    if foot:
        inner = inner.intersection(
            _poly([(lo[0], lo[1] + foot), (hi[0], lo[1] + foot), (hi[0], hi[1]), (lo[0], hi[1])])
        )
    if isinstance(columns, int):
        ups = np.linspace(lo[0], hi[0], columns + 1)[1:-1]
    else:
        ups = np.asarray(columns, float)
    mid = (lo[0] + hi[0]) / 2
    for x in ups:
        b = (meeting if meeting and abs(x - mid) < 1e-6 else bar) / 2
        inner = inner.difference(_poly([(x - b, lo[1]), (x + b, lo[1]), (x + b, hi[1]), (x - b, hi[1])]))
    for y in rows:
        b = bar / 2
        inner = inner.difference(_poly([(lo[0], y - b), (hi[0], y - b), (hi[0], y + b), (lo[0], y + b)]))
    return _rings(inner)


def glazing(
    outline,
    glass_areas: list[np.ndarray],
    z: float,
    frame: str = "frame",
    glass: str = "glass",
    depth: float = 0.06,
) -> Geo:
    """Joinery with real depth: the frame is one solid with a hole per pane, the glass sits in its middle."""
    out = [extrude(outline, z, z + depth, frame, glass_areas, bottom=False)]
    out += [face(p, glass, z=z + depth * 0.35) for p in glass_areas]
    return Geo.join(out)


def surround(
    outline,
    width: float,
    depth: float = 0.05,
    material: str = "stone",
    ears: tuple[float, float] | None = None,
    bead: float = 0.0,
    foot: bool = False,
) -> Geo:
    """A flat architrave around an opening. `ears` = (width, height) of crossettes at the top corners,
    `bead` a raised edge along the outside, `foot` continues it under the opening."""
    o = ccw(outline)
    big = _poly(offset(o, width))
    lo, hi = o.min(0), o.max(0)
    if ears:
        e, h = ears
        top = hi[1] + width
        big = big.union(_poly([(lo[0] - width - e, top - h), (hi[0] + width + e, top - h),
                               (hi[0] + width + e, top), (lo[0] - width - e, top)]))  # fmt: skip
    if not foot:
        far = 1e3
        big = big.intersection(_poly([(-far, lo[1]), (far, lo[1]), (far, far), (-far, far)]))
    ring = big.difference(_poly(o))
    out = []
    for p in getattr(ring, "geoms", [ring]):
        holes = [np.array(i.coords) for i in p.interiors]
        out.append(extrude(np.array(p.exterior.coords), 0, depth, material, holes, bottom=False))
    if bead:
        rim = big.difference(big.buffer(-bead, join_style="mitre"))
        if not foot:
            rim = rim.intersection(
                _poly([(-far, lo[1] + 1e-4), (far, lo[1] + 1e-4), (far, far), (-far, far)])
            )
            rim = rim.difference(_poly([(lo[0] - width + bead, lo[1]), (hi[0] + width - bead, lo[1]),
                                        (hi[0] + width - bead, lo[1] + bead), (lo[0] - width + bead, lo[1] + bead)]))  # fmt: skip
        for p in getattr(rim, "geoms", [rim]):
            if p.area > 1e-5:
                out.append(extrude(np.array(p.exterior.coords), depth, depth + bead * 0.6, material,
                                   [np.array(i.coords) for i in p.interiors], bottom=False))  # fmt: skip
    return Geo.join(out)


CORNICE = moulding(("line", 0.03, 0.0), ("ovolo", 0.05, 0.06), ("line", 0.1, 0.0), ("line", 0.0, 0.1),
                   ("line", 0.02, 0.0), ("cyma", 0.07, 0.09), ("line", 0.0, 0.03))  # fmt: skip


def fit(profile, out: float, up: float) -> np.ndarray:
    """A profile scaled to a given projection and height."""
    p = np.asarray(profile, float)
    return p * (out / max(p[:, 0].max(), 1e-9), up / max(np.ptp(p[:, 1]), 1e-9))


def shutter(
    width: float, height: float, material: str = "shutter", thick: float = 0.035, slats: float = 0.06
) -> Geo:
    """One louvred leaf, bottom left at the origin, lying in the wall plane."""
    r = min(0.07, width / 4)
    rows = max(1, round(height / 1.2))
    out = [bar(0, r, 0, height, 0, thick, material), bar(width - r, width, 0, height, 0, thick, material)]
    ys = np.linspace(0, height - r, rows + 1)
    out += [bar(r, width - r, y, y + r, 0, thick, material, "-x +x") for y in ys]
    for a, b in zip(ys[:-1] + r, ys[1:], strict=True):
        n = max(1, round((b - a) / slats))
        s = (b - a) / n
        y = a + s * np.arange(n)
        q = np.array([[[r, k, thick * 0.9], [width - r, k, thick * 0.9], [width - r, k + s, thick * 0.1],
                       [r, k + s, thick * 0.1]] for k in y]).reshape(-1, 3)  # fmt: skip
        k = np.arange(n)[:, None] * 4
        front = np.concatenate([k + [0, 1, 2], k + [0, 2, 3]])
        out.append(Geo.of(material, q, np.concatenate([front, front[:, ::-1]])))
    return Geo.join(out)


def window(
    width: float,
    height: float,
    head: str = "flat",
    rise: float | None = None,
    *,
    name: str = "window",
    reveal: float = 0.25,
    columns: int | Sequence[float] = 2,
    rows: Sequence[float] = (),
    frame: float = 0.06,
    bars: float = 0.05,
    meeting: float | None = 0.11,
    foot: float | None = 0.12,
    shutters: str | None = None,
    leaf: float | None = None,
    materials: dict[str, str] | None = None,
    curtains: float = 0.0,
    net: float = 0.0,
) -> Element:
    """A glazed opening of any head shape, set back `reveal` metres in the wall.

    `shutters`: "folded" (stacked in the reveal on both sides, `leaf` wide), "closed", "open" (flat on the wall).
    `curtains` is the share of the width covered on each side, `net` the share of the height veiled from below;
    both are glass of the material "curtain", so they mirror the sky like the rest.
    Combine with `surround`, `ledge`, `guard`: `window(...).plus(surround(...), ...)`.
    """
    m = {"frame": "frame", "glass": "glass", "shutter": "shutter"} | (materials or {})
    o = opening(width, height, head, rise)
    glass = panes(o, columns, rows, frame, bars, meeting, foot)
    parts = [glazing(o, glass, -reveal, m["frame"], m["glass"])]
    if curtains or net:
        a, top = width / 2 * (1 - 2 * curtains), height * net
        far = 1e3
        cloth = _poly([(-far, -far), (far, -far), (far, far), (-far, far)])
        cloth = cloth.difference(_poly([(-a, top), (a, top), (a, far), (-a, far)])) if a > 0 else cloth
        z = -reveal + 0.06 * 0.35
        clear, veiled = [], []
        for p in map(_poly, glass):
            clear += _rings(p.difference(cloth))
            veiled += _rings(p.intersection(cloth))
        parts = [extrude(o, -reveal, -reveal + 0.06, m["frame"], glass, bottom=False)]
        parts += [face(p, m["glass"], z=z) for p in clear] + [
            face(p, m.get("curtain", "curtain"), z=z) for p in veiled
        ]
    if shutters:
        n = 2 if shutters != "closed" else 4
        w = leaf or (width / 2 if shutters == "open" else 0.16 if shutters == "folded" else width / 4)
        s = shutter(w, height - 0.04, m["shutter"]).move(0, 0.02, 0)
        right = s.transform(np.diag([-1.0, 1, 1, 1]))
        if shutters == "folded":
            parts += [s.move(-width / 2, 0, -reveal + 0.1), right.move(width / 2, 0, -reveal + 0.1)]
        elif shutters == "open":
            parts += [right.move(-width / 2, 0, 0.02), s.move(width / 2, 0, 0.02)]
        elif shutters == "closed":
            parts += [s.move(-width / 2 + k * w, 0, -0.08) for k in range(n)]
        else:
            raise AgentMapError(f"unknown shutters {shutters!r}; available: folded, open, closed")
    return Element(name, Geo.join(parts), "window", o, reveal)


def panel_door(
    width: float,
    height: float,
    head: str = "flat",
    rise: float | None = None,
    *,
    name: str = "door",
    reveal: float = 0.3,
    leaves: int = 2,
    panels: Sequence[tuple[float, float]] = ((0.08, 0.35), (0.4, 0.95)),
    leaf_height: float | None = None,
    fanlight: str = "wood",
    material: str = "wood",
    glass: str = "glass",
    depth: float = 0.08,
) -> Element:
    """A panelled door. `panels` are (bottom, top) shares of the leaf height; `leaf_height` leaves room for a
    fanlight above, filled with "wood", "glass" or "panes" (two glazed fields in wood)."""
    o = opening(width, height, head, rise)
    h = leaf_height or height
    z = -reveal
    out = [face(o, material, z=z)]
    w = width / leaves
    for i in range(leaves):
        x0 = -width / 2 + i * w
        for a, b in panels:
            m = min(0.14, w * 0.14)
            box_ = np.array([[x0 + m, a * h], [x0 + w - m, a * h], [x0 + w - m, b * h], [x0 + m, b * h]])
            bead = [(0.0, 0.0), (0.0, depth * 0.55), (0.03, depth * 0.3), (0.05, 0.0)]
            out.append(sweep(box_, np.array(bead) * (1, 1) + (0, z), material, closed=True, left=True))
            field_ = offset(box_, -0.11)
            out.append(extrude(field_, z, z + depth * 0.3, material, bottom=False))
        if i:
            out.append(bar(x0 - 0.05, x0 + 0.05, 0, h, z, z + depth * 0.9, material, "-z"))
    if h < height - 1e-6:
        out.append(bar(-width / 2, width / 2, h - 0.02, h + 0.16, z, z + depth * 1.6, material, "-z"))
        above = _poly(o).intersection(
            _poly([(-width, h + 0.16), (width, h + 0.16), (width, height), (-width, height)])
        )
        top = _rings(above)[0]
        if fanlight != "wood":
            g = panes(
                top, leaves if fanlight == "panes" else 1, (), 0.16 if fanlight == "panes" else 0.07, 0.4
            )
            out.append(glazing(top, g, z, material, glass, depth * 0.8))
        else:
            out.append(
                sweep(offset(top, -0.1), [(0, z), (0, z + depth * 0.5), (0.04, z)], material, True, left=True)
            )
    return Element(name, Geo.join(out), "door", o, reveal)


def console(depth: float, height: float, width: float, material: str = "stone") -> Geo:
    """A scrolled bracket under a balcony or cornice: top at v = 0, back on the wall, centred on u = 0."""
    t = np.linspace(0, 1, 9)
    foot = depth * 0.28
    # An S from the nose down to the wall: full at the top, hollow below.
    y = -height * (0.18 + 0.82 * t)
    x = foot + (depth - foot) * (1 - t) ** 1.6 * (1 + 0.55 * t)
    prof = np.vstack([[0, 0], [depth, 0], np.column_stack([x, y]), [0, -height]])
    side = ccw(prof)
    # Drawn in (w, v), extruded along u.
    turn = np.array([[0.0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1]])
    solid = extrude(side * (-1, 1), -width / 2, width / 2, material)
    cap = bar(-width / 2 - 0.012, width / 2 + 0.012, -height * 0.14, 0, 0, depth + 0.012, material, "-z +y")
    return solid.transform(turn) + cap


def _stick(a, b, t: float, material: str) -> Geo:
    return tube([a, b], t / math.sqrt(2), material, 4)


def motif(kind: str, width: float, height: float, bar_: float = 0.014, material: str = "iron") -> Geo:
    """An ornamental railing panel, centred on x, standing on y = 0. "rings": a circle between two lozenges;
    "cross": a saltire; "lattice": a diamond net."""
    a, t = width / 2, bar_
    lines: list[tuple[np.ndarray, bool]] = []
    if kind == "rings":
        r = min(a * 0.62, height * 0.13)
        c = height / 2
        ring = arc(0, c, r, 0, 360, 0.02)[:-1]
        lines.append((np.column_stack([ring, np.zeros(len(ring))]), True))
        d = (height / 2 - r) / 2
        for y in (d, height - d):
            loz = np.array([[0, y - d, 0], [a * 0.8, y, 0], [0, y + d, 0], [-a * 0.8, y, 0.0]])
            lines += [(loz[[k, (k + 1) % 4]], False) for k in range(4)]
    elif kind == "cross":
        lines += [
            (np.array([[-a, 0, 0], [a, height, 0.0]]), False),
            (np.array([[-a, height, 0], [a, 0, 0.0]]), False),
        ]
    elif kind == "lattice":
        n = max(1, round(width / (height * 0.62)))
        s = width / n
        for i in range(n):
            x = -a + i * s
            lines.append((np.array([[x, 0, 0], [x + s, height, 0.0]]), False))
            lines.append((np.array([[x, height, 0], [x + s, 0, 0.0]]), False))
            lines.append((np.array([[x, height / 2, 0], [x + s / 2, 0, 0.0]]), False))
            lines.append((np.array([[x, height / 2, 0], [x + s / 2, height, 0.0]]), False))
            lines.append((np.array([[x + s / 2, 0, 0], [x + s, height / 2, 0.0]]), False))
            lines.append((np.array([[x + s / 2, height, 0], [x + s, height / 2, 0.0]]), False))
    else:
        raise AgentMapError(f"unknown motif {kind!r}; available: rings, cross, lattice")
    return Geo.join(tube(p, t * 0.7, material, 4, closed) for p, closed in lines)


def railing(
    length: float,
    height: float = 0.95,
    spacing: float = 0.13,
    *,
    panel: str | None = None,
    panel_width: float = 0.36,
    material: str = "iron",
    bar_: float = 0.016,
    rail: float = 0.045,
    lift: float = 0.06,
) -> Geo:
    """A straight iron railing from u = 0 to `length`, standing on v = 0 at w = 0, starting with its ornamental
    panel when one is named. Repeat it as a module along a balcony."""
    out = [
        bar(0, length, height - rail * 0.5, height, -rail / 2, rail / 2, material, "-x +x"),
        bar(0, length, lift, lift + bar_ * 1.3, -bar_ * 0.7, bar_ * 0.7, material, "-x +x"),
    ]
    x0 = 0.0
    top = height - rail * 0.5
    if panel:
        for x in (0.0, panel_width):
            out.append(_stick((x, 0, 0), (x, top, 0), bar_ * 1.5, material))
        out.append(motif(panel, panel_width, top - lift, material=material).move(panel_width / 2, lift))
        x0 = panel_width
    n = max(1, round((length - x0) / spacing))
    for x in x0 + (length - x0) / n * np.arange(1, n):
        out.append(_stick((x, lift, 0), (x, top, 0), bar_, material))
    if not panel:
        out.append(_stick((0, 0, 0), (0, top, 0), bar_ * 1.5, material))
    return Geo.join(out)


def guard(
    width: float, height: float, out: float = 0.1, panel: str = "lattice", material: str = "iron"
) -> Geo:
    """A low iron guard in front of a window, centred, standing `out` metres off the wall."""
    a = width / 2
    net = motif(panel, width, height, 0.014, material).move(0, 0, out)
    rails = [bar(-a, a, y, y + 0.02, out - 0.012, out + 0.012, material) for y in (0, height - 0.02)]
    ends = [
        bar(x - 0.008, x + 0.008, y, y + 0.016, 0, out, material, "-z")
        for x in (-a, a)
        for y in (0, height - 0.02)
    ]
    posts = [bar(x - 0.009, x + 0.009, 0, height, out - 0.009, out + 0.009, material) for x in (-a, a)]
    return Geo.join([net, *rails, *ends, *posts])


def awning(
    width: float, out: float, drop: float, valance: float = 0.25, material: str = "awning", iron: str = "iron"
) -> Geo:
    """A fabric shop awning: top edge at v = 0 on the wall, front edge `out` metres away and `drop` lower."""
    a = width / 2
    v = np.array([[-a, -drop, out], [a, -drop, out], [a, 0, 0], [-a, 0, 0]], float)
    cloth = Geo.of(material, v, [[0, 1, 2], [0, 2, 3]])
    skirt = bar(-a, a, -drop - valance, -drop, out - 0.004, out + 0.004, material)
    ends = [Geo.of(material, [[x, -drop, out], [x, 0, 0], [x, -drop, 0]], [[0, 1, 2]]) for x in (-a, a)]
    cheeks = Geo.join([e + e.flipped() for e in ends])
    arms = [
        _stick((x, -drop + 0.02, out - 0.03), (x, -drop - 0.1, 0), 0.03, iron) for x in (-a + 0.1, a - 0.1)
    ]
    return Geo.join([cloth, cloth.flipped().move(0, -0.006), skirt, cheeks, *arms])


def pediment(width: float, rise: float, profile, material: str = "stone", depth: float = 0.05) -> Geo:
    """A triangular pediment standing on v = 0: a filled field with a raking moulding. `profile` is (out, up)."""
    a = width / 2
    tri = np.array([[-a, 0], [a, 0], [0, rise]], float)
    p = np.asarray(profile, float)
    # The moulding's height runs outwards from the slope, its projection comes out of the wall.
    rake = sweep([(a, 0), (0, rise), (-a, 0)], p[:, ::-1], material)
    base = bar(-a, a, -0.06, 0, 0, p[:, 0].max() * 0.8, material)
    return Geo.join([extrude(tri, 0, depth, material, bottom=False), rake, base])


def photo_face(
    shot, origin, right, up, ppm: float = 120, name: str = "photo", **material
) -> tuple[Geo, Material]:
    """A flat rectangle in space that shows exactly what a photo shows there: signs, shop windows, plaques.

    `origin` is its bottom left corner, `right` and `up` its edges as vectors, all in the local frame. Returns the
    face in the local frame and its material. Light, shadow and whatever stood in front are part of the picture.
    """
    o, r, t = (np.asarray(x, float) for x in (origin, right, up))
    w, h = float(np.linalg.norm(r)), float(np.linalg.norm(t))
    nu, nv = max(2, round(w * ppm)), max(2, round(h * ppm))
    gu, gv = np.meshgrid((np.arange(nu) + 0.5) / nu, 1 - (np.arange(nv) + 0.5) / nv)
    px, depth = shot.pose.project((o + gu[..., None] * r + gv[..., None] * t).reshape(-1, 3))
    if (depth <= 0).any():
        raise AgentMapError("part of this face lies behind the camera of the photo")
    shrink = max(1.0, shot.pose.focal / (ppm * float(np.median(depth))))
    image = shot.sample(px.reshape(nv, nu, 2), shrink)
    geo = Geo.of(name, [o, o + r, o + r + t, o + t], [[0, 1, 2], [0, 2, 3]], [[0, 0], [w, 0], [w, h], [0, h]])
    if shot.id:
        material.setdefault("pictures", (shot.id,))
    return geo, Material(name, texture=image, size=(w, h), **material)


def drape(geo: Geo, shots, plane, material: str, *, u: float = 0.0, v: float = 0.0, w: float = 0.0,
          ppm: float = 130, gain=1.0, **look) -> tuple[Geo, Material]:  # fmt: skip
    """Put real photos on an element: its geometry keeps its relief and takes the pixels seen straight on.

    The element stands at (u, v) on `plane`; the photos are read at depth `w`. With several shots each pixel is
    their median, which removes people, cars and reflections that only one of them has. `gain` (one number or one per
    channel, linear light) turns the photo's exposure into surface colour.
    """
    from .glb import linear
    from .plane import rectify
    from .render import srgb

    lo, hi = geo.bounds[0], geo.bounds[1]
    size = (float(hi[0] - lo[0]), float(hi[1] - lo[1]))
    area = (u + float(lo[0]), u + float(hi[0])), (v + float(lo[1]), v + float(hi[1]))
    stack = np.stack([rectify(s, plane, *area, ppm, w) for s in shots])
    image = np.median(stack, 0)
    table = np.array(linear(np.arange(256) / 255))
    image = (srgb(table[np.round(image).astype(int)] * np.asarray(gain)) * 255 + 0.5).astype(np.uint8)
    skin = geo.material(material)
    part = skin.parts[material]
    part.uv = part.v[:, :2] - lo[:2]
    look.setdefault("pictures", tuple(s.id for s in shots if s.id))
    return skin, Material(material, texture=image, size=size, **look)


def voussoirs(width: float, spring: float, band: float, depth: float, material: str = "stone", bead: float = 0.04,
              head: str = "round", rise: float | None = None) -> Geo:  # fmt: skip
    """The moulded ring (archivolt) around an arched opening of this width, springing at height `spring`."""
    from .shape import head as arch

    p = arch(width, head, rise) + (0, spring)
    prof = [(0, 0), (0, depth * 0.55), (band * 0.45, depth * 0.55), (band * 0.45, depth * 0.8),
            (band - bead, depth * 0.8), (band - bead, depth * 1.25), (band, depth * 1.25), (band, 0)]  # fmt: skip
    return sweep(p, prof, material)


__all__ = [
    "CORNICE", "awning", "console", "drape", "fit", "glazing", "guard", "ledge", "motif", "panel_door", "panes", "pediment", "photo_face",
    "railing",
    "shutter", "surround", "voussoirs", "window",
]  # fmt: skip
