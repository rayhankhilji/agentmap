"""Flat outlines: openings, mouldings and paths as n x 2 arrays in metres, counter-clockwise when closed."""

from __future__ import annotations

import math

import numpy as np

from agentmap.core import AgentMapError

HEADS = ("flat", "round", "segmental", "pointed", "keel", "horseshoe", "basket")


def rect(width: float, height: float, x: float = 0.0, y: float = 0.0) -> np.ndarray:
    """A rectangle standing on (x, y), centred on x."""
    a, b = x - width / 2, x + width / 2
    return np.array([[a, y], [b, y], [b, y + height], [a, y + height]], float)


def arc(cx: float, cy: float, r: float, start: float, end: float, tolerance: float = 0.002) -> np.ndarray:
    """Points on a circle from one angle to another (degrees). `tolerance` is the largest gap between the
    chords and the true curve, as a share of the radius, so arcs of any size look equally round."""
    turn = 2 * math.acos(1 - tolerance)
    n = max(2, math.ceil(abs(math.radians(end - start)) / turn))
    a = np.radians(np.linspace(start, end, n + 1))
    return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])


def head(width: float, kind: str = "flat", rise: float | None = None) -> np.ndarray:
    """The top edge of an opening from right springing to left springing, springing line at y = 0.

    flat; round (semicircle); segmental (`rise`); basket (three-centred, `rise`); pointed (two arcs, `rise`);
    keel (ogee-tipped, `rise`); horseshoe (`rise` above the springing, wider than the opening).
    """
    a = width / 2
    if kind == "flat":
        return np.array([[a, 0.0], [-a, 0.0]])
    if kind == "round" or (kind == "segmental" and rise is not None and rise >= a):
        return arc(0, 0, a, 0, 180)
    if kind == "segmental":
        h = rise if rise is not None else width / 8
        r = (a * a + h * h) / (2 * h)
        t = math.degrees(math.asin(min(1.0, a / r)))
        return arc(0, h - r, r, 90 - t, 90 + t)
    if kind == "pointed":
        h = rise if rise is not None else a * math.sqrt(3)
        if h <= a:
            raise AgentMapError(f"a pointed arch of width {width} needs a rise above {a}, not {h}")
        r = (a * a + h * h) / (2 * a)
        t = math.degrees(math.atan2(h, r - a))
        right = arc(a - r, 0, r, 0, t)
        return np.vstack([right, right[-2::-1] * (-1, 1)])
    if kind == "keel":
        h = rise if rise is not None else a * 1.15
        t = np.linspace(0, 1, 13)[:, None]
        # Cubic with a vertical start at the springing and a rising tangent at the tip.
        p = np.array([[a, 0], [a, h * 0.62], [a * 0.42, h * 0.80], [0, h]])
        b = (1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t**2 * p[2] + t**3 * p[3]
        return np.vstack([b, b[-2::-1] * (-1, 1)])
    if kind == "horseshoe":
        h = rise if rise is not None else a * 1.35
        r = (a * a + h * h) / (2 * h)
        t = math.degrees(math.asin(min(1.0, (h - r) / r)))
        return arc(0, h - r, r, -t, 180 + t)
    if kind == "basket":
        h = rise if rise is not None else a * 0.6
        if h >= a:
            raise AgentMapError(f"a basket arch of width {width} needs a rise below {a}, not {h}")
        r1 = h * 0.62
        k = a - r1
        r2 = (k * k + h * h - r1 * r1) / (2 * (h - r1))
        t = math.degrees(math.atan2(r2 - h, k))
        right = arc(k, 0, r1, 0, t)
        top = arc(0, h - r2, r2, t, 180 - t)
        return np.vstack([right[:-1], top, (right * (-1, 1))[-2::-1]])
    raise AgentMapError(f"unknown arch {kind!r}; available: {', '.join(HEADS)}")


def opening(
    width: float, height: float, kind: str = "flat", rise: float | None = None, x: float = 0.0, y: float = 0.0
) -> np.ndarray:
    """Outline of a door or window of total `height`, standing on (x, y): the sill from left to right,
    then the head from right to left."""
    top = head(width, kind, rise)
    spring = height - float(top[:, 1].max())
    if spring < -1e-9:
        raise AgentMapError(
            f"a {kind} head {top[:, 1].max():.2f} m high does not fit an opening of {height} m"
        )
    pts = np.vstack([[[-width / 2, 0], [width / 2, 0]], top + (0, spring)])
    keep = np.linalg.norm(pts - np.roll(pts, 1, 0), axis=1) > 1e-7
    return pts[keep] + (x, y)


def area(p) -> float:
    """Signed area; positive when counter-clockwise."""
    p = np.asarray(p, float)
    q = np.roll(p, -1, 0)
    return float((p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]).sum() / 2)


def ccw(p) -> np.ndarray:
    p = np.asarray(p, float)
    if len(p) > 1 and np.allclose(p[0], p[-1]):
        p = p[:-1]
    return p if area(p) >= 0 else p[::-1]


def mitres(path, closed: bool) -> np.ndarray:
    """For each vertex, the vector that moves it 1 m to the right of the walking direction, corners sharp."""
    p = np.asarray(path, float)
    d = np.roll(p, -1, 0) - p
    if not closed:
        d[-1] = d[-2]
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    prev = np.roll(d, 1, 0)
    if not closed:
        prev[0] = d[0]
    n, m = np.column_stack([d[:, 1], -d[:, 0]]), np.column_stack([prev[:, 1], -prev[:, 0]])
    s = n + m
    return s / np.maximum((s * n).sum(1, keepdims=True), 0.15)


def offset(outline, by: float) -> np.ndarray:
    """A closed outline grown by `by` metres (negative shrinks), with sharp corners."""
    p = ccw(outline)
    return p + mitres(p, True) * by


def moulding(*steps) -> np.ndarray:
    """A classical profile from simple members, as (out, up) points from bottom to top, starting on the wall.

    Each step is (member, out, up): `line` straight; `ovolo` convex quarter; `cavetto` concave quarter;
    `cyma` S-curve, hollow above; `ogee` S-curve, hollow below; `torus` half round (its `out` is ignored).
    """
    pts = [(0.0, 0.0)]
    for name, out, up in steps:
        x, y = pts[-1]
        t = np.linspace(0, 1, 7)[1:]
        if name == "line":
            new = [(x + out, y + up)]
        elif name == "torus":
            new = [(x + up / 2 * math.sin(math.pi * k), y + up / 2 * (1 - math.cos(math.pi * k))) for k in t]
        elif name in ("ovolo", "cavetto"):
            s, c = np.sin(t * math.pi / 2), 1 - np.cos(t * math.pi / 2)
            a, b = (s, c) if name == "ovolo" else (c, s)
            new = list(zip(x + out * a, y + up * b, strict=True))
        elif name in ("cyma", "ogee"):
            wave = t - np.sin(2 * math.pi * t) / (2 * math.pi) * (0.9 if name == "cyma" else -0.9)
            new = list(zip(x + out * wave, y + up * t, strict=True))
        else:
            raise AgentMapError(f"unknown moulding member {name!r}")
        pts.extend((float(a), float(b)) for a, b in new)
    if pts[-1][0] > 1e-9:
        pts.append((0.0, pts[-1][1]))
    return np.array(pts)
