"""The photograph from above, laid on the roofs and the ground of a surveyed place at its own resolution.

An aerial photograph is right on the ground, and what stands up leans away from where the aircraft was: a roof twenty
metres high can lie two metres off. How far is found by laying all roof edges on the picture at once. Each roof then
takes its pixels from where it really appears, and ground that a leaning house hides stays plain.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from agentmap.core import AgentMapError, Evidence, Provenance, Workspace

from .geo import Geo, Part
from .scene import Fact, Material, Model

COARSEST = 0.5  # metres per pixel; coarser pictures say nothing about a roof
WIDEST = 4096  # pixels of a texture that every engine takes
MARGIN = 10.0  # metres around the place
HIDDEN = (112, 110, 106)  # colour of ground that nobody saw
STEEP = 0.35  # how level a face has to be to be seen from above
ENOUGH = 200  # points along the roof edges of one building that tell where it lies in the picture


@dataclass
class Laid:
    """What was laid on the model, and how well it fits."""

    picture: str = ""
    captured: str | None = None
    metres_per_pixel: float | None = None
    lean_m_per_10m: float | None = None  # how far a point ten metres up lies off in the middle of the picture
    leans_towards: int | None = None  # heading
    off_cm: int | None = None  # median distance between roof edges in the picture and outlines, before
    left_cm: int | None = None  # and after the lean was taken out
    ground_hidden: float = 0.0  # share of the open ground that leaning houses hide
    why_not: str = ""


def lay(model: Model, scene, ws: Workspace | None = None) -> Laid:
    """Paints terrain, streets and roofs of `model`, made from the ground survey `scene`, with the best open picture."""
    from agentmap.core import LatLon
    from agentmap.ground import blocks
    from agentmap.overhead import Window, picture

    ws = ws or Workspace()
    origin, wide = scene.frame.origin, scene.size_m[0] + 2 * MARGIN
    center = LatLon(lat=origin.lat, lon=origin.lon)
    try:
        seen = picture(Window(center, wide, wide, wide / WIDEST), floor=False)
    except AgentMapError as e:
        return Laid(why_not=str(e))
    if not seen.sources or seen.sources[0].gsd_m > COARSEST:
        best = f"the best is {seen.sources[0].gsd_m:g} m per pixel" if seen.sources else ""
        best = seen.missed or best or "; ".join(seen.problems[:2]) or "none was found"
        return Laid(why_not=f"no open picture from above with pixels of {COARSEST:g} m or less: {best}")
    first = seen.sources[0]
    rgb = np.where((seen.layer == 0)[..., None], np.array(HIDDEN, np.uint8), seen.rgb)
    if first.gsd_m > 1.5 * wide / WIDEST:  # no more pixels than the picture has
        import cv2

        n = round(wide / first.gsd_m)
        rgb = cv2.resize(rgb, (n, n), interpolation=cv2.INTER_AREA)
    ground = blocks._Ground(scene, ws)
    lean, before, after = _lean(rgb, wide, scene, ws, ground)
    hidden = _hidden(rgb.shape[0], wide, scene, ws, ground, lean)
    keys = []
    for s in seen.sources:
        keys.append(f"above:{s.id}")
        model.sources[keys[-1]] = Provenance(source=s.id, url=s.terms.url, license=s.license)
    fact = Fact(Evidence.OBSERVED, tuple(keys), f"{first.name}, {first.captured or 'date unknown'}")
    size = (wide, wide)
    floor = rgb.copy()
    floor[hidden] = HIDDEN
    model.paint(
        Material("ground_from_above", (1, 1, 1), 1.0, texture=floor, size=size, unlit=True, pictures=tuple(keys), fact=fact),
        Material("roof_from_above", (1, 1, 1), 1.0, texture=rgb, size=size, unlit=True, pictures=tuple(keys), fact=fact),
    )  # fmt: skip
    done: dict[int, Geo] = {}
    for n, m, _ in model.root.walk():
        if n.geo is None or n.kind not in ("terrain", "street", "building"):
            continue
        if id(n.geo) not in done:
            done[id(n.geo)] = _painted(n.geo, m, n.kind == "building", wide, ground, lean)
        n.geo = done[id(n.geo)]
    return Laid(
        picture=first.name,
        captured=first.captured,
        metres_per_pixel=round(max(first.gsd_m, wide / rgb.shape[0]), 3),
        lean_m_per_10m=round(10 * float(np.hypot(*lean[:2])), 2),
        leans_towards=round(float(np.degrees(np.arctan2(*lean[:2])))) % 360 if any(lean) else None,
        off_cm=before,
        left_cm=after,
        ground_hidden=round(float(hidden.mean()), 3),
    )


def _shift(xy: np.ndarray, up: np.ndarray, lean) -> np.ndarray:
    """How far points `up` metres above the ground lie off in the picture."""
    east, north, spread = lean
    return up[:, None] * (np.array([east, north]) + spread * xy)


def _painted(geo: Geo, at: np.ndarray, building: bool, wide: float, ground, lean) -> Geo:
    name = "roof_from_above" if building else "ground_from_above"
    out = []
    for material, p in geo.parts.items():
        if material == "height_guessed":  # its roof is nowhere near where the picture was taken of
            out.append(Geo({material: p}))
            continue
        v = p.v @ at[:3, :3].T + at[:3, 3]
        tri = v[p.f]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        level = n[:, 2] / np.maximum(np.linalg.norm(n, axis=1), 1e-9) > STEEP
        uv = v[:, :2].copy()
        if building:
            uv += _shift(uv, np.maximum(v[:, 2] - ground.at(uv), 0), lean)
        uv += wide / 2
        level &= ((uv > 0) & (uv < wide)).all(1)[p.f].all(1)
        out += [Geo({name: Part(p.v, p.f[level], uv)}), Geo({material: Part(p.v, p.f[~level], p.uv)})]
    return Geo.join(out)


def _tops(scene, ws, ground, step: float = 0.5):
    """Points along the outlines, the direction across, and the height of the roof just inside, above the ground."""
    s = scene.surface if scene.surface and scene.surface.native_step <= 1 else None
    grid = np.load(ws.path(s.path)) if s else None
    points, across, up, owner = [], [], [], []
    for i, b in enumerate(scene.buildings):
        if b.height is None or b.height.vague or b.has_parts or b.part_of:
            continue
        for p in b.polygons:
            ring = np.asarray(p.outer, float)[:, :2]
            area = np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - np.roll(ring[:, 0], -1) * ring[:, 1])
            ring = ring if area > 0 else ring[::-1]
            for a, c in zip(ring, np.roll(ring, -1, 0), strict=True):
                long = float(np.linalg.norm(c - a))
                if long < 1.5:
                    continue
                inward = np.array([a[1] - c[1], c[0] - a[0]]) / long
                q = a + (c - a) * ((np.arange(int(long / step)) + 0.5) * step / long)[:, None]
                z = np.full(len(q), b.height.value)
                if grid is not None:
                    col, row = np.round((q + 0.8 * inward - (s.x0, s.y0)) / s.step).astype(int).T
                    ok = (col >= 0) & (row >= 0) & (col < grid.shape[1]) & (row < grid.shape[0])
                    z = np.full(len(q), np.nan)
                    z[ok] = grid[row[ok], col[ok]] - ground.at(q[ok])
                ok = np.isfinite(z) & (z > 2.5)
                points.append(q[ok])
                across.append(np.repeat(inward[None], ok.sum(), 0))
                up.append(z[ok])
                owner.append(np.full(ok.sum(), i))
    if not points:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0), np.zeros(0, int)
    return tuple(np.concatenate(x) for x in (points, across, up, owner))


def _lean(rgb: np.ndarray, wide: float, scene, ws, ground):
    """East and north lean per metre of height in the middle, and its growth per metre aside; the misfit in cm."""
    import cv2

    points, across, up, owner = _tops(scene, ws, ground)
    if len(points) < 300:
        return (0.0, 0.0, 0.0), None, None
    px = 0.2
    small = cv2.resize(rgb, (round(wide / px),) * 2, interpolation=cv2.INTER_AREA)
    lab = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2LAB), (0, 0), 1.0).astype(np.float32)
    gx, gy = (cv2.Sobel(lab, cv2.CV_32F, *d) for d in ((1, 0), (0, 1)))
    k = np.abs(gx).sum(2) + np.abs(gy).sum(2)
    usual = float(np.percentile(k, 90)) + 1e-6
    ex, ey = np.clip(gx / usual, -1, 1), np.clip(-gy / usual, -1, 1)

    def found(moved: np.ndarray, sel=slice(None)) -> np.ndarray:
        """How strong an edge runs along the outline at each moved point."""
        c = ((moved[:, 0] + wide / 2) / px).astype(int).clip(0, len(small) - 1)
        r = ((wide / 2 - moved[:, 1]) / px).astype(int).clip(0, len(small) - 1)
        a = across[sel]
        return np.abs(ex[r, c] * a[:, :1] + ey[r, c] * a[:, 1:]).sum(1)

    few = slice(
        None, None, max(1, len(points) // 4000)
    )  # enough to tell, and seconds instead of half a minute

    def score(lean) -> float:
        return float(found(points[few] + _shift(points[few], up[few], lean), few).mean())

    steps = np.arange(-0.3, 0.301, 0.02)
    best = max((score((e, n, m)), e, n, m) for m in (0.0, 0.0004, 0.0008) for e in steps for n in steps)[1:]
    for size in (0.01, 0.005, 0.0025):
        near = [-size, 0, size]
        for _ in range(3):
            best = max(
                (score((best[0] + e, best[1] + n, best[2] + m)), best[0] + e, best[1] + n, best[2] + m)
                for e in near for n in near for m in (-size / 50, 0, size / 50)
            )[1:]  # fmt: skip
    # Each building on its own then tells what is left.
    tries = [(np.hypot(e, n), e, n) for e in np.arange(-2, 2.01, 0.2) for n in np.arange(-2, 2.01, 0.2)]

    _, which, count = np.unique(owner, return_inverse=True, return_counts=True)
    nth = np.arange(len(owner)) - np.maximum.accumulate(
        np.where(np.diff(which, prepend=-1) != 0, np.arange(len(owner)), 0)
    )
    some = (count[which] >= 30) & (nth % np.maximum(count[which] // ENOUGH, 1) == 0)

    def off(lean) -> int | None:
        base, of = points[some] + _shift(points[some], up[some], lean), which[some]
        seen = np.bincount(of, minlength=len(count))
        if (seen > 0).sum() < 5:
            return None
        q = [
            np.bincount(of, found(base + (e, n), some), len(count))[seen > 0] / seen[seen > 0] - 0.02 * d
            for d, e, n in tries
        ]
        return round(100 * float(np.median(np.array([d for d, *_ in tries])[np.argmax(q, 0)])))

    before, after = off((0.0, 0.0, 0.0)), off(best)
    if before is None or after is None or after >= before:  # a true orthophoto, or nothing to tell by
        return (0.0, 0.0, 0.0), before, before
    return tuple(float(x) for x in best), before, after


def _hidden(n: int, wide: float, scene, ws, ground, lean) -> np.ndarray:
    """Pixels of open ground where the picture shows a leaning wall or roof instead."""
    import cv2

    def pixels(q):
        return np.round(np.column_stack([q[:, 0] + wide / 2, wide / 2 - q[:, 1]]) * n / wide * 16).astype(
            np.int32
        )

    built, seen = np.zeros((n, n), np.uint8), np.zeros((n, n), np.uint8)
    for b in scene.buildings:
        if b.height is None or b.has_parts or b.height.vague:
            continue
        for p in b.polygons:
            ring = np.asarray(p.outer, float)[:, :2]
            holes = [np.asarray(h, float)[:, :2] for h in p.holes]
            cv2.fillPoly(built, [pixels(r) for r in (ring, *holes)], 1, shift=4)
            up = max(b.height.value, 0)
            for t in np.linspace(0, 1, 2 + int(up * np.hypot(*lean[:2]) / 0.3)):
                moved = [r + _shift(r, np.full(len(r), up * t), lean) for r in (ring, *holes)]
                cv2.fillPoly(seen, [pixels(r) for r in moved], 1, shift=4)
    return (seen > 0) & (built == 0)


def facts(laid: Laid) -> dict:
    return {k: v for k, v in asdict(laid).items() if v not in (None, "")}
