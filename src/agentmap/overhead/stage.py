"""A place set up for looking at it from any height and angle.

Everything visible is one of three things, and `render` says which: a surface that a camera above really saw
(ground, roofs, tree tops), painted in one plain colour (walls, which no
picture from straight above shows, and the outlines of buildings of unknown height), or sky.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from agentmap.core import AgentMapError, LatLon

from . import solids
from .api import Picture, picture
from .model import Source
from .readers import Window

TEXELS = 2048
SKY, SEEN, WALL = 0, 1, 2
WALL_RGB = np.array([201.0, 194.0, 182.0], np.float32)


@dataclass
class Stage:
    """Local metres: x east, y north, z up from the ground under the subject."""

    at: LatLon
    solids: solids.Solids
    rings: list[Picture]  # squares around the subject, each three times as wide as the one before
    problems: list[str] = field(default_factory=list)
    top: np.ndarray | None = None

    @property
    def sources(self) -> list[Source]:
        return list({s.id: s for ring in self.rings for s in ring.sources}.values())


def build(
    at: LatLon,
    *,
    detail_m: float,
    reach_m: float,
    near_m: float = 500,
    source=None,
    since=None,
    until=None,
    ws=None,
) -> Stage:
    """`detail_m`: metres per pixel wanted at the subject. `reach_m`: how far one can see. `near_m`: how far
    from the subject buildings stand up."""
    from . import march

    far_half = max(2 * near_m, min(reach_m, 40_000))
    halves = [detail_m * TEXELS / 2]
    while halves[-1] < far_half:
        halves.append(min(halves[-1] * 3, far_half))

    def ring(half: float) -> Picture:
        return picture(
            Window(at, 2 * half, 2 * half, 2 * half / TEXELS), source=source, since=since, until=until
        )

    with ThreadPoolExecutor(len(halves) + 1) as pool:
        made = pool.submit(solids.build, at, min(near_m, 980), far_half, ws)
        rings = list(pool.map(ring, halves))
        s = made.result()
    problems = s.problems + [p for r in rings for p in r.problems]
    rings = [r for r in rings if r.sources]
    if not rings:
        raise AgentMapError(f"no open picture from above here: {'; '.join(problems[:4])}")
    return Stage(at, s, rings, problems, march.blocks(s.side, s.roof, s.ground))


def camera_rays(heading: float, pitch: float, hfov: float, width: int, height: int) -> np.ndarray:
    h, p = math.radians(heading), math.radians(pitch)
    ahead = np.array([math.sin(h) * math.cos(p), math.cos(h) * math.cos(p), math.sin(p)])
    right = np.array([math.cos(h), -math.sin(h), 0.0])
    up = np.cross(right, ahead)
    f = width / 2 / math.tan(math.radians(hfov) / 2)
    u, v = np.meshgrid((np.arange(width) + 0.5 - width / 2) / f, (height / 2 - np.arange(height) - 0.5) / f)
    d = ahead + u[..., None] * right + v[..., None] * up
    return (d / np.linalg.norm(d, axis=-1, keepdims=True)).astype(np.float32)


def render(
    stage: Stage,
    position,
    heading: float,
    pitch: float,
    hfov: float,
    width: int = 1400,
    height: int = 1050,
    smooth: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(rgb, evidence, distance) from a camera in the stage's metres. Evidence: 0 sky, 1 seen from above, 2 wall."""
    from . import march

    s, w, h = stage.solids, width * smooth, height * smooth
    rays = camera_rays(heading, pitch, hfov, w, h).reshape(-1, 3)
    origin = tuple(float(v) for v in position)
    t = march.hit(
        origin, rays, s.side, s.roof, s.ground, stage.top, s.half, s.step, s.far, s.far_half, s.far_step,
        float(s.far.max()), 1.4 * s.far_half,
    )  # fmt: skip
    land = np.isfinite(t)
    d = np.where(land, t, 0)
    x, y, z = ((o + d * rays[:, i]).astype(np.float32) for i, o in enumerate(origin))
    kind, gx, gy = march.describe(x, y, z, s.side, s.roof, s.ground, s.half, s.step)
    steep = np.maximum(np.hypot(gx, gy), 1e-6)
    wall = land & ((kind == 1) | ((kind == 2) & (steep > 2.6)))
    # The side of a tree gets the colour of its crown one step further in.
    shift = np.where(land & (kind == 0) & (steep > 1.2), 0.8 / steep, 0)
    rgb, todo = np.zeros((len(rays), 3), np.float32), land & ~wall
    for ring in stage.rings:
        width_m = ring.window.width
        march.texture(
            ring.rgb, width_m / 2, width_m / ring.rgb.shape[0], x + shift * gx, y + shift * gy, rgb, todo
        )
    if wall.any():
        # Soft light from the south-west, so that corners read as corners.
        nx, ny = -gx[wall] / steep[wall], -gy[wall] / steep[wall]
        rgb[wall] = WALL_RGB * (0.80 + 0.20 * (-0.5 * nx - 0.86 * ny))[:, None]
    if s.plates is not None:
        n = s.plates.shape[0]
        i, j = ((v + s.half) / s.step for v in (y, x))
        ok = land & ~wall & (kind == 0) & (i >= 0) & (j >= 0) & (i < n) & (j < n)
        plate = np.zeros(len(rays), bool)
        plate[ok] = s.plates[i[ok].astype(np.int32), j[ok].astype(np.int32)] > 0
        rgb[plate] = 0.45 * rgb[plate] + 0.55 * WALL_RGB
        wall = wall | plate
    sky = ~land
    if sky.any():
        up = np.clip(rays[sky, 2], 0, 1)[:, None] ** 0.5
        rgb[sky] = (1 - up) * np.array([214, 222, 230]) + up * np.array([122, 160, 205])
    rgb = rgb.reshape(height, smooth, width, smooth, 3).mean((1, 3))
    said = np.where(sky, SKY, np.where(wall, WALL, SEEN)).astype(np.uint8)
    first = (slice(None, None, smooth), slice(None, None, smooth))
    return np.clip(rgb + 0.5, 0, 255).astype(np.uint8), said.reshape(h, w)[first], t.reshape(h, w)[first]
