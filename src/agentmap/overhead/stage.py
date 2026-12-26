"""A place set up for looking at it from any height and angle.

Everything visible is one of three things, and `render` says which: a surface that a camera above really saw
(ground, roofs, tree tops, and walls where a city published a 3D model with pictures), painted in one plain colour (walls, which no
picture from straight above shows, and the outlines of buildings of unknown height), or sky.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial

import numpy as np

from agentmap.core import AgentMapError, LatLon

from . import prisms, proj, sight, solids
from .api import Picture, picture
from .cities import Block, City
from .model import Source
from .readers import Window

TEXELS = 2048
SKY, SEEN, WALL = 0, 1, 2
WALL_RGB = np.array([201.0, 194.0, 182.0], np.float32)


@dataclass
class Ring:
    """A picture and where it lies in local metres."""

    picture: Picture
    left: float
    bottom: float
    right: float
    top: float

    @property
    def sources(self) -> list[Source]:
        return self.picture.sources


@dataclass
class Stage:
    """Local metres: x east, y north, z up from the ground under the subject."""

    at: LatLon
    solids: solids.Solids
    rings: list[Ring]  # from the subject outwards, each reaching three times as far as the one before
    problems: list[str] = field(default_factory=list)
    top: np.ndarray | None = None
    city: Block | None = None  # a published 3D model around the subject, standing on this ground
    lost: str = ""  # why a published 3D model is missing here

    @property
    def main(self) -> Source | City:
        """What shows the subject itself."""
        return self.city.city if self.city else self.rings[0].sources[0]

    @property
    def sources(self) -> list[Source]:
        return list({s.id: s for ring in self.rings for s in ring.sources}.values())


def build(
    at: LatLon,
    eyes: list[sight.Eye],
    *,
    detail_m: float,
    near_m: float = 500,
    source=None,
    since=None,
    until=None,
    ws=None,
    model: Callable[[], Block | None] | None = None,
    covers_m: float = 0,
    has_ground: bool = False,
    outlines_only=None,
) -> Stage:
    """`detail_m`: metres per pixel wanted at the subject. `near_m`: how far from the subject buildings stand up.
    `model`: gives the published 3D city `covers_m` around the subject, fetched beside the rest. If it brings its own
    ground, the picture under it only has to fill what is left."""
    # Threads that import the same modules at the same time can lock each other out.
    import agentmap.ground.build
    import agentmap.ground.sources.overture  # noqa: F401

    from . import march

    _tidy()
    reach = max(math.hypot(e.x, e.y) + e.far for e in eyes)
    far_half = max(2 * near_m, min(reach, sight.FAR))

    def rings(detail: float) -> tuple[list[Ring], list[str]]:
        halves = [detail * TEXELS / 2]
        while halves[-1] < far_half:
            halves.append(min(halves[-1] * 3, far_half))
        wanted = []
        for k, half in enumerate(halves):
            box = sight.seen(eyes, half, halves[k - 1] if k else 0)
            if box:
                if not k:  # the subject is always in the first one
                    box = (min(box[0], -40), min(box[1], -40), max(box[2], 40), max(box[3], 40))
                wanted.append((box, 2 * half / TEXELS * (1.5 if k else 1)))

        def one(job) -> Ring:
            (west, south, east, north), step = job
            lat, lon = proj.from_local(at, (west + east) / 2, (south + north) / 2)
            middle = LatLon(lat=float(lat), lon=float(lon))
            window = Window(middle, east - west, north - south, step)
            return Ring(picture(window, source=source, since=since, until=until), west, south, east, north)

        with ThreadPoolExecutor(len(wanted)) as pool:
            made = list(pool.map(one, wanted))
        return [r for r in made if r.sources], [p for r in made for p in r.picture.problems]

    buildings = partial(
        solids.build,
        at,
        min(near_m, 980),
        far_half,
        ws,
        seen=sight.seen(eyes, near_m),
        outlines_only=outlines_only,
    )

    with ThreadPoolExecutor(3) as pool:
        complete = covers_m >= 0.95 * near_m
        only_ground = partial(solids.build, at, 120, far_half, ws, True)
        made = pool.submit(only_ground if complete else buildings)
        city = pool.submit(model) if model else None
        pictures = pool.submit(rings, detail_m * (2.5 if has_ground else 1))
        city = city.result() if city else None
        if covers_m and not city:  # all of it is needed after all
            pictures = pool.submit(rings, detail_m)
            made = pool.submit(buildings) if complete else made
        s, (found, problems) = made.result(), pictures.result()
    problems = s.problems + problems
    if not found:
        raise AgentMapError(f"no open picture from above here: {'; '.join(problems[:4])}")
    if city:
        stand(city, s)
        s.prisms = prisms.without(s.prisms, city)
        if city.city.kind == "mesh":
            k = np.abs(solids.axis(s.half, s.step)) < city.half_m
            s.side[np.ix_(k, k)] = 1e3
    _tidy()
    return Stage(at, s, found, problems, march.blocks(s.side, s.roof, s.ground), city)


def _tidy() -> None:
    """Give memory that decoding left behind back to the system, now and from here on, where the C library can.

    Left alone, glibc raises the size from which it returns a block at once up to 32 MB, one heap per thread."""
    import ctypes
    import gc

    gc.collect()
    try:
        libc = ctypes.CDLL(None)
        libc.mallopt(-3, 1 << 20)  # M_MMAP_THRESHOLD
        libc.mallopt(-8, 4)  # M_ARENA_MAX
        libc.malloc_trim(0)
    except (AttributeError, OSError, TypeError):
        pass


def stand(city: Block, s: solids.Solids) -> None:
    """Move a 3D model up or down onto the measured ground.

    Published heights count from different zeros, not always the stated one, so the open ground around the
    buildings decides: the lowest triangles of each square metre against the ground there.
    """
    mid = np.concatenate([p.xyz[p.faces].mean(1) for p in city.parts])
    cell = np.floor(mid[:, :2] + city.half_m).astype(int)
    n = math.ceil(2 * city.half_m)
    inside = ((cell >= 0) & (cell < n)).all(1) & (np.abs(mid[:, :2]).max(1) < s.half - 1)
    low = np.full(n * n, np.inf)
    np.minimum.at(low, cell[inside, 1] * n + cell[inside, 0], mid[inside, 2])
    y, x = np.divmod(np.flatnonzero(np.isfinite(low)), n)
    x, y, low = x + 0.5 - city.half_m, y + 0.5 - city.half_m, low[np.isfinite(low)]
    i, j = (np.clip(((v + s.half) / s.step).astype(int), 0, len(s.ground) - 1) for v in (y, x))
    apart = low - s.ground[i, j]
    street = s.street[i, j]
    if city.city.kind != "mesh" or street.sum() < 50:  # no ground of its own: feet of the walls
        street = np.ones(len(low), bool)
    shift = float(np.percentile(apart[street], 25))
    for p in city.parts:
        p.xyz[:, 2] -= shift


def _axes(heading: float, pitch: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ahead, right and up of a camera."""
    h, p = math.radians(heading), math.radians(pitch)
    ahead = np.array([math.sin(h) * math.cos(p), math.cos(h) * math.cos(p), math.sin(p)])
    right = np.array([math.cos(h), -math.sin(h), 0.0])
    return ahead, right, np.cross(right, ahead)


def _model(city: Block, position, heading: float, pitch: float, hfov: float, width: int, height: int):
    """(depth, colour, drawn without a picture) of the 3D model for every pixel."""
    from . import raster

    turn = np.stack(_axes(heading, pitch)).astype(np.float32)
    f = width / 2 / math.tan(math.radians(hfov) / 2)
    buffer = np.full((height, width), np.inf, np.float32)
    rgb = np.zeros((height, width, 3), np.float32)
    plain = np.zeros((height, width), bool)
    nothing = np.zeros((0, 0, 3), np.uint8)
    for p in sorted(city.parts, key=lambda p: p.image is None):
        d, x, y = ((p.xyz - np.asarray(position, np.float32)) @ turn.T).T
        far = np.maximum(d, 1e-3)
        bare = p.image is None or p.uv is None
        before = buffer.copy() if bare else None
        raster.draw(
            width / 2 + f * x / far,
            height / 2 - f * y / far,
            d,
            p.faces,
            np.zeros((1, 2), np.float32) if bare else p.uv.astype(np.float32),
            nothing if bare else p.image,
            np.array(p.color, np.float32),
            0.5,
            buffer,
            rgb,
        )
        if bare:
            plain |= buffer < before
    return buffer.ravel(), rgb.reshape(-1, 3), plain.ravel()


def _towers(stage: Stage, position, heading: float, pitch: float, hfov: float, width: int, height: int):
    """(depth, colour, wall) of the buildings that stand as prisms, for every pixel."""
    from shapely import contains_xy

    from . import raster

    turn, f = np.stack(_axes(heading, pitch)), width / 2 / math.tan(math.radians(hfov) / 2)
    buffer = np.full((height, width), np.inf, np.float32)
    rgb, wall = np.zeros((height, width, 3), np.float32), np.zeros((height, width), bool)
    x, y, z = position
    # A camera inside a building would see nothing: that one is left out.
    around = [q for q in stage.solids.prisms if z >= q.high or not contains_xy(q.outline, x, y)]
    roofs, walls, way = prisms.triangles(around)
    nothing = np.zeros((0, 0, 3), np.uint8)

    def draw(corners, image, color, uv):
        seen = np.concatenate([(corners - np.asarray(position)) @ turn.T, uv], -1)
        flat = prisms.in_front(seen, 0.5).reshape(-1, 5)
        d, right, up = flat[:, 0], flat[:, 1], flat[:, 2]
        raster.draw(
            width / 2 + f * right / d, height / 2 - f * up / d, d, np.arange(len(flat)).reshape(-1, 3),
            flat[:, 3:].astype(np.float32), image, np.array(color, np.float32), 0.4, buffer, rgb,
        )  # fmt: skip

    # Soft light from the south-west, so that corners read as corners.
    light = np.round((0.80 + 0.20 * (-0.5 * way[:, 0] - 0.86 * way[:, 1])) * 16) / 16
    for one in np.unique(light):
        mine = walls[light == one]
        draw(mine, nothing, WALL_RGB * one, np.zeros((*mine.shape[:2], 2)))
    before = buffer.copy()
    ring_of = np.full(len(roofs), -1)
    low, high = roofs[..., :2].min(1), roofs[..., :2].max(1)
    for k, g in reversed(list(enumerate(stage.rings))):
        within = (low >= (g.left, g.bottom)).all(1) & (high <= (g.right, g.top)).all(1)
        ring_of[within] = k
    for k in np.unique(ring_of):
        mine = roofs[ring_of == k]
        if k < 0:
            draw(mine, nothing, WALL_RGB, np.zeros((*mine.shape[:2], 2)))
            continue
        g = stage.rings[k]
        u, v = (mine[..., 0] - g.left) / (g.right - g.left), (g.top - mine[..., 1]) / (g.top - g.bottom)
        draw(mine, g.picture.rgb, WALL_RGB, np.stack([u, v], -1))
    wall = np.isfinite(buffer) & (buffer == before)
    return buffer.ravel(), rgb.reshape(-1, 3), wall.ravel()


def camera_rays(heading: float, pitch: float, hfov: float, width: int, height: int) -> np.ndarray:
    ahead, right, up = _axes(heading, pitch)
    f = width / 2 / math.tan(math.radians(hfov) / 2)
    u, v = np.meshgrid((np.arange(width) + 0.5 - width / 2) / f, (height / 2 - np.arange(height) - 0.5) / f)
    d = ahead + u[..., None] * right + v[..., None] * up
    return (d / np.linalg.norm(d, axis=-1, keepdims=True)).astype(np.float32)


def _land(stage: Stage, origin: tuple, rays: np.ndarray) -> tuple[np.ndarray, ...]:
    """(distance, colour, hit, wall, not painted yet) of the ground and of laser roofs, for some rays."""
    from . import march

    s = stage.solids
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
    for g in stage.rings:
        image = g.picture.rgb
        step_x, step_y = (g.right - g.left) / image.shape[1], (g.top - g.bottom) / image.shape[0]
        march.texture(image, g.left, g.top, step_x, step_y, x + shift * gx, y + shift * gy, rgb, todo)
    if todo.any():  # land that no picture reaches: pale, and said to be painted
        rgb[todo] = (188, 194, 198)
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
    return t.astype(np.float32), rgb, land, wall, todo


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
    s, w, h = stage.solids, width * smooth, height * smooth
    rays = camera_rays(heading, pitch, hfov, w, h).reshape(-1, 3)
    origin = tuple(float(v) for v in position)
    n = len(rays)
    t, rgb = np.empty(n, np.float32), np.empty((n, 3), np.float32)
    land, wall, todo = (np.empty(n, bool) for _ in range(3))
    for part in np.array_split(np.arange(n), 6):  # whole, it takes a gigabyte
        rows = slice(part[0], part[-1] + 1)
        t[rows], rgb[rows], land[rows], wall[rows], todo[rows] = _land(stage, origin, rays[rows])
    along = rays @ _axes(heading, pitch)[0].astype(np.float32)
    if s.prisms:
        found, colour, plain = _towers(stage, position, heading, pitch, hfov, w, h)
        found /= along
        ahead = found < t
        rgb[ahead], t = colour[ahead], np.where(ahead, found, t)
        land, wall, todo = land | ahead, (wall & ~ahead) | (ahead & plain), todo & ~ahead
        del found, colour
    if stage.city:
        found, colour, plain = _model(stage.city, position, heading, pitch, hfov, w, h)
        found /= along
        own = land.copy()
        for k in (0, 1):
            own &= np.abs(np.where(land, t, 0) * rays[:, k] + np.float32(origin[k])) < stage.city.half_m - 1
        # Inside its square the model is the better witness, unless something stands well in front of it.
        ahead = np.isfinite(found) & (
            (found < t) | (own & (stage.city.city.kind == "mesh")) | (found < t + 3)
        )
        rgb[ahead], t = colour[ahead], np.where(ahead, found, t)
        land, wall = land | ahead, (wall & ~ahead) | (ahead & plain)
        del found, colour
    wall = wall | (todo & (rgb == (188, 194, 198)).all(1))
    sky = ~land
    if sky.any():
        up = np.clip(rays[sky, 2], 0, 1)[:, None] ** 0.5
        rgb[sky] = (1 - up) * np.array([214, 222, 230]) + up * np.array([122, 160, 205])
    rgb = rgb.reshape(height, smooth, width, smooth, 3).mean((1, 3))
    said = np.where(sky, SKY, np.where(wall, WALL, SEEN)).astype(np.uint8)
    first = (slice(None, None, smooth), slice(None, None, smooth))
    return np.clip(rgb + 0.5, 0, 255).astype(np.uint8), said.reshape(h, w)[first], t.reshape(h, w)[first]
