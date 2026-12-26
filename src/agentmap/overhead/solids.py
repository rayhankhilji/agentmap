"""The ground and the buildings around a subject, as height fields: from a laser survey, or from outlines and heights."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from agentmap.core import AgentMapError, LatLon, License, Provenance

from . import prisms, proj
from .prisms import Prism

EARTH = 6_371_000.0
CELL = 0.5
SEA = Provenance(source="sea level", license=License(id="none"))


@dataclass
class Solids:
    """Squares of heights, row 0 in the south, metres above the ground under the subject."""

    half: float
    step: float
    side: np.ndarray  # signed distance to the nearest building outline, negative inside
    roof: np.ndarray
    ground: np.ndarray  # bare ground, with trees standing on it where a laser saw them
    far_half: float
    far_step: float
    far: np.ndarray
    measured: bool  # roofs come from a laser; otherwise from outlines with one height each
    used: list[Provenance] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    plates: np.ndarray | None = None  # 1 on outlines of buildings whose height nobody knows
    count: int = 0  # buildings with an outline
    unknown: int = 0  # of these without any height
    assumed: int = 0  # of these with an assumed one
    prisms: list[Prism] = field(default_factory=list)  # tall flat buildings; without a laser every building
    street: np.ndarray | None = None  # true on ground that no building is near
    recorded: bool = False  # outlines were taken although a laser may exist: heights were on record


def axis(half: float, step: float) -> np.ndarray:
    return (np.arange(round(2 * half / step)) + 0.5) * step - half


def sample(grid, at: LatLon, half: float, step: float) -> np.ndarray:
    """A survey's height grid on a square of ours."""
    a = axis(half, step)
    x, y = np.meshgrid(a, a)
    # Projections bend so little that 128 stretches with straight lines between them are good to millimetres.
    k = np.linspace(a[0], a[-1], 129)
    lat, lon = proj.from_local(at, *np.meshgrid(k, k))
    place = np.interp(a, k, np.arange(129))
    i = np.minimum(place.astype(int), 127)
    f = place - i
    px, py = (
        (1 - f[:, None]) * ((1 - f) * c[i][:, i] + f * c[i][:, i + 1])
        + f[:, None] * ((1 - f) * c[i + 1][:, i] + f * c[i + 1][:, i + 1])
        for c in proj.project(grid.epsg, lat, lon)
    )
    z = grid.sample(px, py).astype(np.float32)
    return z - ((x**2 + y**2) / (2 * EARTH)).astype(np.float32)


def bounds(at: LatLon, half: float, seen: tuple | None = None):
    """A square around the place in degrees, or what `seen` (west, south, east, north in metres) leaves of it."""
    from agentmap.ground.grid import Bounds

    w, s, e, n = seen or (-half, -half, half, half)
    x, y = np.clip([w - 20, e + 20], -half, half), np.clip([s - 20, n + 20], -half, half)
    lat, lon = proj.from_local(at, *np.meshgrid(x, y))
    return Bounds(float(lat.min()), float(lon.min()), float(lat.max()), float(lon.max()))


def outlines(at: LatLon, half: float, problems: list[str]) -> tuple[list, list[Provenance]]:
    """Building outlines in local metres, from the best source of the country, else Overture."""
    from shapely import transform

    from agentmap.ground.licenses import ETALAB_IGN
    from agentmap.ground.sources import bdtopo, overture

    where, rows, source = bounds(at, half), [], ""
    if bdtopo.BOUNDS.contains(where):
        try:
            rows, source = bdtopo.read("batiment", where), "bdtopo"
        except AgentMapError as e:
            problems.append(f"BD TOPO: {e}")
    if not rows:
        try:
            rows, source = overture.read("building", where), "overture"
        except AgentMapError as e:
            problems.append(f"Overture: {e}")
    if source == "bdtopo":
        license = ETALAB_IGN
    else:
        license = License(
            id="ODbL-1.0",
            attribution="Overture Maps Foundation, © OpenStreetMap contributors",
            share_alike=True,
            commercial=True,
            derivatives=True,
        )
    move = lambda c: np.column_stack(proj.to_local(at, c[:, 1], c[:, 0]))  # noqa: E731
    shapes = [transform(r["geometry"], move) for r in rows]
    return shapes, [Provenance(source=source, license=license)] if rows else []


def stamp(shapes: Iterable, half: float, step: float, values: Iterable[float] | None = None) -> np.ndarray:
    """Polygons drawn on a square, row 0 in the south: 1 inside, or the value of the highest one."""
    from rasterio.features import rasterize
    from rasterio.transform import Affine

    n = round(2 * half / step)
    shapes = list(shapes)
    values = [1.0] * len(shapes) if values is None else list(values)
    order = np.argsort(values)
    pairs = [(shapes[i], values[i]) for i in order if not shapes[i].is_empty]
    if not pairs:
        return np.zeros((n, n), np.float32)
    return rasterize(pairs, (n, n), transform=Affine(step, 0, -half, 0, step, -half), dtype="float32")


def signed_distance(inside: np.ndarray, step: float) -> np.ndarray:
    from scipy.ndimage import distance_transform_edt as edt

    if not inside.any():
        return np.full(inside.shape, 1e3, np.float32)
    # A quarter of a cell of smoothing takes the stairs out of slanting outlines.
    from scipy.ndimage import gaussian_filter

    d = (edt(~inside) - edt(inside)).astype(np.float32)
    d -= np.sign(d) * 0.5
    return gaussian_filter(d, 0.8) * step


def measured(
    near, far, at: LatLon, half: float, far_half: float, far_step: float, problems: list[str]
) -> Solids:
    """From a laser survey: its roofs inside the outlines, its trees outside, bare ground below."""
    from scipy.ndimage import binary_opening, distance_transform_edt, gaussian_filter, label

    from .march import median

    top, bare = sample(near.dsm, at, half, CELL), sample(near.dtm or near.dsm, at, half, CELL)
    level = np.nanmedian(bare)
    bare = np.where(np.isnan(bare), level, bare)
    shapes, used = outlines(at, half, problems)
    towers, stands = prisms.from_laser(shapes, top, bare, half, CELL)
    top = np.where(np.isnan(top) | stands, bare, top)
    # Drawn at half the cell and averaged, so that the outline is good to a few centimetres.
    fine = stamp(shapes, half, CELL / 2)
    n = top.shape[0]
    inside = fine.reshape(n, 2, n, 2).mean((1, 3)) > 0.5
    above = top - bare
    inside &= gaussian_filter(above, 3) > 1.0  # outlines of what is no longer there
    # Large, flat and tall things without an outline are buildings the map does not know yet.
    rough = np.abs(top - median(top, 5)) > 0.4
    loose = (above > 2.5) & ~inside & (gaussian_filter(rough.astype(np.float32), 3) < 0.12)
    parts, count = label(loose)
    if count:
        size = np.bincount(parts.ravel())
        size[0] = 0
        inside |= (size > 60 / CELL**2)[parts]
    side = signed_distance(inside, CELL)
    # The laser's outermost cells mix roof and street. The edge takes the mean of what lies a little further in,
    # which also keeps eaves straight.
    deep = side < -0.9
    if deep.any():
        away, (i, j) = distance_transform_edt(~deep, return_indices=True)
        weight = gaussian_filter(deep.astype(np.float32), 2.5)
        mean = gaussian_filter(np.where(deep, top, 0), 2.5) / np.maximum(weight, 1e-6)
        edge = np.where(weight > 0.02, mean, top[i, j])
        roof = np.where(deep | (away * CELL > 4), top, edge)
    else:
        roof = top
    # Eaves and balconies reach past the outline: strips narrower than 3 m along it are not trees.
    y, x = np.ogrid[-3:4, -3:4]
    tree = binary_opening((side > 0.5) & (above > 1.8) & (above < 45), x * x + y * y <= 10)
    ground = np.where(tree, median(top, 3), bare)
    zero = _zero(bare)
    for p in towers:
        p.low, p.high = p.low - zero, p.high - zero
    coarse = _far(far, at, far_half, far_step, half, float(np.median(bare)))
    return Solids(
        half, CELL, side, median(roof, 3) - zero, ground - zero, far_half, far_step, coarse - zero, True,
        [near.provenance, *used, *([far.provenance] if far else [])], problems,
        prisms=towers, street=(side > 1.5) & ~stands,
    )  # fmt: skip


def modelled(
    far, at: LatLon, half: float, far_half: float, far_step: float, problems: list[str], ws=None
) -> Solids:
    """Without a laser: outlines raised to the height that ground knows or assumes, on 30 m terrain."""
    from agentmap.core import Evidence
    from agentmap.ground import survey

    ground = sample(far.dtm, at, half, CELL) if far else np.zeros((round(2 * half / CELL),) * 2, np.float32)
    ground = np.nan_to_num(ground)
    used, plates, count, unknown, guessed = [], None, 0, 0, 0
    towers, zero = [], _zero(ground)
    inside = np.zeros(ground.shape, bool)
    try:
        scene = survey(at, min(2 * half, 2000), workspace=ws, quick=True)
    except AgentMapError as e:
        problems.append(f"buildings: {e}")
    else:
        from shapely import Polygon

        shapes, bare = [], []
        for b in scene.buildings:
            count += b.part_of is None
            if b.has_parts:
                continue
            outline = [Polygon(p.outer, p.holes) for p in b.polygons]
            if b.height is None:
                unknown += b.part_of is None
                bare += outline if b.base < 1 else []
                continue
            guessed += b.height.evidence == Evidence.ASSUMED
            shapes += outline
            for p in outline:
                x, y = p.representative_point().coords[0]
                i, j = (min(max(int((v + half) / CELL), 0), len(ground) - 1) for v in (y, x))
                foot = float(ground[i, j]) - zero
                low = foot + b.base if b.base >= 1 else foot - 3
                towers += [Prism(q, low, foot + b.height.value) for q in prisms.polygons(p.buffer(0))]
        plates = stamp(bare, half, CELL)
        inside = stamp(shapes, half, CELL) > 0
        used = [Provenance(source="ground", source_id=scene.id, license=x) for x in scene.licenses]
    return Solids(
        half, CELL, np.full(ground.shape, 1e3, np.float32), ground - zero, ground - zero, far_half, far_step,
        _far(far, at, far_half, far_step, half, float(np.median(ground))) - zero, False,
        [*used, *([far.provenance] if far else [])], problems, plates, count, unknown, guessed,
        towers, signed_distance(inside, CELL) > 1.5,
    )  # fmt: skip


def towers(
    raised, far, at: LatLon, half: float, far_half: float, far_step: float, problems: list[str]
) -> Solids:
    """A city of tall buildings whose heights are on record: all of them prisms on 30 m terrain."""
    ground = (
        np.nan_to_num(sample(far.dtm, at, half, CELL)) if far else np.zeros((round(2 * half / CELL),) * 2)
    )
    ground = ground.astype(np.float32)
    zero, made = _zero(ground), []
    for shape, low, high in raised.solids:
        x, y = shape.representative_point().coords[0]
        i, j = (min(max(int((v + half) / CELL), 0), len(ground) - 1) for v in (y, x))
        foot = float(ground[i, j]) - zero
        for q in prisms.polygons(shape.buffer(0)):
            made.append(Prism(q, foot + (low if low >= 1 else -3), foot + high))
    inside = stamp([s for s, _, _ in raised.solids], half, CELL) > 0
    return Solids(
        half, CELL, np.full(ground.shape, 1e3, np.float32), ground - zero, ground - zero, far_half, far_step,
        _far(far, at, far_half, far_step, half, float(np.median(ground))) - zero, False,
        [*raised.used, *([far.provenance] if far else [])], problems, np.zeros_like(ground), raised.count, 0,
        raised.guessed, made, signed_distance(inside, CELL) > 1.5, recorded=True,
    )  # fmt: skip


def _zero(bare: np.ndarray) -> float:
    c = bare.shape[0] // 2
    return float(np.median(bare[c - 10 : c + 10, c - 10 : c + 10]))


def _far(far, at: LatLon, half: float, step: float, near_half: float, level: float) -> np.ndarray:
    n = round(2 * half / step)
    if far is None:
        return np.full((n, n), level, np.float32)
    z = np.nan_to_num(sample(far.dtm, at, half, step))
    # Two surveys never agree on sea level and method: lift the far one to meet the near one.
    k = max(1, round(near_half / step))
    return z + np.float32(level - np.median(z[n // 2 - k : n // 2 + k, n // 2 - k : n // 2 + k]))


def build(
    at: LatLon,
    half: float,
    far_half: float,
    ws=None,
    only_ground: bool = False,
    seen: tuple | None = None,
    outlines_only=None,
) -> Solids:
    """`only_ground`: bare ground and where the streets are, for a published model that brings the rest.
    `seen`: west, south, east, north in metres of what a laser survey is needed for.
    `outlines_only`: a forecast.Raised to use in place of any laser."""
    from agentmap.ground.build import surface_sources

    problems: list[str] = []
    near = far = None
    half = 8.0 * round(half / 8)  # whole blocks of cells
    sources = surface_sources()
    far_step = max(25.0, far_half / 800)
    where = bounds(at, half * 1.02, None if only_ground else seen)
    for s in sources:
        if outlines_only is None and s.rank < 1000 and s.bounds.contains(where):
            try:
                near = s.fetch(where)
            except AgentMapError as e:
                problems.append(f"{s.id}: {e}")
            if near is not None:
                break
    world = next(s for s in sources if s.rank >= 1000)
    try:
        far = world.fetch(bounds(at, far_half))
    except AgentMapError as e:
        problems.append(f"{world.id}: {e}")
    if only_ground:
        fine = near if near is not None and near.dtm is not None else None
        z = (
            sample((fine or far).dtm, at, half, CELL)
            if fine or far
            else np.zeros((round(2 * half / CELL),) * 2)
        )
        z = np.where(np.isnan(z), np.nanmedian(z) if np.isfinite(z).any() else 0, z).astype(np.float32)
        shapes, used = outlines(at, half, problems)
        zero, street = _zero(z), signed_distance(stamp(shapes, half, CELL) > 0, CELL) > 1.5
        used += [s.provenance for s in (fine, far) if s]
        coarse = _far(far, at, far_half, far_step, half, float(np.median(z))) - zero
        return Solids(
            half, CELL, np.full(z.shape, 1e3, np.float32), z - zero, z - zero, far_half, far_step, coarse,
            fine is not None, used, problems, street=street,
        )  # fmt: skip
    if outlines_only is not None and outlines_only.enough:
        return towers(outlines_only, far, at, half, far_half, far_step, problems)
    if outlines_only is None and near is not None and near.dsm is not None:
        return measured(near, far, at, half, far_half, far_step, problems)
    made = modelled(far, at, half, far_half, far_step, problems, ws)
    made.recorded = outlines_only is not None
    return made
