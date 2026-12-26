"""How tall is a building? Every piece of evidence becomes a claim with an error, then the claims are weighed.

Heights are from `ground_z`, the low end of the terrain along the outline, to the top of the roof. The top is the
95th percentile of the surface inside the outline: chimneys, masts and cranes do not count, a real tower does.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from agentmap.core import Evidence, Provenance

from .licenses import merged, rule
from .model import Conflict, Quantity, Roof

AGREE = 3.0  # claims further apart than this many combined sigmas are a conflict
RANK = {Evidence.MEASURED: 0, Evidence.OBSERVED: 1, Evidence.DERIVED: 2, Evidence.ASSUMED: 3}
ALONE = 3.0  # a claim this many times sharper than the next decides alone

TALL = 1.2


@dataclass
class Rule:
    """height = base + slope * x, with sigma^2 = fixed^2 + (share * height)^2, and more for tall buildings."""

    base: float
    slope: float
    fixed: float
    share: float

    def height(self, x: float) -> tuple[float, float]:
        h = self.base + self.slope * x
        # From 30 m up podiums, plant floors and spires make the count of floors a poorer guide than below.
        return h, math.hypot(self.fixed, self.share * h) * float(np.interp(h, (25, 35), (1, TALL)))


# Fitted by `validate.py` against surveyed heights on 26 sites in France, the United States, Japan and New Zealand.
# Offices, shops and schools have higher floors than homes; the base is the taller ground floor plus the roof.
HOMES = {
    *(
        "apartments",
        "residential",
        "house",
        "detached",
        "semidetached_house",
        "terrace",
        "dormitory",
        "bungalow",
    ),
    *("villa", "farm", "cabin"),
}
WORKPLACES = {
    *("office", "commercial", "retail", "supermarket", "kiosk", "industrial", "warehouse", "factory"),
    *(
        "school",
        "university",
        "college",
        "kindergarten",
        "library",
        "hospital",
        "civic",
        "public",
        "government",
    ),
    *("train_station", "transportation", "entertainment", "museum", "theatre"),
}
STOREYS = {
    "home": Rule(3.5, 3.07, 2.5, 0.12),
    "work": Rule(3.2, 3.97, 4.0, 0.15),
    "unknown use": Rule(2.7, 3.37, 2.5, 0.18),
}
RECORDED = {
    # Towns differ: some record the ridge, some imported gutter heights, hence more than reading error.
    "openstreetmap": Rule(0.0, 1.0, 4.0, 0.10),
    "microsoft-buildings": Rule(-0.6, 1.76, 2.5, 0.26),
    "usgs-lidar": Rule(0.0, 1.0, 2.5, 0.10),
    "ign-bdtopo": Rule(2.3, 0.99, 2.0, 0.08),
}
RECORDED_ELSE = Rule(0.0, 1.0, 4.0, 0.15)


def kind(use: str | None) -> str:
    return "home" if use in HOMES else "work" if use in WORKPLACES else "unknown use"


def from_floors(
    id: str,
    floors: float,
    provenance: Provenance,
    use: str | None = None,
    rules: dict[str, Rule] | None = None,
) -> Quantity:
    r = (rules or STOREYS)[kind(use)]
    h, s = r.height(floors)
    return Quantity(
        id=f"{id}/height/floors",
        what="height",
        value=round(h, 2),
        error=round(s, 2),
        evidence=Evidence.DERIVED,
        provenance=merged([provenance], "storeys"),
        method=f"{floors:g} floors x {r.slope:.3g} m + {r.base:.2g} m ({kind(use)})",
        raw=floors,
    )


def from_record(
    id: str,
    value: float,
    provenance: Provenance,
    note: str = "height recorded in the map",
    rules: dict[str, Rule] | None = None,
) -> Quantity:
    """A height some database states, corrected for how that database compares with laser surveys."""
    r = (rules or RECORDED).get(provenance.source, RECORDED_ELSE)
    h, s = r.height(value)
    h = max(h, 2.0)
    corrected = (r.base, r.slope) != (0.0, 1.0)
    return Quantity(
        id=f"{id}/height/{provenance.source}",
        what="height",
        value=round(h, 2),
        error=round(s, 2),
        evidence=Evidence.DERIVED if corrected else Evidence.OBSERVED,
        provenance=provenance,
        method=note + (f", {value:g} m, corrected to {r.base:+g} m {r.slope:g} x" if corrected else ""),
        raw=value,
    )


def _rank(c: Quantity) -> int:
    """How direct a claim is. A vague measurement, such as a kiosk under a tree, counts no more than a rule."""
    vague = c.error > 2 and c.error > 0.2 * abs(c.value)
    return max(RANK[c.evidence], RANK[Evidence.DERIVED]) if vague else RANK[c.evidence]


def weigh(id: str, claims: list[Quantity], what: str = "height") -> tuple[Quantity | None, list[Conflict]]:
    """The best value from claims that may disagree.

    Starts from the most direct claim: measured before recorded before derived, and the sharpest among equals. If
    it is much sharper than the rest it stands alone, which also keeps its licence clean. Otherwise claims that
    agree with it are averaged by inverse variance. A claim that disagrees is never averaged in: it becomes a
    `Conflict`, and if it is as direct and about as sharp, the error grows to cover it.
    """
    claims = sorted((c for c in claims if c.error), key=lambda c: (_rank(c), c.error))
    if not claims:
        return None, []
    best = claims[0]
    agree, conflicts, against = [best], [], []
    for c in claims[1:]:
        apart = abs(c.value - best.value)
        if apart > AGREE * math.hypot(c.error, best.error):
            against.append(c)
            conflicts.append(
                Conflict(what=what, claims=[best.id, c.id], spread=round(apart, 2), chosen=best.id)
            )
        elif c.evidence != Evidence.ASSUMED:
            agree.append(c)
    if len(agree) == 1 or min(c.error for c in agree[1:]) > ALONE * best.error:
        value, error, method, source, evidence = (
            best.value,
            best.error,
            best.method,
            best.provenance,
            best.evidence,
        )
    else:
        w = np.array([1 / c.error**2 for c in agree])
        v = np.array([c.value for c in agree])
        value = float((w * v).sum() / w.sum())
        # Scatter beyond the stated errors means the errors were too small: widen, never narrow.
        chi = float((w * (v - value) ** 2).sum() / max(1, len(agree) - 1))
        error = math.sqrt(max(1.0, chi) / w.sum())
        method = "weighted mean of " + ", ".join(c.id.rsplit("/", 1)[-1] for c in agree)
        source = merged([c.provenance for c in agree], "weigh")
        evidence = Evidence.MEASURED if best.evidence == Evidence.MEASURED else Evidence.DERIVED
    for c in against:
        if c.error < 2 * best.error and _rank(c) <= _rank(best):
            error = max(error, abs(c.value - value) / 2)
            method += f"; error widened because {c.id.rsplit('/', 1)[-1]} disagrees"
    return (
        Quantity(
            id=f"{id}/{what}",
            what=what,
            value=round(value, 2),
            error=round(error, 2),
            evidence=evidence,
            provenance=source,
            method=method,
        ),
        conflicts,
    )


# Against another flight (2023) on six places in Lyon, 1,740 houses that did not change since 2018: the stated error
# holds for all but one kind, small houses with several levels or a taller neighbour along the edge (14 % of all). Of
# those 1 in 5 is over 1.5 m off, of the others 1 in 250. No bell curve fits such misses: 68 % lie within 0.4 m, 90 %
# within 3.2 m, so this number is a warning between the two.
DOUBTED = 1.5
DOUBT = "small, with several levels or against a taller house: 1 in 5 such heights is over 1.5 m off"


SLOPE = "built against its neighbours on a slope: counted from its low side it may be taller"
JUTS = "a small uneven part stands far above the rest of the roof: a tower, or a tree or neighbour over it"


def doubted(best: Quantity, why: str, error: float = DOUBTED) -> Quantity:
    """The chosen height of such a house. Only what is said is widened, not what was weighed."""
    method = f"{best.method}; {why}" if best.method else why
    return best.model_copy(update={"error": round(max(best.error, error), 2), "method": method})


@dataclass
class Patch:
    """The part of the scene rasters around one building."""

    surface: np.ndarray
    x: np.ndarray
    y: np.ndarray
    step: float


@dataclass
class LaserResult:
    top: float  # absolute z
    top_error: float
    eaves: float
    eaves_error: float
    roof: Roof
    coverage: float
    doubt: bool = False  # which level is the roof, or whose, is not clear
    juts: float = 0.0  # metres that a small uneven part stands above the rest of the roof


def laser(outline, patch: Patch, survey_error: float) -> LaserResult | None:
    """Roof top, roof edge and roof shape from a laser surface inside one outline.

    None when too little of the roof was seen. The error covers the survey, the choice of percentile, and an
    outline that sits up to a metre off, which is common in maps drawn from tilted aerial photos.
    """
    import shapely

    points = shapely.points(patch.x, patch.y)
    shapely.prepare(outline)
    inside = shapely.contains(outline, points)
    if inside.sum() * patch.step**2 < 4:
        return None
    depth = np.zeros(patch.x.shape)
    depth[inside] = shapely.distance(outline.boundary, points[inside])
    known = inside & np.isfinite(patch.surface)
    coverage = known.sum() / inside.sum()
    if coverage < 0.5:
        return None
    doubt = _doubt(patch, known, depth)
    known &= ~_rim(patch, known, depth)
    juts = _juts(patch, known)

    tops = []
    for shrink in (0.5, 1.0, 1.5):
        core = known & (depth >= shrink)
        if core.sum() * patch.step**2 >= 4:
            tops.append(np.percentile(patch.surface[core], [93, 95, 97]))
    if not tops:
        # Too narrow to stay clear of its own edge: walls, trees and neighbours mix in, and the error says so.
        tops = [np.percentile(patch.surface[known], [20, 90, 100])]
    tops = np.array(tops)
    top = float(tops[min(1, len(tops) - 1), 1])
    top_error = math.hypot(survey_error, float(np.ptp(tops)) / 2)

    band = known & (depth >= 0.5) & (depth <= 1.75)
    edge = patch.surface[band] if band.sum() >= 8 else patch.surface[known]
    # Where the outline runs outside the wall, the band catches the street; those cells are not roof.
    edge = edge[edge > top - 0.75 * (top - _floor(patch, inside))]
    if not len(edge):
        edge = np.array([top])
    eaves = float(np.median(edge))
    eaves_error = math.hypot(survey_error, float(np.subtract(*np.percentile(edge, [84, 16]))) / 2)
    return LaserResult(
        top, top_error, eaves, eaves_error, _roof(patch, known, depth), float(coverage), doubt, juts
    )


RIM = 2.0  # metres: a narrower high strip along an outline is the wall of a taller neighbour
OVER = 3.0  # metres that it stands above the roof beside it


def _doubt(patch: Patch, known: np.ndarray, depth: np.ndarray) -> bool:
    """Whether a small outline holds more than one level, so that its height depends on which of them is the house."""
    cell = patch.step**2
    roof, core = patch.surface[known & (depth >= 0.5)], patch.surface[known & (depth >= 1.5)]
    if not len(roof) or (depth > 0).sum() * cell >= 100:
        return False
    top = np.percentile(roof, 95)
    if len(core) * cell >= 1.5 and top - np.percentile(core, 95) > 0.3:
        return True  # the highest part lies along the edge only
    return bool(2 * depth.max() < 6 and top - np.median(roof) > 2)


def _juts(patch: Patch, known: np.ndarray) -> float:
    """How far a small uneven part stands above the rest of the roof, 0 when there is none.

    The height is read near the top of the roof, so a crown over a tenth of a low house would decide it.
    """
    z = patch.surface
    if known.sum() * patch.step**2 < 10:
        return 0.0
    rest, top = np.percentile(z[known], [75, 95])
    high = known & (z > max(rest + 2, top - 2.5))
    if top - rest < 2 or not high.any():
        return 0.0
    p = np.pad(z, 1, mode="edge")
    bend = np.fmax(
        abs(p[1:-1, 2:] + p[1:-1, :-2] - 2 * z),
        abs(p[2:, 1:-1] + p[:-2, 1:-1] - 2 * z),
    )
    uneven = np.nanmedian(bend[high]) > 1.2 and np.nanmedian(bend[known & ~high]) < 0.6
    return float(top - rest) if uneven else 0.0


def _rim(patch: Patch, known: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Cells where a taller neighbour reaches over the outline: a low house in a court is not as high as its walls.

    Such a strip is narrow, stands well above the roof beside it, and goes on outside the outline as high.
    """
    from scipy.ndimage import binary_propagation, grey_opening

    none = np.zeros(known.shape, bool)
    n, core, deep = round(RIM / patch.step), known & (depth >= 0.5), known & (depth >= 1.0)
    if n < 2 or deep.sum() * patch.step**2 < 3:
        return none
    # What a square of that width can stand on inside the outline; where none fits, the roof further in.
    wide = grey_opening(np.where(core, patch.surface, -1e6), (n, n))
    wide = np.where(wide > -1e5, wide, np.median(patch.surface[deep]))
    high = known & (depth < RIM + 0.5) & (patch.surface > wide + OVER)
    if not high.any():
        return none
    outside = (
        np.isfinite(patch.surface) & (depth == 0) & (patch.surface > np.median(patch.surface[deep]) + OVER)
    )
    rim = binary_propagation(outside, structure=np.ones((3, 3)), mask=outside | high) & high
    return rim if (deep & ~rim).sum() * patch.step**2 >= 3 else none


def _floor(patch: Patch, inside: np.ndarray) -> float:
    outside = patch.surface[~inside & np.isfinite(patch.surface)]
    return float(np.percentile(outside, 5)) if outside.size else float(np.nanmin(patch.surface))


def _roof(patch: Patch, known: np.ndarray, depth: np.ndarray) -> Roof:
    """Roof shape from the slope of the surface. Only names a shape when the evidence is clear."""
    from scipy.ndimage import median_filter

    z = median_filter(np.where(known, patch.surface, np.nanmedian(patch.surface[known])), 3)
    dy, dx = np.gradient(z, patch.step)
    ok = known & (depth >= 1.0 + patch.step)
    area = ok.sum() * patch.step**2
    if area < 15:
        return Roof()
    slope = np.degrees(np.arctan(np.hypot(dx, dy)))[ok]
    aspect = np.degrees(np.arctan2(-dx, -dy))[ok] % 360  # downhill direction, from north
    roof = slope < 80  # steeper is a wall between two levels
    slope, aspect = slope[roof], aspect[roof]
    if len(slope) < 20:
        return Roof()
    flat = float((slope < 8).mean())
    pitched = (slope >= 12) & (slope <= 75)
    if flat > 0.55:
        return Roof(shape="flat")
    if pitched.mean() < 0.35:
        return Roof(shape="complex")

    a, s = aspect[pitched], slope[pitched]
    # Roof planes fall in directions 90 degrees apart: find that cross, then count each arm.
    turn = np.radians(a * 4)
    cross = math.degrees(math.atan2(np.sin(turn).mean(), np.cos(turn).mean())) / 4 % 90
    order = math.hypot(np.sin(turn).mean(), np.cos(turn).mean())
    arms = np.bincount((((a - cross + 45) % 360) // 90).astype(int), minlength=4) / len(a)
    main = 0 if arms[0] + arms[2] >= arms[1] + arms[3] else 1
    pair, other = arms[main] + arms[main + 2], arms[1 - main] + arms[3 - main]
    pitch = float(np.median(s))
    spread = float(np.subtract(*np.percentile(s, [84, 16]))) / 2
    steep, gentle = float((s > 50).mean()), float((s < 40).mean())
    if order < 0.35:
        shape = "complex"
    elif steep > 0.2 and gentle > 0.2 and pair > 0.5:
        shape = "mansard"
    elif max(arms) > 0.8:
        shape = "shed"
    elif pair > 0.8 and min(arms[main], arms[main + 2]) > 0.2:
        shape = "gabled"
    elif other > 0.15 and min(arms[main], arms[main + 2]) > 0.2:
        shape = "hipped"
    else:
        shape = "complex"
    ridge = (cross + 90 * main + 90) % 180 if shape in ("gabled", "hipped", "mansard") else None
    return Roof(
        shape=shape,
        ridge_heading=None if ridge is None else round(ridge, 1),
        pitch_deg=Quantity(
            id="pitch",
            what="roof pitch",
            value=round(pitch, 1),
            unit="deg",
            error=round(max(2.0, spread), 1),
            evidence=Evidence.MEASURED,
            provenance=rule("roof-slope"),
            method="median slope of the laser surface where it is pitched",
        ),
    )
