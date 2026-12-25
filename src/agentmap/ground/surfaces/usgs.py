"""United States: terrain from the 3DEP elevation service, surface from the public 3DEP laser points.

The points are the Entwine tiles in the open bucket usgs-lidar-public, read as plain HTTPS files, so no
credentials are involved. They are stored in Web Mercator, whose metres are longer than real ones by
1 / cos(latitude), so positions are moved to UTM. Their metadata does not state the unit of the heights, and US
surveys are often made in feet, so the unit is found by comparing the ground points with the terrain model.
"""

from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np

from agentmap.core import AgentMapError, License

from .. import net
from ..grid import Bounds, Grid, Survey
from . import _raster as r

_DEM = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer"
_POINTS = "https://usgs-lidar-public.s3.amazonaws.com"
_INDEX = "https://raw.githubusercontent.com/hobuinc/usgs-lidar/master/boundaries/resources.geojson"

_MAX_POINTS = 24_000_000  # read per request; deeper levels of the octree are left out beyond this
_FEET = 0.3048
_TRIES = 5  # the elevation service answers 502 and 504 now and then, and works a few seconds later
_NOISE = (7, 18)
_BUILDING, _GROUND = 6, 2

_LICENSE = License(
    id="LicenseRef-US-Public-Domain",
    url="https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits",
    attribution="U.S. Geological Survey, 3D Elevation Program",
    commercial=True,
    derivatives=True,
)

Node = tuple[int, int, int, int]  # depth, x, y, z


def _year(name: str) -> int:
    """Year of the flights from names such as USGS_LPC_IL_Cook_2017_LAS_2019 or CA_LosAngeles_1_B23."""
    name = re.sub(r"_LAS_\d{4}$", "", name)
    if m := re.search(r"(?<!\d)(20[0-3]\d)(?!\d)", name):
        return int(m[1])
    if m := re.search(r"_[A-Z](\d\d)$", name):  # the fiscal year of the task order
        return 2000 + int(m[1])
    return 0


def _surveys(where: Bounds) -> list[str]:
    """Point clouds that reach into the box: those that cover all of it first, newest first."""
    from shapely.geometry import box, shape

    asked = box(where.west, where.south, where.east, where.north)
    found = []
    for f in json.loads(net.fetch(_INDEX))["features"]:
        outline = shape(f["geometry"])
        if not outline.intersects(asked):
            continue
        share = outline.buffer(0).intersection(asked).area / asked.area if asked.area else 1
        if share > 0.05:
            name = f["properties"]["url"].split("/")[-2]
            found.append((share < 0.98, -_year(name) if share >= 0.98 else -share, name))
    return [name for *_, name in sorted(found)]


@dataclass
class _Cloud:
    """The octree of one survey, cut to a box in Web Mercator."""

    name: str
    cube: list[float]

    @classmethod
    def open(cls, name: str) -> _Cloud | None:
        body = r.fetch_optional(f"{_POINTS}/{name}/ept.json")
        if body is None:
            return None
        about = json.loads(body)
        srs = str(about.get("srs", {}).get("horizontal"))
        if about["dataType"] != "laszip" or srs != "3857":
            return None
        return cls(name, about["bounds"])

    def _touches(self, node: Node, box: r.Box) -> bool:
        d, x, y, _ = node
        side = (self.cube[3] - self.cube[0]) / 2**d
        left, bottom = self.cube[0] + x * side, self.cube[1] + y * side
        return left < box[2] and left + side > box[0] and bottom < box[3] and bottom + side > box[1]

    def _share(self, node: Node, box: r.Box) -> float:
        """Part of a node's ground area that lies in the box."""
        d, x, y, _ = node
        side = (self.cube[3] - self.cube[0]) / 2**d
        left, bottom = self.cube[0] + x * side, self.cube[1] + y * side
        w = min(left + side, box[2]) - max(left, box[0])
        h = min(bottom + side, box[3]) - max(bottom, box[1])
        return max(w, 0) * max(h, 0) / side**2

    def nodes(self, box: r.Box) -> dict[Node, int]:
        """Every node over the box with its number of points."""
        out: dict[Node, int] = {}
        pages = [(0, 0, 0, 0)]
        while pages:
            urls = [f"{_POINTS}/{self.name}/ept-hierarchy/{'-'.join(map(str, p))}.json" for p in pages]
            bodies = r.together(*(lambda u=u: net.fetch(u) for u in urls), workers=8)
            pages = []
            for body in bodies:
                for key, count in json.loads(body).items():
                    node = tuple(int(v) for v in key.split("-"))
                    if not self._touches(node, box):
                        continue
                    if count < 0:  # continued in a file of its own
                        pages.append(node)
                    elif count > 0:
                        out[node] = count
            pages = [p for p in pages if p not in out]
        return out

    def chosen(self, box: r.Box) -> tuple[list[Node], float]:
        """The nodes to read, coarse levels first until the budget is used, and points per m2 of map."""
        nodes, budget, expected = self.nodes(box), _MAX_POINTS, 0.0
        take: list[Node] = []
        for depth in sorted({n[0] for n in nodes}):
            level = [n for n in nodes if n[0] == depth]
            size = sum(nodes[n] for n in level)
            if take and size > budget:
                break
            budget -= size
            take += level
            expected += sum(nodes[n] * self._share(n, box) for n in level)
        return take, expected / ((box[2] - box[0]) * (box[3] - box[1]))

    def read(self, node: Node) -> dict[str, np.ndarray]:
        import laspy

        d = "-".join(map(str, node))
        las = laspy.read(io.BytesIO(net.fetch(f"{_POINTS}/{self.name}/ept-data/{d}.laz")))
        kind = np.asarray(las.classification)
        keep = ~np.isin(kind, _NOISE)
        for flag in ("withheld", "synthetic"):
            keep &= ~np.asarray(getattr(las, flag, np.zeros(len(kind), bool)), dtype=bool)
        out = {"x": las.x, "y": las.y, "z": las.z, "kind": kind}
        if "gps_time" in las.point_format.dimension_names:
            out["time"] = las.gps_time
        return {k: np.asarray(v)[keep] for k, v in out.items()}


class _Warp:
    """Web Mercator to UTM by a quadratic fitted over the box: under a millimetre off, and very fast."""

    def __init__(self, box: r.Box, epsg: int):
        from pyproj import Transformer

        self.x0, self.y0 = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        x, y = np.meshgrid(np.linspace(box[0], box[2], 9), np.linspace(box[1], box[3], 9))
        e, n = Transformer.from_crs(3857, epsg, always_xy=True).transform(x.ravel(), y.ravel())
        self.k, *_ = np.linalg.lstsq(self._terms(x.ravel(), y.ravel()), np.column_stack([e, n]), rcond=None)

    def _terms(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        u, v = (x - self.x0) / 1000, (y - self.y0) / 1000
        return np.column_stack([np.ones_like(u), u, v, u * u, u * v, v * v])

    def __call__(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        out = self._terms(x, y) @ self.k
        return out[:, 0], out[:, 1]


def _unit(z: np.ndarray, terrain: np.ndarray) -> tuple[float, float] | None:
    """(metres per unit of z, spread of the ground against the terrain) or None when neither unit fits.

    The spread is 1.4826 times the median absolute residual, a one-sigma figure that ignores outliers.
    """
    ok = np.isfinite(terrain)
    if ok.sum() < 200:
        return None
    z, terrain = z[ok], terrain[ok]
    # Judged where the ground lies furthest from zero, because near sea level the two units look alike.
    far = np.abs(terrain) >= np.quantile(np.abs(terrain), 0.9)
    miss = {f: float(np.median(np.abs(z[far] * f - terrain[far]))) for f in (1.0, _FEET)}
    factor = min(miss, key=miss.get)
    if miss[factor] > 2 or max(miss.values()) < 0.3 + 2 * miss[factor]:
        return None
    residual = z * factor - terrain
    return factor, 1.4826 * float(np.median(np.abs(residual - np.median(residual))))


def _when(gps_time: np.ndarray) -> datetime | None:
    """Median date of the pulses. GPS time comes as seconds since 1980, usually minus one billion."""
    if not gps_time.size:
        return None
    t = float(np.median(gps_time))
    if abs(t) < 1e6:  # seconds of a week; the week itself is not recorded
        return None
    when = datetime(1980, 1, 6, tzinfo=UTC) + timedelta(seconds=t if t > 9e8 else t + 1e9)
    return (
        when.replace(microsecond=0) if datetime(2000, 1, 1, tzinfo=UTC) < when < datetime.now(UTC) else None
    )


def _despike(z: np.ndarray) -> np.ndarray:
    """Remove single cells that stand over 25 m above all their neighbours: birds and stray echoes."""
    from scipy.ndimage import maximum_filter

    ring = np.ones((3, 3), bool)
    ring[1, 1] = False
    around = maximum_filter(np.where(np.isnan(z), -np.inf, z), footprint=ring, mode="nearest")
    out = z.copy()
    out[np.isfinite(around) & (z > around + 25)] = np.nan
    return out


def _surface(cloud: _Cloud, box: r.Box, epsg: int, dtm: Grid) -> tuple[Grid, float, datetime | None] | None:
    """Highest point per cell in metres, the measured spread on the ground, and the date."""
    from concurrent.futures import ThreadPoolExecutor

    from pyproj import Transformer

    back = Transformer.from_crs(epsg, 3857, always_xy=True)
    map_box = back.transform_bounds(*box, densify_pts=21)
    nodes, density = cloud.chosen(map_box)
    if not nodes:
        return None
    # Web Mercator squares are larger than real ones, so the real density is higher.
    true_area = (box[2] - box[0]) * (box[3] - box[1])
    density *= (map_box[2] - map_box[0]) * (map_box[3] - map_box[1]) / true_area
    step = 0.5 if density >= 12 else 1.0
    warp = _Warp(map_box, epsg)
    left, bottom, right, top = box
    rows, cols = round((top - bottom) / step), round((right - left) / step)
    highest, roof = (np.full(rows * cols, -np.inf, np.float32) for _ in range(2))
    ground, times = [], []

    def load(node: Node):
        p = cloud.read(node)
        x, y = warp(p["x"], p["y"])
        col, row = np.floor((x - left) / step), np.floor((top - y) / step)
        inside = (col >= 0) & (col < cols) & (row >= 0) & (row < rows)
        cell = (row[inside] * cols + col[inside]).astype(np.int64)
        return cell, x[inside], y[inside], {k: v[inside] for k, v in p.items()}

    with ThreadPoolExecutor(8) as pool:
        for i in range(0, len(nodes), 32):  # in batches, so that memory stays small
            for cell, x, y, p in pool.map(load, nodes[i : i + 32]):
                z = p["z"].astype(np.float32)
                np.maximum.at(highest, cell, z)
                on_roof = p["kind"] == _BUILDING
                np.maximum.at(roof, cell[on_roof], z[on_roof])
                low = np.flatnonzero(p["kind"] == _GROUND)[::20]
                ground.append(np.column_stack([x[low], y[low], p["z"][low]]))
                times.append(p.get("time", np.empty(0))[::50])
    seen = np.concatenate(ground)
    found = _unit(seen[:, 2], dtm.sample(seen[:, 0], seen[:, 1]))
    if found is None:
        return None
    # Where a roof was classified, it beats the tree, crane or mast above it.
    z = np.where(np.isfinite(roof), roof, highest)
    z = r.clean(z * found[0]).reshape(rows, cols)
    x, y = np.meshgrid(left + (np.arange(cols) + 0.5) * step, top - (np.arange(rows) + 0.5) * step)
    z[z < dtm.sample(x, y) - 5] = np.nan  # echoes from below the ground, where nothing else hit the cell
    grid = Grid(_despike(z), left, top, step, epsg)
    return grid, found[1], _when(np.concatenate(times))


def _terrain_step(where: Bounds) -> float | None:
    """Coarsest cell size that the elevation service holds at the corners and the centre; None if nothing."""
    lon, lat = (where.west + where.east) / 2, (where.south + where.north) / 2
    points = [[lon, lat]] + [[x, y] for x in (where.west, where.east) for y in (where.south, where.north)]
    geometry = json.dumps({"points": points, "spatialReference": {"wkid": 4326}})
    params = {"geometry": geometry, "geometryType": "esriGeometryMultipoint", "f": "json"}
    answer = json.loads(net.fetch(f"{_DEM}/getSamples", params, tries=_TRIES))
    if "error" in answer:
        raise AgentMapError(f"the 3DEP elevation service failed: {answer['error'].get('message')}")
    steps = [s["resolution"] for s in answer.get("samples", []) if s.get("value") not in (None, "NoData")]
    if not steps:
        return None
    coarsest = float(max(steps))
    return coarsest * 111320 if coarsest < 0.05 else coarsest  # some sources report degrees


def _vertical(where: Bounds) -> str:
    """NAVD88, except on the islands, which it does not reach."""
    lon, lat = (where.west + where.east) / 2, (where.south + where.north) / 2
    if lat < 19 and lon > -68.5:
        return "EPSG:6641" if lon < -65.2 else "EPSG:6642"  # Puerto Rico, Virgin Islands
    if lat < 24 and lon < -150:
        return "EPSG:5714"  # Hawaii has no official datum; its heights are local mean sea level
    return "EPSG:5703"


class _Usgs:
    id = "usgs-3dep"
    rank = 20  # after the national sources of its neighbours, because its terrain crosses the border
    bounds = Bounds(17.5, -180, 71.6, -64.5)

    def fetch(self, where: Bounds) -> Survey | None:
        native = _terrain_step(where)
        if native is None or native > 15:  # the 30 m model reaches far into Canada and Mexico
            return None
        # Zones of NAD83. The survey coordinates are NAD83 and the point tiles were written to Web Mercator
        # without a datum shift, so everything here agrees; against WGS84 of today NAD83 lies 1 to 2 m off.
        epsg = 26900 + int(((where.west + where.east) / 2 + 180) // 6) + 1
        box = r.project(where, epsg, 1)
        dtm = r.image_server(_DEM, box, 1, epsg, tries=_TRIES)
        if not r.has_data(dtm):
            return None
        names, best = _surveys(where), None
        for name in names[:4]:
            cloud = _Cloud.open(name)
            made = _surface(cloud, box, epsg, dtm) if cloud else None
            if made is None:
                continue
            full = float(np.isfinite(made[0].z).mean())
            if best is None or full > best[0] + 0.2:
                best = full, name, made
            if best[0] > 0.7:  # the rest is water or shadow
                break
        dsm, spread, when = best[2] if best else (None, 0.0, None)
        return r.survey(
            dsm,
            dtm,
            source=self.id,
            source_id=best[1] if best else "3DEPElevation",
            url=f"{_POINTS}/{best[1]}/ept.json" if best else _DEM,
            license=_LICENSE,
            captured_at=when,
            # 10 cm is what the 3DEP lidar base specification allows (RMSEz, quality levels 1 and 2). Where the
            # ground points stray further from the terrain model than that, their measured spread is used.
            # Without points: the same 10 cm for the 1 m terrain, and for coarser ones the 0.82 m RMSE that USGS
            # states for the 1/3 arc-second model (FAQ on the vertical accuracy of 3DEP DEMs).
            error=max(0.10, spread) if best else 0.10 if native < 1.5 else 0.82,
            vertical=_vertical(where),
            native_step=dsm.step if dsm else native,
        )


SOURCE = _Usgs()
