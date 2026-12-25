"""Heights of buildings nobody measured, from laser samples of the buildings around them.

`gather` asks the ICESat-2 satellite for the buildings its laser lines crossed within a few kilometres of any place
on Earth and keeps them in the cache. The lines cross a city without regard to what stands there, so unlike map
tags these buildings are not mostly towers. A line that crosses only the podium of a tower measures the podium:
against airborne laser in Paris three of four such heights are within 3 m and most of the others far too low.

A model fitted to a whole city says 5 m for a 40 m tower, because most of a city is low. Close by is better: this
takes the measured buildings nearby, prefers those of similar ground area and similar modelled height, and returns
the spread of their heights. The spread is wide where towers and shops mix, and that is the honest answer there.

`python -m agentmap.ground.neighbours` tests every gathered place, predicting each building only from samples more
than 200 m away.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass

import numpy as np

from agentmap.core import AgentMapError, Evidence, LatLon, Provenance

from .grid import Bounds
from .licenses import ODBL_OSM, merged
from .model import Quantity
from .net import cache_dir, put_atomic
from .sources.icesat import LICENSE
from .sources.openheights import GLOBFP_LICENSE

NEAR = 250.0  # metres; stretched until it reaches the 25th sample
SAMPLES = 25
FARTHEST = 1500.0  # beyond this the nearest samples speak about another district
AREA = 1.0  # one sigma of similarity in ln(ground area)
MODEL = 0.5  # one sigma of similarity in ln(modelled height)
QUANTILES = (0.025, 0.16, 0.5, 0.84, 0.975)
LASER = Provenance(source="icesat2", url="https://openaltimetry.earthdatacloud.nasa.gov/", license=LICENSE)
PARENTS = [
    LASER,
    Provenance(source="globfp", url="https://zenodo.org/records/15459025", license=GLOBFP_LICENSE),
    Provenance(source="openstreetmap", license=ODBL_OSM),
]


@dataclass
class Samples:
    ids: list[str]
    lat: np.ndarray
    lon: np.ndarray
    area: np.ndarray
    laser: np.ndarray
    model: np.ndarray  # NaN where 3D-GloBFP has no such building

    def bounds(self) -> Bounds:
        return Bounds(self.lat.min(), self.lon.min(), self.lat.max(), self.lon.max())


COLUMNS = ("lat", "lon", "footprint_m2", "laser_height_m", "globfp_height_m")


def places() -> list[Samples]:
    """Every place gathered so far on this machine."""
    out = []
    for path in sorted((cache_dir() / "icesat2").glob("*.csv")):
        with path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if rows:
            values = [np.array([float(r[c] or "nan") for r in rows]) for c in COLUMNS]
            out.append(Samples([r["overture_id"] for r in rows], *values))
    return out


def samples_near(where: Bounds) -> Samples | None:
    return next((p for p in places() if p.bounds().intersects(where)), None)


def gather(center: LatLon, reach_m: float = 5000, max_requests: int = 12) -> Samples:
    """Laser heights of the buildings that ICESat-2 crossed around a place. Takes 20 to 60 s per request.

    Answers are kept, so a second call with more requests goes on where the first one stopped.
    """
    import shapely

    from .sources import icesat, overture

    north, east = reach_m / 111_000, reach_m / (111_320 * math.cos(math.radians(center.lat)))
    where = Bounds(center.lat - north, center.lon - east, center.lat + north, center.lon + east)
    found = icesat.photons(where, max_requests)
    rows = [r for r in overture.read("building", where) if "Polygon" in r["geometry"].geom_type]
    outlines = [r["geometry"] for r in rows]
    roofs = icesat.roofs(found, outlines)
    if not roofs:
        raise AgentMapError(
            f"{found.asked} ICESat-2 passes crossed no building here that could be read ({len(found.failed)} requests failed)"
        )
    hit = sorted(roofs)
    shapes = [outlines[i] for i in hit]
    try:
        model = modelled(where, shapes)
    except AgentMapError:  # the samples are worth having without it
        model = np.full(len(hit), np.nan)
    k = 111_000 * 111_320 * math.cos(math.radians(center.lat))
    lines = [("overture_id", *COLUMNS)]
    for i, shape, m in zip(hit, shapes, model, strict=True):
        c = shape.centroid
        lines.append(
            (rows[i]["id"], f"{c.y:.6f}", f"{c.x:.6f}", f"{shapely.area(shape) * k:.0f}")
            + (f"{roofs[i].height:.1f}", f"{m:.1f}" if math.isfinite(m) else "")
        )
    path = cache_dir() / "icesat2" / f"{center.lat:.5f}_{center.lon:.5f}.csv"
    put_atomic(path, "\n".join(",".join(v) for v in lines).encode())
    s = samples_near(Bounds(center.lat, center.lon, center.lat, center.lon))
    if s is None:
        raise AgentMapError("the laser lines crossed buildings only to one side of this place")
    return s


def predict(distance, area, model, s_area, s_model, s_height, skip_within: float = 0.0) -> np.ndarray:
    """[buildings, 5] height quantiles. `distance` is [buildings, samples] in metres; NaN where samples are far."""
    d = np.where(distance > skip_within, distance, np.inf)
    nth = min(SAMPLES, d.shape[1]) - 1
    reach = np.partition(d, nth, axis=1)[:, nth]
    w = np.exp(-0.5 * (d / np.maximum(NEAR, reach)[:, None]) ** 2)
    w = w * np.exp(-0.5 * ((np.log(area)[:, None] - np.log(s_area)[None]) / AREA) ** 2)
    a, b = np.log(np.clip(model, 1, 300))[:, None], np.log(np.clip(s_model, 1, 300))[None]
    both, neither = np.isfinite(a) & np.isfinite(b), ~np.isfinite(a) & ~np.isfinite(b)
    like = np.exp(-0.5 * ((np.nan_to_num(a) - np.nan_to_num(b)) / MODEL) ** 2)
    w = w * np.where(both, like, np.where(neither, 1.0, 0.1))
    order = np.argsort(s_height)
    c = np.cumsum(w[:, order], axis=1)
    total = c[:, -1:]
    picks = [np.minimum((c < q * total).sum(1), len(order) - 1) for q in QUANTILES]
    out = s_height[order][np.stack(picks, axis=1)]
    out[(reach > FARTHEST) | (total[:, 0] <= 0)] = np.nan
    return out


def modelled(where: Bounds, outlines) -> np.ndarray:
    """3D-GloBFP height for each outline (shapely, degrees) that one of its buildings covers by half, else NaN."""
    import shapely

    from .sources import openheights

    records = openheights.height_claims(where, ("globfp",))
    out = np.full(len(outlines), np.nan)
    if not records:
        return out
    theirs = np.array([r.footprint for r in records], dtype=object)
    heights = np.array([r.height for r in records])
    outlines = np.array(outlines, dtype=object)
    i, j = shapely.STRtree(theirs).query(outlines, predicate="intersects")
    shared = shapely.area(shapely.intersection(outlines[i], theirs[j]))
    covered, sums = np.zeros(len(outlines)), np.zeros(len(outlines))
    np.add.at(covered, i, shared)
    np.add.at(sums, i, shared * heights[j])
    good = covered > 0.5 * shapely.area(outlines)
    out[good] = sums[good] / covered[good]
    return out


def claims(ids, lat, lon, area, model, where: Bounds) -> list[Quantity | None]:
    """For each building: what the laser measured on it, or the spread of what it measured around it, or None."""
    s = samples_near(where)
    if s is None:
        return [None] * len(ids)
    north = (np.asarray(lat)[:, None] - s.lat[None]) * 111_000
    east = (np.asarray(lon)[:, None] - s.lon[None]) * 111_320 * math.cos(math.radians(float(np.mean(lat))))
    area = np.maximum(np.asarray(area, float), 1)
    q = predict(np.hypot(north, east), area, np.asarray(model, float), s.area, s.model, s.laser)
    hit = {id: h for id, h in zip(s.ids, s.laser, strict=True)}
    out: list[Quantity | None] = []
    for id, (low, q16, middle, q84, high) in zip(ids, q, strict=True):
        if id in hit:
            h = float(hit[id])
            out.append(
                Quantity(
                    id=f"{id}/height/icesat2",
                    what="height",
                    value=round(h, 1),
                    error=round(math.hypot(3.0, 0.2 * h), 1),
                    evidence=Evidence.MEASURED,
                    provenance=LASER,
                    method="satellite laser line across the building; too low where it crossed only a lower wing",
                )
            )
        elif math.isfinite(middle):
            out.append(
                Quantity(
                    id=f"{id}/height/neighbours",
                    what="height",
                    value=round(float(middle), 1),
                    error=round(max(1.5, float(q84 - q16) / 2, float(high - low) / 4), 1),
                    range95=(round(float(low), 1), round(float(high), 1)),
                    evidence=Evidence.ASSUMED,
                    provenance=merged(PARENTS, "neighbours"),
                    method="middle of laser-measured buildings nearby, preferring similar ground area and form",
                )
            )
        else:
            out.append(None)
    return out


def _test() -> None:
    for s in places():
        north, east = s.lat * 111_000, s.lon * 111_320 * math.cos(math.radians(s.lat.mean()))
        d = np.hypot(north[:, None] - north[None], east[:, None] - east[None])
        q = predict(d, s.area, s.model, s.area, s.model, s.laser, skip_within=200)
        ok = np.isfinite(q[:, 2]) & (s.area >= 40)
        if not ok.any():
            continue
        t, p = s.laser[ok], q[ok]
        error = np.maximum(1.5, np.maximum((p[:, 3] - p[:, 1]) / 2, (p[:, 4] - p[:, 0]) / 4))
        print(
            f"{s.lat.mean():.2f}, {s.lon.mean():.2f}: n={ok.sum()}  mean error {abs(p[:, 2] - t).mean():.1f} m "
            f"(guessing their median {abs(np.median(t) - t).mean():.1f})  "
            f"in 95 % range {np.mean((t >= p[:, 0]) & (t <= p[:, 4])):.0%}  "
            f"within the stated error {np.mean(abs(p[:, 2] - t) <= error):.0%}"
        )


if __name__ == "__main__":
    _test()
