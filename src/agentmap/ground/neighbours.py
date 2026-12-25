"""Heights of buildings nobody measured, from laser samples of the buildings around them.

A model fitted to a whole city says 5 m for a 40 m tower, because most of a city is low. Close by is better: this
takes the measured buildings nearby, prefers those of similar ground area and similar modelled height, and returns
the spread of their heights. The spread is wide where towers and shops mix, and that is the honest answer there.

Tested on 1,869 buildings of 40 m2 and more in 10 x 13 km of Sharjah, each predicted only from samples more than
200 m away. `python -m agentmap.ground.neighbours` repeats the test.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from agentmap.core import Evidence, Provenance

from .grid import Bounds
from .licenses import ODBL_OSM, merged
from .model import Quantity
from .sources.icesat import LICENSE
from .sources.openheights import GLOBFP_LICENSE

DATA = Path(__file__).parent / "data"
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


@lru_cache(maxsize=1)
def places() -> tuple[Samples, ...]:
    out = []
    for path in sorted(DATA.glob("icesat2_*.csv")):
        with path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        columns = ("lat", "lon", "footprint_m2", "laser_height_m", "globfp_height_m")
        values = [np.array([float(r[c] or "nan") for r in rows]) for c in columns]
        out.append(Samples([r["overture_id"] for r in rows], *values))
    return tuple(out)


def samples_near(where: Bounds) -> Samples | None:
    return next((p for p in places() if p.bounds().intersects(where)), None)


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
                    error=round(max(3.0, 0.1 * h), 1),
                    evidence=Evidence.MEASURED,
                    provenance=LASER,
                    method="satellite laser line across the roof; reads low if it crossed only a lower part",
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
        core = (abs(s.lat - 25.3575) < 0.0077) & (abs(s.lon - 55.388) < 0.0075)
        for name, m in (("all", ok), ("within 0.8 km of 25.3575, 55.3880", ok & core)):
            t, p = s.laser[m], q[m]
            error = np.maximum(1.5, np.maximum((p[:, 3] - p[:, 1]) / 2, (p[:, 4] - p[:, 0]) / 4))
            print(
                f"{name}: n={m.sum()}  mean error {abs(p[:, 2] - t).mean():.1f} m "
                f"(guessing their median {abs(np.median(t) - t).mean():.1f})  "
                f"in 68 % range {np.mean((t >= p[:, 1]) & (t <= p[:, 3])):.0%}  "
                f"in 95 % range {np.mean((t >= p[:, 0]) & (t <= p[:, 4])):.0%}  "
                f"within the stated error {np.mean(abs(p[:, 2] - t) <= error):.0%}"
            )


if __name__ == "__main__":
    _test()
