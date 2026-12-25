"""How many people live where an open picture from above is sharp: asked, not claimed.

    python -m agentmap.overhead.reach POPULATION.tif --places 1000 --out reach.json

Draws places at random, each person on Earth as likely as any other, and fetches a real 120 m wide picture at each
one. What counts is the picture that came back, not what the catalogue promises, so gaps in a programme count
against us. The same seed gives the same places. A run that broke off continues.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from agentmap.core import AgentMapError, LatLon

LIMITS = (0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 10.0)


def draw(population: Path, count: int, seed: int = 1) -> list[LatLon]:
    """Random places weighted by people, uniform within a cell of 30 arc-seconds."""
    import rasterio

    with rasterio.open(population) as r:
        z, t = np.maximum(r.read(1).astype(np.float32), 0), r.transform
    rng = np.random.default_rng(seed)
    rows = z.sum(1, dtype=np.float64)
    picks = np.sort(rng.random(count)) * rows.sum()
    ends = np.cumsum(rows)
    out = []
    for p, u, v in zip(picks, rng.random(count), rng.random(count), strict=True):
        i = min(int(np.searchsorted(ends, p)), len(rows) - 1)
        inside = np.cumsum(z[i], dtype=np.float64)
        j = min(int(np.searchsorted(inside, p - (ends[i] - rows[i]))), z.shape[1] - 1)
        x, y = t * (j + u, i + v)
        out.append(LatLon(lat=round(float(y), 6), lon=round(float(x), 6)))
    return [out[i] for i in rng.permutation(count)]


def ask(at: LatLon) -> dict:
    from . import api
    from .readers import Window

    record: dict = {"lat": at.lat, "lon": at.lon}
    for free in (False, True):  # everything open; then only what may also be used commercially
        found = [s for s in api.available(at, step=0.02) if not free or s.license.commercial is not False]
        found.sort(key=lambda s: ({"rgb": 0, "grey": 1, "cir": 1, "relief": 2}[s.bands], s.gsd_m))
        found = [s for s in found if s.gsd_m < 9 and s.bands != "relief"]
        best = None
        for s in found[:15]:
            try:
                got = api.picture(Window(at, 120, 120, max(s.gsd_m, 0.2)), candidates=[s], floor=False)
            except AgentMapError:
                continue
            if got.sources:
                best = {"source": s.id, "gsd_m": s.gsd_m, "captured": s.captured, "bands": s.bands}
                break
        record["commercial" if free else "open"] = best
    return record


def summary(records: list[dict]) -> dict:
    n = len(records)
    out: dict = {"places": n}
    for kind in ("open", "commercial"):
        shares = {}
        for limit in LIMITS[:-1]:
            k = sum(bool(r[kind]) and r[kind]["gsd_m"] <= limit for r in records)
            p = k / n
            # Wilson interval: honest near 0 and 1 as well.
            z = 1.96
            middle = (p + z * z / (2 * n)) / (1 + z * z / n)
            half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
            shares[f"{limit:g} m"] = [round(p, 3), round(middle - half, 3), round(middle + half, 3)]
        out[kind] = shares
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("population", type=Path)
    p.add_argument("--places", type=int, default=1000)
    p.add_argument("--first", type=int, help="only so many of them now")
    p.add_argument("--out", type=Path, default=Path("reach.json"))
    a = p.parse_args()
    lines = a.out.with_suffix(".jsonl")
    known = {}
    if lines.exists():
        for line in lines.read_text().splitlines():
            r = json.loads(line)
            known[r["lat"], r["lon"]] = r
    places = draw(a.population, a.places)[: a.first]
    todo = [q for q in places if (q.lat, q.lon) not in known]
    with lines.open("a") as f, ThreadPoolExecutor(12) as pool:
        for r in pool.map(ask, todo):
            known[r["lat"], r["lon"]] = r
            f.write(json.dumps(r) + "\n")
            f.flush()
    result = summary([known[q.lat, q.lon] for q in places])
    a.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
