"""How wrong are heights without a laser? Compare every other source with laser surveys, building by building.

    python -m agentmap.ground.validate collect DIR [site ...]   survey the sites, one JSON line per building
    python -m agentmap.ground.validate score DIR                 fit, and test on sites left out of the fit

`score` prints the constants that `heights.py` uses. A one-sigma error is honest when about 68 % of the
differences lie within it and about 95 % within twice that.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from agentmap.core import LatLon, Provenance

from .heights import RECORDED, STOREYS, Rule, from_floors, from_record, kind, weigh
from .licenses import rule

SITES = {
    "paris-marais": (48.8590, 2.3580),
    "lyon-partdieu": (45.7610, 4.8570),
    "marseille-nord": (43.3380, 5.3700),
    "toulouse-mirail": (43.5760, 1.4000),
    "creteil": (48.7800, 2.4580),
    "la-defense": (48.8920, 2.2400),
    "strasbourg": (48.5830, 7.7480),
    "bordeaux": (44.8400, -0.5750),
    "nantes-suburb": (47.2500, -1.6000),
    "villeurbanne": (45.7700, 4.8900),
    "rennes": (48.1200, -1.6900),
    "grenoble": (45.1700, 5.7200),
    "nice": (43.7000, 7.2600),
    "village-alsace": (48.1660, 7.2980),
}
ABROAD = {
    "us-chicago": (41.8827, -87.6400),
    "us-philadelphia": (39.9500, -75.1700),
    "us-houston": (29.7360, -95.4200),
    "us-portland": (45.5300, -122.6900),
    "us-denver": (39.7480, -104.9950),
    "us-minneapolis": (44.9770, -93.2650),
    "nz-wellington": (-41.2900, 174.7770),
    "nz-auckland": (-36.8500, 174.7650),
    "nz-christchurch": (-43.5300, 172.6200),
    "jp-tokyo": (35.6830, 139.7650),
    "jp-osaka": (34.6950, 135.5000),
    "jp-sapporo": (43.0550, 141.3500),
}


def collect(folder: Path, names: list[str], size: float = 1000) -> None:
    from .build import survey
    from .local import shape_of

    folder.mkdir(parents=True, exist_ok=True)
    places = SITES | ABROAD
    for name in names or places:
        scene = survey(LatLon(lat=places[name][0], lon=places[name][1]), size)
        laser = scene.surface.provenance.source if scene.surface and scene.surface.native_step <= 2 else None
        if any(c.provenance.source == "plateau" for b in scene.buildings for c in b.height_claims):
            laser = "plateau"
        if laser is None:
            print(f"{name}: no laser survey, skipped")
            continue
        with (folder / f"{name}.jsonl").open("w") as f:
            for b in scene.buildings:
                truth = next((c for c in b.height_claims if c.provenance.source == laser), None)
                if truth is None or b.part_of:
                    continue
                shape = shape_of(b.polygons)
                row = {
                    "site": name,
                    "area": round(shape.area, 1),
                    "truth": truth.value,
                    "truth_error": truth.error,
                    "truth_method": truth.method,
                    "roof": b.roof.shape,
                    "use": b.use,
                    "floors": b.floors.value if b.floors else None,
                    "national_floors": bool(
                        b.floors and b.floors.provenance.source in ("ign-bdtopo", "plateau")
                    ),
                    "recorded": {
                        c.provenance.source: c.raw
                        for c in b.height_claims
                        if c.raw is not None and not c.id.endswith("/floors")
                    },
                    "claims": {
                        c.id.rsplit("/", 1)[-1]: [c.value, c.error] for c in b.height_claims if c is not truth
                    },
                }
                f.write(json.dumps(row) + "\n")
        print(f"{name}: {len(scene.buildings)} buildings", flush=True)


def describe(name: str, said: np.ndarray, truth: np.ndarray, sigma: np.ndarray) -> str:
    off = said - truth
    a = np.abs(off)
    return (
        f"{name:28s} n={len(off):5d}  bias {np.median(off):+6.2f}  mean error {a.mean():5.2f}  "
        f"68% < {np.percentile(a, 68):5.1f}  95% < {np.percentile(a, 95):5.1f}  "
        f"within 1s {np.mean(a <= sigma):.0%}, 2s {np.mean(a <= 2 * sigma):.0%}"
    )


def fit(x: np.ndarray, truth: np.ndarray, site: np.ndarray, keep_scale: bool = False) -> Rule:
    """A rule whose stated errors hold: 70 % within one sigma and 93 % within two, for low and tall alike.

    No site counts more than 60 buildings, so a large housing estate does not set the rule for the world.
    """
    from scipy.optimize import minimize

    counts = {s: (site == s).sum() for s in np.unique(site)}
    w = np.array([min(1.0, 60 / counts[s]) for s in site])
    base, slope = 0.0, 1.0
    if not keep_scale:
        # Least absolute deviations, so that a wrong tag does not bend the line.
        start = [3.0, 3.0 if np.median(x) < 12 else 1.0]
        line = minimize(lambda p: (w * np.abs(truth - p[0] - p[1] * x)).sum(), start, method="Nelder-Mead").x
        base, slope = float(line[0]), float(line[1])
    h = base + slope * x
    off = np.abs(h - truth)
    edges = np.quantile(h, [0.25, 0.5, 0.75, 0.9])
    group = np.searchsorted(edges, h, side="right")
    best = (np.inf, 0.0, 0.0)
    for fixed in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0):
        for share in (0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.22, 0.26, 0.30, 0.35, 0.40, 0.50):
            sigma = np.hypot(fixed, share * h)
            miss = 1e-3 * np.average(sigma, weights=w)
            for g in range(5):
                m = group == g
                if m.sum() >= 8:
                    miss += abs(np.average(off[m] <= sigma[m], weights=w[m]) - 0.70)
                    miss += abs(np.average(off[m] <= 2 * sigma[m], weights=w[m]) - 0.93)
            best = min(best, (miss, fixed, share))
    return Rule(base, slope, best[1], best[2])


NATIONAL = {"ign-bdtopo", "plateau"}
SOURCES = ("openstreetmap", "microsoft-buildings", "usgs-lidar", "ign-bdtopo")
AS_IT_IS = {"openstreetmap", "usgs-lidar"}  # recorded heights that need no correction, only an error


def rules(rows: list[dict]) -> tuple[dict[str, Rule], dict[str, Rule]]:
    """The constants of `heights.py`, fitted to these rows."""

    def one(pairs: list, keep_scale: bool = False) -> Rule | None:
        if len(pairs) < 60:
            return None
        x, t, s = zip(*pairs, strict=True)
        return fit(np.array(x, float), np.array(t), np.array(s), keep_scale)

    floors = {
        k: one([(r["floors"], r["truth"], r["site"]) for r in rows if r["floors"] and kind(r["use"]) == k])
        for k in STOREYS
    }
    recorded = {
        k: one([(r["recorded"][k], r["truth"], r["site"]) for r in rows if k in r["recorded"]], k in AS_IT_IS)
        for k in SOURCES
    }
    return (
        {k: v or STOREYS[k] for k, v in floors.items()},
        {k: v or RECORDED[k] for k, v in recorded.items()},
    )


def score(folder: Path) -> None:
    rows = [json.loads(text) for f in sorted(folder.glob("*.jsonl")) for text in f.open()]
    # Japan's model gives a plain survey height where roofs were not modelled; cities define that differently.
    rows = [
        r
        for r in rows
        if r["truth_error"] <= 2.6 and r["area"] >= 40 and "surveyed height" not in r["truth_method"]
    ]
    sites = sorted({r["site"] for r in rows})
    print(f"{len(rows)} buildings with surveyed heights on {len(sites)} sites. Constants from all of them:")
    for table in rules(rows):
        for k, r in table.items():
            print(f"  {k:20s} {r.base:+.2f} + {r.slope:.2f} x   sigma^2 = {r.fixed}^2 + ({r.share:.2f} h)^2")

    truth = np.array([r["truth"] for r in rows])
    site = np.array([r["site"] for r in rows])
    country = np.array([s[:2] if s[:3] in ("us-", "jp-", "nz-") else "fr" for s in site])
    world = {"floors", "openstreetmap", "microsoft-buildings"}
    for title, left, wanted in (
        ("Worldwide map sources, constants from the other sites", site, world),
        ("Worldwide map sources, constants from the other countries", country, world),
        ("With national data, constants from the other sites", site, {"floors", *SOURCES}),
    ):
        without = {v: rules([r for r, x in zip(rows, left, strict=True) if x != v]) for v in np.unique(left)}
        said = np.array([_say(r, without[x], wanted) for r, x in zip(rows, left, strict=True)])
        ok = np.isfinite(said[:, 0])
        print(f"\n{title}")
        groups = [("all", ok)] + [(c, ok & (country == c)) for c in np.unique(country)]
        for lo, hi in ((0, 12), (12, 30), (30, 60), (60, 500)):
            groups.append((f"we say {lo} to {hi} m", ok & (said[:, 0] >= lo) & (said[:, 0] < hi)))
        if left is site:
            groups += [(s, ok & (site == s)) for s in sites]
        for name, m in groups:
            if m.sum() >= 10:
                print(describe(name, said[m, 0], truth[m], said[m, 1]))


def _say(r: dict, constants, wanted: set[str]) -> tuple[float, float]:
    floors, recorded = constants
    claims = []
    if r["floors"] and "floors" in wanted and (not r["national_floors"] or "ign-bdtopo" in wanted):
        claims.append(from_floors("b", r["floors"], rule("floors"), r["use"], floors))
    for k, v in r["recorded"].items():
        if k in wanted:
            source = Provenance(source=k, license=rule(k).license)
            claims.append(from_record("b", v, source, rules=recorded))
    q, _ = weigh("b", claims)
    return (q.value, q.error) if q else (np.nan, np.nan)


if __name__ == "__main__":
    command, folder, *names = sys.argv[1:]
    {"collect": lambda: collect(Path(folder), names), "score": lambda: score(Path(folder))}[command]()
