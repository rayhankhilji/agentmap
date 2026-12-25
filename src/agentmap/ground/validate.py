"""How wrong are heights without a laser? Compare every other source with laser surveys, building by building.

    python -m agentmap.ground.validate collect DIR [site ...]   survey the sites, one JSON line per building
    python -m agentmap.ground.validate score DIR                 fit and test, always on a site left out of the fit

`score` prints the constants that `heights.py` uses. A one-sigma error is honest when about 68 % of the
differences lie within it and about 95 % within twice that.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from agentmap.core import LatLon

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
# The constants were never fitted on these.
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


def describe(name: str, off: np.ndarray, sigma: np.ndarray | None = None) -> str:
    a = np.abs(off)
    text = (
        f"{name:32s} n={len(off):5d}  bias {np.median(off):+5.2f}  MAE {a.mean():5.2f}  "
        f"RMSE {np.sqrt((off**2).mean()):5.2f}  68% < {np.percentile(a, 68):5.2f}  95% < {np.percentile(a, 95):5.2f}"
    )
    if sigma is not None:
        text += f"  within 1s {np.mean(a < sigma):.0%}, 2s {np.mean(a < 2 * sigma):.0%}"
    return text


def line_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Least absolute deviations, so that a wrong tag does not bend the line."""
    from scipy.optimize import minimize

    a, b = minimize(lambda p: np.abs(y - p[0] - p[1] * x).mean(), [1.0, 1.0], method="Nelder-Mead").x
    return float(a), float(b)


def score(folder: Path) -> None:
    rows = [json.loads(text) for f in sorted(folder.glob("*.jsonl")) for text in f.open()]
    rows = [r for r in rows if r["truth_error"] <= 1.5 and r["area"] >= 40]
    print(f"{len(rows)} buildings with laser truth on {len({r['site'] for r in rows})} sites\n")
    truth = np.array([r["truth"] for r in rows])
    site = np.array([r["site"] for r in rows])
    inputs = {"floors": [r["floors"] for r in rows]}
    inputs["floors, flat roof"] = [r["floors"] if r["roof"] == "flat" else None for r in rows]
    for source in sorted({s for r in rows for s in r["recorded"]}):
        inputs[source] = [r["recorded"].get(source) for r in rows]

    for name, values in inputs.items():
        x = np.array([np.nan if v is None else v for v in values], float)
        ok = np.isfinite(x)
        sites = [s for s in np.unique(site[ok]) if (ok & (site == s)).sum() >= 10]
        if len(sites) < 2:
            print(f"{name}: too few sites")
            continue
        off, plain, lines = [], [], []
        for s in sites:
            test, rest = ok & (site == s), ok & (site != s)
            a, b = line_fit(x[rest], truth[rest])
            lines.append((a, b))
            off.append(a + b * x[test] - truth[test])
            plain.append(np.median(truth[test]) - truth[test])
        a, b = np.median(np.array(lines), axis=0)
        off = np.concatenate(off)
        print(describe(f"{name}: {a:.2f} + {b:.2f} x", off))
        print(describe("   site median instead", np.concatenate(plain)))

    national = {"ign-bdtopo"}
    print("\nWhat a scene without laser would have said, with its stated errors:")
    _verdict(rows, truth, site, lambda r, k: True)
    print("\nThe same with worldwide sources only, as in a country without open survey data:")
    _verdict(
        rows, truth, site, lambda r, k: k not in national and not (k == "floors" and r["national_floors"])
    )


def _verdict(rows, truth, site, use) -> None:
    from .heights import weigh
    from .licenses import rule
    from .model import Quantity

    best = []
    for r in rows:
        claims = [
            Quantity(id=k, what="h", value=v, error=e, evidence="derived", provenance=rule(k))
            for k, (v, e) in r["claims"].items()
            if k != "comparable" and use(r, k)
        ]
        q, _ = weigh("b", claims)
        best.append((q.value, q.error) if q else (np.nan, np.nan))
    best = np.array(best)
    for name in [*np.unique(site), None]:
        m = np.isfinite(best[:, 0]) & (True if name is None else site == name)
        if m.sum() >= 10:
            print(describe(name or "all", best[m, 0] - truth[m], best[m, 1]))
    for lo, hi in ((0, 6), (6, 12), (12, 20), (20, 30), (30, 300)):
        m = np.isfinite(best[:, 0]) & (truth >= lo) & (truth < hi)
        if m.sum() >= 10:
            print(describe(f"truth {lo} to {hi} m", best[m, 0] - truth[m], best[m, 1]))


if __name__ == "__main__":
    command, folder, *names = sys.argv[1:]
    {"collect": lambda: collect(Path(folder), names), "score": lambda: score(Path(folder))}[command]()
