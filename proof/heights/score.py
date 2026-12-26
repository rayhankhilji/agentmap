"""Heights and stated errors of `survey_place` against a flight it doesn't use: `uv run python score.py <folder>...`.

A folder holds reference.npz (xyz: east, north, up in metres around the centre; cls: 2 is ground), centre.json ([lat, lon]) and scene.geojson
(the buildings `survey_place` wrote to files/ground). The rule is in holdout.md; the reference height in README.md.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
from shapely import contains_xy, distance, points, transform
from shapely.geometry import shape


def metres_per_degree(lat):
    """(east, north) on the ellipsoid."""
    p, e = math.radians(lat), 0.00669438002290
    w = 1 - e * math.sin(p) ** 2
    return math.radians(6378137 / math.sqrt(w) * math.cos(p)), math.radians(6378137 * (1 - e) / w**1.5)


def compare(xyz, cls, centre, buildings, half=345, ring=3):
    """One row per building: area, reference at 50, 90 and 95 %, our height, stated error, evidence.

    As the tool defines a height: from the low end of the ground along the outline (5 % of the points within 3 m) to 95 % of the roof.
    """
    lat, lon = centre
    kx, ky = metres_per_degree(lat)
    order = np.argsort(xyz[:, 0])
    xyz, ground = xyz[order], (cls == 2)[order]
    rows = []
    for b in buildings:
        about = b["properties"]
        if b["geometry"]["type"] not in ("Polygon", "MultiPolygon") or about.get("height_m") is None:
            continue
        whole = transform(shape(b["geometry"]), lambda c: (c - [lon, lat]) * [kx, ky])
        part = max(getattr(whole, "geoms", [whole]), key=lambda g: g.area).buffer(0)
        inner = part.buffer(-0.7)
        if inner.is_empty or max(map(abs, inner.bounds)) > half:
            continue
        x0, y0, x1, y1 = part.bounds
        near = slice(*np.searchsorted(xyz[:, 0], (x0 - ring, x1 + ring)))
        p, g = xyz[near], ground[near]
        tall = p[contains_xy(inner, p[:, 0], p[:, 1]), 2]
        q = p[g & (p[:, 1] > y0 - ring) & (p[:, 1] < y1 + ring)]
        low = q[distance(part, points(q[:, :2])) <= ring, 2]  # what stands inside is no ground
        if len(tall) < 20 or len(low) < 10:
            continue
        true = np.percentile(tall, (50, 90, 95)) - np.percentile(low, 5)
        rows.append((part.area, *true, float(about["height_m"]), about.get("height_error_m"), about.get("height_evidence")))
    return rows


def summary(rows) -> dict:
    """The figures of the rule, over all rows given."""
    off = np.array([abs(r[4] - r[3]) for r in rows])
    out = {"buildings": len(rows), "middle_error_m": round(float(np.median(off)), 2), "within_1.5m": round(float(np.mean(off <= 1.5)), 3)}
    said = [r for r in rows if r[6] == "measured" and r[5]]
    if not said:
        return out | {"measured": 0}
    error, cover = np.array([r[5] for r in said]), {}
    for name, k in (("90 %", 2), ("95 %", 3)):
        miss = np.array([abs(r[4] - r[k]) for r in said])
        cover[name] = [round(float(np.mean(miss <= f * error)), 3) for f in (1, 2)]
    one = max(c[0] for c in cover.values())
    gross = {limit: float(np.mean((miss > 3) & (error < limit))) for limit in (1, 1.5, 2)}
    wide = miss[error >= 1.5]
    return out | {
        "measured": len(said),
        "middle_stated_m": round(float(np.median(error)), 2),
        "within_1_and_2_stated": cover,
        "ordinary_error": "too small" if one < 0.60 else "too wide" if one > 0.78 else "right",
        "over_3m": round(float(np.mean(miss > 3)), 3),
        "over_3m_without_warning": round(gross[1.5], 3),
        "the_same_with_a_limit_of_1_and_2_m": [round(gross[1], 3), round(gross[2], 3)],
        "with_a_warning": round(len(wide) / len(said), 3),
        "of_these_over_1.5m_off": round(float(np.mean(wide > 1.5)), 3) if len(wide) else None,
        "gross_errors": "warned of" if gross[1.5] <= 0.02 else "not warned of",
    }


if __name__ == "__main__":
    every = []
    for folder in map(Path, sys.argv[1:]):
        q = np.load(folder / "reference.npz")
        centre = json.loads((folder / "centre.json").read_text())
        rows = compare(q["xyz"], q["cls"], centre, json.loads((folder / "scene.geojson").read_text())["features"])
        every += rows
        print(folder.name, json.dumps(summary(rows)))
    print("all", json.dumps(summary(every)))
