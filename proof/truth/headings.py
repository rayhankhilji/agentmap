"""Stated heading of open 360 degree pictures against their direction of travel, per contributor.

    python proof/truth/headings.py <lat> <lon> [half size m]

A steady offset is a camera mounted turned; scatter is error. It says nothing about position error, and a source that
derives its heading from travel scores perfectly here even when the picture itself points elsewhere.
"""

import json
import math
import statistics
import sys
import urllib.request
from collections import defaultdict

lat, lon = float(sys.argv[1]), float(sys.argv[2])
half = float(sys.argv[3]) if len(sys.argv) > 3 else 150
kx, ky = 111320 * math.cos(math.radians(lat)), 111200
box = f"{lon - half / kx},{lat - half / ky},{lon + half / kx},{lat + half / ky}"
q = urllib.request.Request(f"https://api.panoramax.xyz/api/search?limit=1000&bbox={box}",
                           headers={"User-Agent": "agentmap-proof/0.1"})
runs = defaultdict(list)
for f in json.load(urllib.request.urlopen(q, timeout=60))["features"]:
    p = f["properties"]
    if p.get("pers:interior_orientation", {}).get("field_of_view") == 360 and p.get("view:azimuth") is not None:
        x, y = f["geometry"]["coordinates"][:2]
        by = (f.get("providers") or [{}])[0].get("name", "?")
        runs[by, f["collection"]].append((p["datetime"], x * kx, y * ky, p["view:azimuth"], f["id"]))


def wrap(a):
    return (a + 180) % 360 - 180


by_source = defaultdict(list)
for (by, _), r in runs.items():
    r.sort()
    for a, b, c in zip(r, r[1:], r[2:], strict=False):
        e, n = c[1] - a[1], c[2] - a[2]
        if 3 < math.hypot(e, n) < 40:
            by_source[by].append((wrap(b[3] - math.degrees(math.atan2(e, n))), b[4]))
for by, v in sorted(by_source.items(), key=lambda i: -len(i[1])):
    d = [abs(x) for x, _ in v]
    print(json.dumps({"by": by, "pictures": len(v), "median_offset": round(statistics.median(x for x, _ in v), 1),
                      "median_abs": round(statistics.median(d), 1),
                      "over_20_deg": round(sum(x > 20 for x in d) / len(d), 3),
                      "over_90_deg": round(sum(x > 90 for x in d) / len(d), 3),
                      "worst": [i for _, i in sorted(v, key=lambda t: -abs(t[0]))[:2]]}, ensure_ascii=False))
