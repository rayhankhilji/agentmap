"""Score a walk along a street from its index.md: how many pictures, in order, longest gap, covered share.

    python proof/score/walk.py proof/truth/walk-paris.json <run folder>/out/index.md ...

Positions are those the index states. "from source" compares each with the position of the original picture, where the
index links one. It doesn't judge the pictures themselves or the way they look; somebody has to open them for that.
"""

import itertools
import json
import math
import re
import sys

ITEM = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f-]{22}")
PAIR = re.compile(r"(-?\d{1,2}\.\d{4,})\D+?(-?\d{1,3}\.\d{4,})")
ALLOWED = 15  # metres between pictures that still count as "about every 10 metres"


def score(truth: dict, text: str) -> dict:
    lat0, lon0 = truth["line"][0]
    kx, ky = 111320 * math.cos(math.radians(lat0)), 111200

    def metres(lat, lon):
        return (lon - lon0) * kx, (lat - lat0) * ky

    line = [metres(*p) for p in truth["line"]]
    pictures = {i: metres(lat, lon) for i, lat, lon in truth["pictures"]}

    def along(x, y):
        best, start = (math.inf, 0.0), 0.0
        for (a, c), (d, e) in itertools.pairwise(line):
            length = math.hypot(d - a, e - c)
            t = max(0, min(1, ((x - a) * (d - a) + (y - c) * (e - c)) / length**2))
            best = min(best, (math.hypot(x - a - t * (d - a), y - c - t * (e - c)), start + t * length))
            start += length
        return best

    steps, off, moved, unknown = [], [], [], 0
    for row in text.splitlines():
        pair = PAIR.search(row)
        if not pair:
            continue
        x, y = metres(float(pair[1]), float(pair[2]))
        distance, at = along(x, y)
        if distance > 100:  # some other pair of numbers
            continue
        steps.append(at)
        off.append(distance)
        ids = ITEM.findall(row)
        known = [pictures[i] for i in ids if i in pictures]
        if known:
            moved.append(min(math.hypot(x - a, y - b) for a, b in known))
        elif ids:
            unknown += 1
    first, last = truth["from_m"], truth["to_m"]
    stops = [first, *sorted(s for s in steps if first <= s <= last), last]
    gaps = [b - a for a, b in itertools.pairwise(stops)]
    missed = sum(g - ALLOWED for g in gaps if g > ALLOWED)
    return {
        "pictures": len(steps),
        "in_order": steps == sorted(steps),
        "longest_gap_m": round(max(gaps), 1),
        "covered": round(1 - missed / (last - first), 2),
        "off_street_m": round(max(off, default=0), 1),
        "from_source_m": round(max(moved), 1) if moved else None,
        "unknown_pictures": unknown,
    }


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        truth = json.load(f)
    for path in sys.argv[2:]:
        with open(path) as f:
            print(path, json.dumps(score(truth, f.read())))
