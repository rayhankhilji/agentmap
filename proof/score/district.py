"""Score the district task: which street sides within 250 m are shown, for the archive and for each answer alike.

    python proof/score/district.py <lat> <lon> <OpenStreetMap elements.json> <archive pictures.json> <index.csv> ...

Every street is cut into 10 m pieces with two sides, judged at a point 8 m left and right of its line. A picture shows
such a point if it lies 3 to `REACH` m from the camera, inside the picture's width, with no mapped building between.
The camera looks along its own track, since recorded headings are often wrong. Pictures are taken from the ids an index
cites, so an answer can't gain by what it claims. Whether they show a front or a wall somebody has to see for himself.

archive: [{"id", "lat", "lon", "drive", "time", "wide", "heading"}], `wide` in degrees, 360 for all round.
"""

import csv
import itertools
import json
import math
import re
import sys

ITEM = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|(?<!\d)\d{8,}(?!\d)")
NOT_STREETS = {"footway", "steps", "cycleway", "path", "corridor", "platform", "proposed", "construction", "elevator"}
RADIUS, STEP, ASIDE, REACH = 250, 10, 8, 35


def pieces(lat, lon, elements):
    """Pieces of street as (way, name, side, x, y), and buildings as polygons, in metres from the centre."""
    kx, ky = 111320 * math.cos(math.radians(lat)), 111200
    nodes = {e["id"]: ((e["lon"] - lon) * kx, (e["lat"] - lat) * ky) for e in elements if e["type"] == "node"}
    streets, buildings = [], []
    for e in elements:
        tags = e.get("tags", {})
        if e["type"] != "way" or not ("highway" in tags or "building" in tags):
            continue
        line = [((p["lon"] - lon) * kx, (p["lat"] - lat) * ky) for p in e["geometry"]] if "geometry" in e else [
            nodes[n] for n in e["nodes"] if n in nodes]
        if "building" in tags:
            buildings.append(line)
        elif tags["highway"] not in NOT_STREETS and tags.get("area") != "yes":
            left = STEP / 2
            for (a, b), (c, d) in itertools.pairwise(line):
                length = math.hypot(c - a, d - b)
                while left < length:
                    x, y = a + (c - a) * left / length, b + (d - b) * left / length
                    ux, uy = (c - a) / length, (d - b) / length
                    if math.hypot(x, y) <= RADIUS:
                        for side, s in (("left", 1), ("right", -1)):
                            at = x - uy * ASIDE * s, y + ux * ASIDE * s
                            streets.append((e["id"], tags.get("name", ""), side, *at))
                    left += STEP
                left -= length
    return streets, buildings


def cameras(lat, lon, archive):
    """id -> (x, y, direction or None, half width), looking along the drive where the camera moved."""
    kx, ky = 111320 * math.cos(math.radians(lat)), 111200
    out, drives = {}, {}
    for p in archive:
        drives.setdefault(p["drive"], []).append((p["time"], (p["lon"] - lon) * kx, (p["lat"] - lat) * ky, p))
    for drive in drives.values():
        drive.sort(key=lambda d: d[0])
        for i, (_, x, y, p) in enumerate(drive):
            look = p.get("heading")
            for near in (1, 2, 3, 4):
                a, b = drive[max(0, i - near)], drive[min(len(drive) - 1, i + near)]
                if 6 <= math.dist(a[1:3], b[1:3]) <= 80:
                    look = math.degrees(math.atan2(b[1] - a[1], b[2] - a[2])) % 360
                    break
            out[p["id"]] = (x, y, look, p["wide"] / 2)
    return out


def crosses(p, q, polygon) -> bool:
    def turn(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    return any(turn(p, q, a) * turn(p, q, b) < 0 and turn(a, b, p) * turn(a, b, q) < 0
               for a, b in itertools.pairwise(polygon))


def shown(streets, buildings, cams) -> set:
    found = set()
    for n, (*_, x, y) in enumerate(streets):
        for cx, cy, look, half in cams:
            far = math.hypot(x - cx, y - cy)
            if not 3 <= far <= REACH:
                continue
            off = abs((math.degrees(math.atan2(x - cx, y - cy)) - look + 180) % 360 - 180) if look is not None else 180
            if off <= half and not any(crosses((cx, cy), (x, y), b) for b in buildings):
                found.add(n)
                break
    return found


def main():
    lat, lon = float(sys.argv[1]), float(sys.argv[2])
    with open(sys.argv[3]) as f:
        streets, buildings = pieces(lat, lon, json.load(f)["elements"])
    with open(sys.argv[4]) as f:
        cams = cameras(lat, lon, json.load(f))
    there = shown(streets, buildings, cams.values())
    print(json.dumps({"street_sides": len(streets), "archive_shows": len(there), "buildings": len(buildings)}))
    for path in sys.argv[5:]:
        with open(path, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        ids = {i for r in rows for i in ITEM.findall(" ".join(v for v in r.values() if isinstance(v, str)))}
        got = shown(streets, buildings, [cams[i] for i in ids if i in cams])
        print(json.dumps({"index": path, "rows": len(rows), "pictures": len(ids & cams.keys()),
                          "shown_of_what_exists": round(len(got) / len(there), 3) if there else None,
                          "missed_sides": len(there - got), "rows_without_known_picture": sum(
                              not any(i in cams for i in ITEM.findall(" ".join(v for v in r.values() if isinstance(v, str))))
                              for r in rows)}))


if __name__ == "__main__":
    main()
