"""Draw one more street for the walk by lot, so that nobody tunes the tools to the first one.

    uv run python proof/tasks/street/draw_street.py <drand round> [fronts]

Fixed before the draw: GeoNames places with at least 100,000 people, in the order of SHA-256(random number + id). The
first with at least 300 Panoramax pictures in a box of 1 km around its centre is taken. There, named OpenStreetMap
streets of 100 to 250 m in the same box, in the order of SHA-256(random number + name). The first with a 360 degree
picture within 8 m of every 10 m of its length is the street. Paris and Strasbourg are left out.

With `fronts` (rule in proof/score/fronts.md): a picture of any camera within 15 m is enough, there are at least five
buildings on each side with their middle within 25 m of the street, and Mulhouse is left out too.
"""

import hashlib
import io
import json
import math
import sys
import urllib.parse
import zipfile

from shapely.geometry import LineString, Point
from shapely.ops import linemerge

from agentmap.core import http
from agentmap.core.types import AgentMapError

number, fronts = int(sys.argv[1]), sys.argv[2:] == ["fronts"]
near = 15 if fronts else 8
out = {"Paris", "Strasbourg"} | ({"Mulhouse"} if fronts else set())
drawn = http.get_json(f"https://api.drand.sh/public/{number}")["randomness"]
frame = http.get("https://download.geonames.org/export/dump/cities15000.zip")
rows = [r.split("\t") for r in zipfile.ZipFile(io.BytesIO(frame)).read("cities15000.txt").decode().splitlines()]


def lot(what) -> str:
    return hashlib.sha256(f"{drawn}{what}".encode()).hexdigest()


def panoramax(lat, lon, dx, dy) -> list:
    box = f"{lon - dx:.6f},{lat - dy:.6f},{lon + dx:.6f},{lat + dy:.6f}"
    return http.get_json(f"https://api.panoramax.xyz/api/search?bbox={box}&limit=1000")["features"]


def overpass(query) -> list:
    """The same OpenStreetMap data from the first server that answers."""
    for host in ("overpass.private.coffee", "maps.mail.ru/osm/tools/overpass", "overpass-api.de"):
        base = f"https://{host}/api/interpreter?data="
        try:
            return http.get_json(base + urllib.parse.quote(query))["elements"]
        except AgentMapError as e:
            print(host, "did not answer:", str(e)[:120], file=sys.stderr)
    raise SystemExit("no OpenStreetMap server answered; run again, the lot stays the same")


def along(line, step=10):
    left = 0.0
    for (a, b), (c, d) in zip(line, line[1:], strict=False):
        length = math.hypot(c - a, d - b)
        while left < length:
            yield a + (c - a) * left / length, b + (d - b) * left / length
            left += step
        left -= length


def both_sides(lines, houses) -> bool:
    """At least five houses left and five right of the street, by the middle of their outline, once its pieces are joined."""
    whole = linemerge([LineString(line) for line in lines])
    for line in getattr(whole, "geoms", [whole]):
        count = {True: 0, False: 0}
        for house in houses:
            x, y = sum(p[0] for p in house) / len(house), sum(p[1] for p in house) / len(house)
            if line.distance(Point(x, y)) <= 25:
                at = line.project(Point(x, y))
                a, b = line.interpolate(max(0, at - 0.5)), line.interpolate(min(line.length, at + 0.5))
                count[(b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x) > 0] += 1
        if min(count.values()) >= 5:
            return True
    return False


cities = sorted((r for r in rows if int(r[14]) >= 100_000 and r[1] not in out), key=lambda r: lot(r[0]))
for tried, row in enumerate(cities, 1):
    lat, lon = float(row[4]), float(row[5])
    ky, kx = 111200, 111320 * math.cos(math.radians(lat))
    if len(panoramax(lat, lon, 500 / kx, 500 / ky)) < 300:
        continue
    box = f"{lat - 500 / ky:.6f},{lon - 500 / kx:.6f},{lat + 500 / ky:.6f},{lon + 500 / kx:.6f}"
    query = f"[out:json][timeout:60];way[highway~'^(residential|tertiary|secondary|living_street|unclassified)$'][name]({box});out geom;"
    ways = {}
    for way in overpass(query):
        ways.setdefault(way["tags"]["name"], []).append([((p["lon"] - lon) * kx, (p["lat"] - lat) * ky) for p in way["geometry"]])
    for name in sorted(ways, key=lot):
        points = [p for line in ways[name] for p in along(line)]
        if not 10 <= len(points) <= 25:
            continue
        x, y = [p[0] for p in points], [p[1] for p in points]
        middle = lat + (min(y) + max(y)) / 2 / ky, lon + (min(x) + max(x)) / 2 / kx
        found = panoramax(*middle, ((max(x) - min(x)) / 2 + 10) / kx, ((max(y) - min(y)) / 2 + 10) / ky)
        seen = [((f["geometry"]["coordinates"][0] - lon) * kx, (f["geometry"]["coordinates"][1] - lat) * ky) for f in found
                if fronts or f["properties"].get("pers:interior_orientation", {}).get("field_of_view") == 360]
        if all(any(math.dist(p, s) <= near for s in seen) for p in points):
            if fronts:
                found = overpass(f"[out:json][timeout:60];way[building](around:150,{middle[0]:.6f},{middle[1]:.6f});out geom;")
                houses = [[((p["lon"] - lon) * kx, (p["lat"] - lat) * ky) for p in w["geometry"]] for w in found]
                if not both_sides(ways[name], houses):
                    continue
            print(json.dumps({"drand_round": number, "randomness": drawn, "city": row[1], "country": row[8], "cities_tried": tried,
                              "street": name, "length_m": len(points) * 10, "lat": round(middle[0], 6),
                              "lon": round(middle[1], 6)}, indent=1, ensure_ascii=False))
            sys.exit()
sys.exit("no street fits")
