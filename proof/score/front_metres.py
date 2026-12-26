"""How many metres of house front within a circle the delivered pictures really show.

    python proof/score/front_metres.py <lat> <lon> <OpenStreetMap elements.json> <pictures.json> ...

pictures: [{"lat", "lon", "direction", "left", "right"}], degrees; left and right reach from the direction to the picture's edges.
A front is every outer wall that borders the open street space around the centre; closed courtyards and spaces cut off by
buildings don't count. Walls are judged in pieces of about 5 m. A piece is shown if a camera 3 to `reach` m away has it inside its
width, at most `slant` degrees off square, with no mapped building between. Whether a tree, a van or scaffolding hides it
has to be seen in the picture.
"""

import json
import math
import sys
from itertools import pairwise

from PIL import Image, ImageDraw
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points, polygonize, unary_union
from shapely.strtree import STRtree

RADIUS, NOT_WALLS = 250, {"roof", "kiosk", "canopy", "carport"}


class Place:
    def __init__(self, lat, lon, elements, start=None):
        """`start` (lat, lon): a point in the street space, if the centre itself lies in a building."""
        self.lat, self.lon, found = lat, lon, []
        for e in elements:
            kind = e.get("tags", {}).get("building")
            if not kind or kind in NOT_WALLS or str(e["tags"].get("layer", "0")).startswith("-"):
                continue
            if e["type"] == "way" and len(e["geometry"]) > 3:
                found.append(Polygon([self.xy(p["lat"], p["lon"]) for p in e["geometry"]]).buffer(0))
            elif e["type"] == "relation":
                rings = [LineString([self.xy(p["lat"], p["lon"]) for p in m["geometry"]])
                         for m in e["members"] if m["role"] == "outer" and "geometry" in m]
                found += [p.buffer(0) for p in polygonize(unary_union(rings))]
        self.all = unary_union(found)
        self.solid = [Polygon(p.exterior) for p in getattr(self.all, "geoms", [self.all])]
        self.tree = STRtree(self.solid)
        self.pieces = self._pieces(self.xy(*start) if start else (0.0, 0.0))
        self.metres = sum(p[4] for p in self.pieces)

    def xy(self, lat, lon):
        return (lon - self.lon) * 111320 * math.cos(math.radians(self.lat)), (lat - self.lat) * 111200

    def _pieces(self, start):
        size = 2 * RADIUS + 20
        plan = Image.new("L", (size, size), 0)
        pen, at = ImageDraw.Draw(plan), lambda x, y: (round(x + size / 2), round(y + size / 2))
        for p in self.solid:
            pen.polygon([at(*c) for c in p.exterior.coords], fill=1)
        pen.ellipse([at(-RADIUS - 2, -RADIUS - 2), at(RADIUS + 2, RADIUS + 2)], outline=1)
        if plan.getpixel(at(*start)):
            raise ValueError("the starting point lies in a building; name one in the street")
        ImageDraw.floodfill(plan, at(*start), 2)
        out = []
        for p in self.solid:
            way = 1 if p.exterior.is_ccw else -1
            for (ax, ay), (bx, by) in pairwise(p.exterior.coords):
                length = math.dist((ax, ay), (bx, by))
                if length < 1:
                    continue
                n, nx, ny = max(1, round(length / 5)), way * (by - ay) / length, way * (ax - bx) / length
                for i in range(n):
                    x, y = ax + (bx - ax) * (i + 0.5) / n, ay + (by - ay) * (i + 0.5) / n
                    if math.hypot(x, y) <= RADIUS and plan.getpixel(at(x + nx * 2.5, y + ny * 2.5)) == 2:
                        out.append((x + nx * 0.3, y + ny * 0.3, nx, ny, length / n))
        return out

    def _camera(self, p):
        """In metres. A position up to 6 m inside a wall is an error of the map or of GPS and moves out."""
        here = Point(self.xy(p["lat"], p["lon"]))
        if self.all.contains(here):
            wall = nearest_points(self.all.boundary, here)[0]
            far = here.distance(wall)
            if 0 < far <= 6:
                k = (far + 0.5) / far
                here = Point(here.x + (wall.x - here.x) * k, here.y + (wall.y - here.y) * k)
        return here.x, here.y, p["direction"], p["left"], p["right"]

    def shown(self, pictures, slant=60, reach=60) -> set[int]:
        cameras, found = [self._camera(p) for p in pictures], set()
        for i, (x, y, nx, ny, _) in enumerate(self.pieces):
            for cx, cy, look, left, right in cameras:
                dx, dy = cx - x, cy - y
                far = math.hypot(dx, dy)
                if not 3 <= far <= reach or (dx * nx + dy * ny) / far < math.cos(math.radians(slant)):
                    continue
                off = (math.degrees(math.atan2(-dx, -dy)) - look + 180) % 360 - 180
                line = LineString([(x, y), (cx, cy)])
                if -left <= off <= right and not any(self.solid[b].intersection(line).length > 0.01 for b in self.tree.query(line)):
                    found.add(i)
                    break
        return found

    def share(self, found) -> float:
        return sum(self.pieces[i][4] for i in found) / self.metres


def main():
    lat, lon = float(sys.argv[1]), float(sys.argv[2])
    with open(sys.argv[3], encoding="utf-8") as f:
        elements = json.load(f)["elements"]
    place = Place(lat, lon, elements)
    print(json.dumps({"front_metres": round(place.metres)}))
    for path in sys.argv[4:]:
        with open(path, encoding="utf-8") as f:
            pictures = json.load(f)
        print(json.dumps({"pictures": path, "count": len(pictures)} | {
            f"at most {s} degrees, {r} m": round(place.share(place.shown(pictures, s, r)), 3)
            for s, r in ((60, 60), (75, 60), (60, 40), (60, 100))}))


if __name__ == "__main__":
    main()
