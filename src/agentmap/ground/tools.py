"""What agents can ask the ground area."""

from __future__ import annotations

import math
from collections import Counter

from pydantic import BaseModel, Field

from agentmap.core import AgentMapError, LatLon, Workspace, tool

READING = (
    "± is one sigma, 'a to b' a 95 % range. Kinds of evidence: measured by a laser survey; observed, recorded in a map; "
    "derived, such as floors times storey height; assumed, nobody knows, judged from ground area and satellite maps "
    "of the surroundings. Heights run from the lowest ground at the walls to the top of the roof without its highest "
    "5 %. Scene metres: x east, y north, z up, from the centre."
)


class SurveySummary(BaseModel):
    scene_id: str
    scene_file: str = Field(description="Full scene as JSON, relative to the workspace")
    buildings_geojson: str = Field(description="Outlines in degrees with height, error, evidence and name")
    plan_image: str
    oblique_image: str
    model_glb: str | None = Field(
        description="Terrain, buildings, streets, trees. Materials height_measured, height_recorded, "
        "height_guessed (see-through)"
    )
    walk_html: str | None = Field(
        default=None, description="With photos: a page to walk through it, opens in a browser without network"
    )
    model_placed: str = Field(description="Axes of the 3D file, or why there is none")
    terrain_grid: str | None
    surface_grid: str | None
    size_m: float
    center: list[float] = Field(description="[lat, lon] that `place` was taken to mean")
    here: list[str] = Field(description="The buildings at the place asked for, nearest first")
    counts: dict[str, int]
    building_heights: dict[str, int] = Field(description="Number of buildings by kind of evidence")
    heights_not_known_well_enough: int = Field(
        description="Buildings not to be built from their middle value"
    )
    median_height_error_m: float | None
    tallest: list[str]
    named: list[str]
    streets: list[str]
    gaps: list[str]
    licenses: list[str]
    share_alike: bool
    reading: str = READING


class Answer(BaseModel):
    at: list[float] = Field(description="[x, y] in the scene frame, metres")
    terrain_z: float | None = None
    surface_z: float | None = None
    building: dict | None = None
    street: dict | None = None
    trees_within_10m: list[dict] = Field(default_factory=list)
    distance_m: float | None = None
    height_difference_m: float | None = None
    heading: float | None = None


def _find(place: str) -> LatLon:
    from agentmap.street.api import locate

    return locate(place)[0]


def _height(b) -> str:
    from .heights import DOUBT, JUTS, SLOPE

    method = (b.height.method or "") if b.height else ""
    return "; ".join([_say(b.height), *(why for why in (DOUBT, JUTS, SLOPE) if why in method)])


def _say(q, digits: int = 1) -> str:
    if q is None:
        return "unknown"
    if q.range95:
        low, high = q.range95
        said = f"{low:.0f} to {high:.0f} {q.unit}, middle {q.value:.0f} ({q.evidence})"
    else:
        said = f"{q.value:.{digits}f} ± {q.error:.{digits}f} {q.unit} ({q.evidence})"
    return said + (", not known well enough to build from" if q.vague else "")


def _floors(b) -> str | None:
    if b.floors is None:
        return None
    said = f"{b.floors.value:.0f} ({b.floors.evidence})"
    # Halls and palaces do have storeys of 7 m and more, so the record stays and the doubt is spoken.
    if b.height and not b.height.vague and not 2.2 <= b.height.value / max(b.floors.value, 1) <= 7:
        said += f", hard to believe at a height of {b.height.value:.0f} m; count the rows of windows in a street picture"
    return said


def _tallest(s, ws, many: int = 5) -> list[str]:
    """The tallest buildings, each at its tallest part, and the highest laser point where that is higher still.

    A height leaves out the top 5 % of a roof, so a narrow tower on a wide church shows in the laser surface only.
    """
    import numpy as np
    import shapely

    from .build import raster
    from .local import shape_of

    top = {b.id: b for b in s.buildings if b.height and not b.part_of}
    whole = {b.id: b for b in s.buildings if not b.part_of}
    for b in s.buildings:
        if b.part_of in whole and b.height:
            best = top.get(b.part_of)
            if best is None or b.height.value > best.height.value:
                top[b.part_of] = b
    point: dict[str, float] = {}
    if s.surface and s.surface.native_step <= 2:
        z, r = raster(s, "surface", ws), s.surface
        axis = r.x0 + r.step * np.arange(z.shape[1]), r.y0 + r.step * np.arange(z.shape[0])
        for id in top:
            shape = shape_of(whole[id].polygons).buffer(-1)
            if shape.is_empty:
                continue
            x1, y1, x2, y2 = shape.bounds
            cut = slice(*np.searchsorted(axis[1], (y1, y2))), slice(*np.searchsorted(axis[0], (x1, x2)))
            if z[cut].size:
                x, y = np.meshgrid(axis[0][cut[1]], axis[1][cut[0]])
                on = z[cut][shapely.contains_xy(shape, x, y) & np.isfinite(z[cut])]
                if len(on) > 4:  # the fifth highest cell: a bird or a wire is one or two
                    point[id] = float(np.sort(on)[-5]) - (whole[id].ground_z or 0)
    said = []
    for id in sorted(top, key=lambda i: -max(top[i].height.value, point.get(i, 0)))[:many]:
        b, w = top[id], whole[id]
        text = f"{w.name or w.use or 'building'} [{id}]: {_say(b.height)}"
        if b is not w:
            text += f" at its tallest part [{b.id}]"
        if point.get(id, 0) > b.height.value + 2 * b.height.error:
            text += f"; its highest laser point stands at {point[id]:.0f} m"
        said.append(text)
    return said


def _page(s, glb: str, ws: Workspace, size_m: float, seconds: float) -> tuple[str | None, str]:
    """The page to walk through, or why there is none. It names coordinates, not what was typed: pages are passed on."""
    from agentmap import walk

    given = {"place": f"{s.center.lat:.5f},{s.center.lon:.5f}", "size_m": size_m, "photos": True}
    call = {"tool": "survey_place", "arguments": given, "seconds": round(seconds)}
    try:
        return walk.save(s, glb, ws, call=call), ""
    except AgentMapError as e:
        return None, f". No page to walk through: {e}"


@tool("survey_place", read_only=True, within_s=300)
def survey_place(place: str, size_m: float = 500, photos: bool = False) -> SurveySummary:
    """Heights of buildings, widths of streets, terrain and trees of a place in metres, and a 3D file (.glb) of it.

    `place` is an address or name, 'lat,lon', or the id of a street view; the square around it is size_m wide, 20 to
    2000. Returns errors and sources; writes JSON, GeoJSON, GLB, two pictures, height grids. 15 s to 2 minutes.
    photos=True (up to 500 m, 3 to 5 minutes in all) adds aerial photographs, where open, on roofs and ground, a page to
    walk through (.html) and, in French cities that survey their streets, photographs on the nearest street's fronts; elsewhere
    fronts mostly stay plain.
    """
    import time

    import shapely

    from . import blocks
    from .build import geojson, survey
    from .local import shape_of
    from .render import oblique, plan

    if photos and size_m > 500:
        raise AgentMapError(
            "photos=True works up to size_m=500: survey a smaller square, or leave photos out"
        )
    ws, began, page = Workspace(), time.monotonic(), None
    s = survey(_find(place), size_m, workspace=ws)
    share_alike = s.share_alike
    try:
        block_model, placed = blocks.save(s, ws), blocks.PLACED
    except AgentMapError as e:
        block_model, placed = None, f"no 3D file: {e}"
    if photos and block_model:
        from agentmap.core import picture
        from agentmap.forge.street import photographed

        picture.forget()  # photographs need over 1 GB by themselves
        try:
            p = photographed(s, ws)
            block_model, placed = p.model_glb, f"{blocks.PLACED}. {p.said()}"
            share_alike |= p.share_alike
        except AgentMapError as e:
            placed += f". Without photographs: {e}"
        else:
            page, why = _page(s, block_model, ws, size_m, time.monotonic() - began)
            placed += why
    known = [b for b in s.buildings if b.height]
    errors = sorted(b.height.error for b in known)
    streets = {}
    for r in s.roads:
        if r.name and r.width and (r.name not in streets or r.width.error < streets[r.name][0]):
            across = f", facades {_say(r.street_width)}" if r.street_width else ""
            streets[r.name] = (r.width.error, f"{r.name}: carriageway {_say(r.width)}{across}")
    centre = shapely.Point(0, 0)
    near = sorted(((shape_of(b.polygons).distance(centre), b) for b in s.buildings), key=lambda x: x[0])
    return SurveySummary(
        scene_id=s.id,
        scene_file=f"files/ground/{s.id}/scene.json",
        buildings_geojson=geojson(s, ws),
        plan_image=plan(s, ws),
        oblique_image=oblique(s, ws),
        model_glb=block_model,
        walk_html=page,
        model_placed=placed,
        terrain_grid=s.terrain.path if s.terrain else None,
        surface_grid=s.surface.path if s.surface else None,
        size_m=size_m,
        center=[round(s.center.lat, 6), round(s.center.lon, 6)],
        here=[f"{d:.0f} m: {b.name or b.use or 'building'} [{b.id}]: {_height(b)}" for d, b in near[:3]],
        counts={k: len(getattr(s, k)) for k in ("buildings", "roads", "trees", "things", "areas", "lines")},
        building_heights=dict(
            Counter(str(b.height.evidence) if b.height else "unknown" for b in s.buildings)
        ),
        heights_not_known_well_enough=sum(b.height is None or b.height.vague for b in s.buildings),
        median_height_error_m=errors[len(errors) // 2] if errors else None,
        tallest=_tallest(s, ws),
        named=[f"{b.name} [{b.id}]: {_height(b)}" for b in s.buildings if b.name][:20],
        streets=[text for _, text in list(streets.values())[:20]],
        gaps=[f"{g.what}: {g.why}" for g in s.gaps][:20],
        licenses=sorted({f"{x.id}: {x.attribution}" for x in s.licenses}),
        share_alike=share_alike,
    )


class NearStreet(BaseModel):
    name: str | None
    kind: str
    distance_m: float = Field(description="From the place to the centreline")
    length_m: float
    heading: float = Field(description="0 to 180 from north, at the point nearest to the place")
    line: list[tuple[float, float]] = Field(description="Centreline as (lat, lon)")


class NearBuilding(BaseModel):
    id: str
    name: str | None
    use: str | None
    distance_m: float = Field(description="To the nearest wall; 0 when the place is inside")
    height: str


class Around(BaseModel):
    at: tuple[float, float] = Field(description="(lat, lon)")
    buildings_total: int
    streets_total: int
    streets: list[NearStreet]
    buildings: list[NearBuilding]
    geojson: str = Field(description="Every outline and centreline in degrees, relative to the workspace")


@tool("map_around", read_only=True)
def map_around(place: str, radius_m: float = 200, limit: int = 12) -> Around:
    """Which streets and buildings are near a place, in seconds: lines, outlines, names and use, without measuring.

    Nearest first; all of them in a GeoJSON file. No shops. radius_m up to 1000.
    """
    import json

    import shapely

    from .local import shape_of
    from .locate import around

    center = _find(place)
    here = around(center, radius_m)
    at = shapely.Point(0, 0)
    streets, features = [], []
    for s in here.streets:
        line = shapely.LineString(s.line)
        spot = line.project(at)
        a, b = line.interpolate(max(0, spot - 5)), line.interpolate(min(line.length, spot + 5))
        streets.append(
            NearStreet(
                name=s.name,
                kind=s.kind,
                distance_m=round(line.distance(at), 1),
                length_m=round(line.length, 1),
                heading=round(math.degrees(math.atan2(b.x - a.x, b.y - a.y)) % 180, 1),
                line=[(round(y, 6), round(x, 6)) for y, x in s.points],
            )
        )
        shape = {"type": "LineString", "coordinates": [[round(x, 7), round(y, 7)] for y, x in s.points]}
        about = {"id": s.id, "street": s.name, "kind": s.kind}
        features.append({"type": "Feature", "properties": about, "geometry": shape})
    buildings = []
    for b in here.buildings:
        distance = round(shape_of(b.polygons).distance(at), 1)
        buildings.append(
            NearBuilding(id=b.id, name=b.name, use=b.use, distance_m=distance, height=_say(b.height))
        )
        ring = [[round(x, 7), round(y, 7)] for y, x in [*b.ring, b.ring[0]]]
        h = b.height
        about = {"id": b.id, "building": b.name, "use": b.use}
        about |= {"height_m": h.value if h else None, "height_error_m": h.error if h else None}
        features.append(
            {"type": "Feature", "properties": about, "geometry": {"type": "Polygon", "coordinates": [ring]}}
        )
    sources = [x.provenance.license.attribution for x in (*here.streets, *here.buildings)]
    credit = "; ".join(dict.fromkeys(x for x in sources if x))
    file = {"type": "FeatureCollection", "attribution": credit, "features": features}
    path = f"around_{center.lat:.5f}_{center.lon:.5f}_{radius_m:.0f}.geojson".replace("-", "m")
    return Around(
        at=(center.lat, center.lon),
        buildings_total=len(buildings),
        streets_total=len(streets),
        streets=sorted(streets, key=lambda s: s.distance_m + (0 if s.name else 15))[:limit],
        buildings=sorted(buildings, key=lambda b: b.distance_m)[:limit],
        geojson=Workspace().write("ground", path, json.dumps(file, ensure_ascii=False).encode()),
    )


class HeightInView(BaseModel):
    building_id: str
    name: str | None = None
    height_m: float
    error_m: float = Field(description="one standard deviation")
    range95_m: list[float]
    distance_m: float = Field(description="from the camera to the wall")
    map_says: str = Field(description="height by tags, floors or national data, without this picture")
    all_views: str | None = Field(default=None, description="all pictures of this building taken together")
    source: str
    license: str
    tested: str = "37 roofs in 7 French, Belgian and Dutch cities against airborne laser: 68 % within error_m, 97 % within range95_m"


@tool("height_from_view")
def height_from_view(view: str, top: list[float], foot: list[float]) -> HeightInView:
    """Height of one building from a street picture, from two pixels you point at.

    `view` is the id of a street picture. `top` is [x, y] of the roof edge against the sky, `foot` where the same
    wall meets the ground straight below, in pixels from the top left.
    """
    import math

    from PIL import Image

    from agentmap.core import View

    from .heights import weigh
    from .locate import around
    from .model import Quantity
    from .sighting import KIND, height_in_view

    ws = Workspace()
    v = next((x for x in reversed(ws.all("views", View)) if x.id == view), None)
    if v is None or not v.path:
        raise AgentMapError(f"no picture {view!r} in this workspace; look makes one")
    if len(top) != 2 or len(foot) != 2:
        raise AgentMapError("top and foot are two numbers each: [x, y]")
    if v.camera.position is None:
        raise AgentMapError(f"{view} does not say where it was taken")
    here = around(v.camera.position, 300)
    with Image.open(ws.path(v.path)) as image:
        q = height_in_view(v, tuple(top), tuple(foot), image.convert("RGB"), here)
    ws.put(KIND, q)
    b = here.building(q.id.split("/height/")[0])
    seen = [x for x in ws.all(KIND, Quantity) if x.id.startswith(f"{b.id}/height/")]
    a, z = (here.frame.to_local(p) for p in q.line)
    return HeightInView(
        building_id=b.id,
        name=b.name,
        height_m=q.value,
        error_m=q.error,
        range95_m=list(q.range95),
        distance_m=round(math.dist(a[:2], z[:2]), 1),
        map_says=_say(b.height),
        all_views=_say(weigh(b.id, seen)[0]) + f" from {len(seen)} pictures" if len(seen) > 1 else None,
        source=q.provenance.url or q.provenance.source,
        license=q.provenance.license.id,
    )


@tool("measure_place", read_only=True)
def measure_place(
    scene_id: str,
    at: list[float] | None = None,
    to: list[float] | None = None,
    building_id: str | None = None,
    geographic: bool = False,
) -> Answer:
    """What stands at a point of a surveyed scene, or how far it is to a second point.

    Works on a scene_id from survey_place. Give `at` as [x, y] in scene metres, or as [lat, lon] with
    geographic=true, or a building_id; `to` adds distance, climb and heading.
    """
    import numpy as np
    import shapely
    from shapely.geometry import LineString, Point

    from .build import load, raster
    from .local import shape_of, to_local

    ws = Workspace()
    s = load(scene_id, ws)

    def place(p) -> tuple[float, float]:
        if len(p) != 2:
            raise AgentMapError("a point is two numbers: [x, y], or [lat, lon] with geographic=true")
        if not geographic:
            return float(p[0]), float(p[1])
        x, y, _ = to_local(s.frame, p[1], p[0])
        return float(x), float(y)

    building = None
    if building_id:
        building = next((b for b in s.buildings if b.id == building_id), None)
        if building is None:
            raise AgentMapError(f"no building {building_id!r} in scene {scene_id}")
    if at is not None:
        x, y = place(at)
    elif building:
        c = shape_of(building.polygons).representative_point()
        x, y = c.x, c.y
    else:
        raise AgentMapError("give a point `at` or a building_id")
    if max(abs(x), abs(y)) > s.size_m[0] / 2 + 60:
        raise AgentMapError(f"[{x:.0f}, {y:.0f}] lies outside the scene, which spans {s.size_m[0]:.0f} m")
    here = Point(x, y)

    def height(which: str, px: float, py: float) -> float | None:
        r = getattr(s, which)
        if r is None:
            return None
        z = raster(s, which, ws)
        i, j = round((py - r.y0) / r.step), round((px - r.x0) / r.step)
        if not (0 <= i < z.shape[0] and 0 <= j < z.shape[1]) or not np.isfinite(z[i, j]):
            return None
        return round(float(z[i, j]), 2)

    out = Answer(
        at=[round(x, 2), round(y, 2)], terrain_z=height("terrain", x, y), surface_z=height("surface", x, y)
    )
    if building is None:
        inside = [b for b in s.buildings if shapely.intersects(shape_of(b.polygons), here)]
        # A part says more about its spot than the whole it belongs to.
        building = min(inside, key=lambda b: (b.part_of is None, shape_of(b.polygons).area), default=None)
    if building:
        b, shape = building, shape_of(building.polygons)
        box = shape.minimum_rotated_rectangle
        sides = sorted(
            LineString(e).length for e in zip(box.exterior.coords, box.exterior.coords[1:], strict=False)
        )
        out.building = {
            "id": b.id,
            "name": b.name,
            "use": b.use,
            "height": _say(b.height),
            "height_method": b.height.method if b.height else None,
            "claims": [f"{_say(c)}: {c.method} [{c.provenance.source}]" for c in b.height_claims],
            "conflicts": [f"{c.spread} m apart: {', '.join(c.claims)}" for c in b.conflicts],
            "floors": _floors(b),
            "roof": {
                "shape": b.roof.shape,
                "eaves": _say(b.roof.eaves),
                "pitch": _say(b.roof.pitch_deg, 0),
                "ridge_heading": b.roof.ridge_heading,
            },
            "ground_z": b.ground_z,
            "footprint_m2": round(shape.area, 1),
            "length_and_width_m": [round(sides[-1], 1), round(sides[0], 1)],
        }
    lines = [(LineString([p[:2] for p in r.line]).distance(here), r) for r in s.roads if len(r.line) > 1]
    if lines:
        d, r = min(lines, key=lambda v: v[0] + (0 if v[1].name else 5))
        near = min(r.sections, key=lambda c: math.dist(c.point, (x, y)), default=None)
        out.street = {
            "id": r.id,
            "name": r.name,
            "kind": r.kind,
            "distance_m": round(d, 1),
            "carriageway": _say(r.width, 2),
            "claims": [f"{_say(c, 2)}: {c.method} [{c.provenance.source}]" for c in r.width_claims],
            "facade_to_facade": _say(r.street_width, 2),
            "nearest_cross_section": near.model_dump(exclude_none=True) if near else None,
            "lanes": r.lanes,
            "surface": r.surface,
        }
    for t in s.trees:
        d = math.dist(t.position[:2], (x, y))
        if d <= 10:
            out.trees_within_10m.append(
                {
                    "distance_m": round(d, 1),
                    "species": t.species,
                    "height": _say(t.height),
                    "crown": _say(t.crown_diameter),
                }
            )
    if to is not None:
        x2, y2 = place(to)
        out.distance_m = round(math.hypot(x2 - x, y2 - y), 2)
        out.heading = round(math.degrees(math.atan2(x2 - x, y2 - y)) % 360, 1)
        z1, z2 = height("terrain", x, y), height("terrain", x2, y2)
        out.height_difference_m = None if z1 is None or z2 is None else round(z2 - z1, 2)
    return out
