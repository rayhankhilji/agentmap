"""One call from a point on Earth to a measured scene."""

from __future__ import annotations

import importlib
import io
import json
import math
import pkgutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any

import numpy as np

from agentmap.core import AgentMapError, Evidence, Frame, Gap, LatLon, License, Provenance, Workspace

from . import heights, streets
from .grid import Bounds, Survey
from .licenses import ETALAB_IGN, ODBL_OSM, ODBL_PARIS, merged, now, rule
from .local import localise, rings, to_local, to_world, transformer
from .model import (
    Area,
    Building,
    Line,
    Quantity,
    Raster,
    Road,
    Roof,
    Scene,
    Thing,
    Tree,
)

MAX_SIZE = 2000.0
MARGIN = 60.0  # rasters reach this far beyond the box, for buildings that cross its edge
PATHS = {"footway", "path", "steps", "cycleway", "pedestrian", "track", "bridleway", "corridor"}
THINGS = {
    ("highway", "street_lamp"): "lamp",
    ("highway", "traffic_signals"): "traffic_signals",
    ("highway", "bus_stop"): "bus_stop",
    ("highway", "crossing"): "crossing",
    ("amenity", "bench"): "bench",
    ("amenity", "waste_basket"): "waste_basket",
    ("amenity", "fountain"): "fountain",
    ("amenity", "drinking_water"): "drinking_water",
    ("amenity", "bicycle_parking"): "bicycle_parking",
    ("amenity", "post_box"): "post_box",
    ("amenity", "telephone"): "telephone",
    ("amenity", "clock"): "clock",
    ("barrier", "bollard"): "bollard",
    ("barrier", "gate"): "gate",
    ("emergency", "fire_hydrant"): "fire_hydrant",
    ("man_made", "flagpole"): "flagpole",
    ("man_made", "mast"): "mast",
    ("historic", "monument"): "monument",
    ("historic", "memorial"): "memorial",
    ("tourism", "artwork"): "artwork",
}
LANDMARKS = {
    "castle",
    "fort",
    "tower",
    "ruins",
    "citywalls",
    "city_gate",
    "monument",
    "water_tower",
    "lighthouse",
    "minaret",
}
LINES = {"wall", "fence", "hedge", "retaining_wall", "city_wall", "guard_rail", "kerb"}


def surface_sources() -> list:
    """Every `SOURCE` in ground/surfaces, best first."""
    from . import surfaces

    found = []
    for m in pkgutil.iter_modules(surfaces.__path__):
        source = getattr(importlib.import_module(f"{surfaces.__name__}.{m.name}"), "SOURCE", None)
        if source is not None:
            found.append(source)
    return sorted(found, key=lambda s: s.rank)


def survey(
    center: LatLon,
    size_m: float = 500,
    *,
    workspace: Workspace | None = None,
    laser: bool = True,
    quick: bool = False,
) -> Scene:
    """Everything known about a square of ground: buildings, streets, terrain, trees, each value with its error.

    Writes the scene and its height grids into the workspace. A source that fails or does not cover the place
    becomes a `Gap`; only a place without any building or road data raises. `laser=False` ignores laser surveys,
    which shows what the answer is worth elsewhere. `quick=True` is for a first look: outlines with recorded or
    assumed heights and coarse terrain in a few seconds, without laser surveys, streets, trees and areas.
    """
    if not 20 <= size_m <= MAX_SIZE:
        raise AgentMapError(f"size_m must be between 20 and {MAX_SIZE:.0f} m, got {size_m:g}")
    return _Builder(center, size_m, workspace or Workspace(), laser and not quick, quick).run()


def load(id: str, workspace: Workspace | None = None) -> Scene:
    ws = workspace or Workspace()
    path = ws.path(f"files/ground/{id}/scene.json")
    if not path.exists():
        raise AgentMapError(f"no scene {id!r} in {ws.root}")
    return Scene.model_validate_json(path.read_text(encoding="utf-8"))


def geojson(scene: Scene, workspace: Workspace | None = None) -> str:
    """Buildings as GeoJSON in degrees, for map software. Returns the path relative to the workspace."""
    features = []
    for b in scene.buildings:
        polygons = [
            [
                np.round(np.column_stack(to_world(scene.frame, *np.array(ring, float)[:, :2].T)), 7).tolist()
                for ring in (_closed(p.outer), *map(_closed, p.holes))
            ]
            for p in b.polygons
        ]
        h = b.height
        about = {
            "id": b.id,
            "name": b.name,
            "use": b.use,
            "part_of": b.part_of,
            "outline_source": b.provenance.source,
            "floors": b.floors.value if b.floors else None,
            "base_m": b.base,
            "height_m": h.value if h else None,
            "height_error_m": h.error if h else None,
            "height_range95_m": h.range95 if h else None,
            "height_evidence": h.evidence if h else None,
            "height_known_well_enough": bool(h and not h.vague),
        }
        shape = {"type": "MultiPolygon", "coordinates": polygons}
        features.append({"type": "Feature", "id": b.id, "properties": about, "geometry": shape})
    credit = "; ".join(dict.fromkeys(x.attribution for x in scene.licenses if x.attribution))
    out = {"type": "FeatureCollection", "attribution": credit, "features": features}
    path = f"{scene.id}/buildings.geojson"
    return (workspace or Workspace()).write("ground", path, json.dumps(out, ensure_ascii=False).encode())


def _closed(ring) -> list:
    return [*ring, ring[0]] if list(ring[0]) != list(ring[-1]) else list(ring)


def raster(scene: Scene, which: str = "surface", workspace: Workspace | None = None) -> np.ndarray:
    """The array behind `scene.terrain` or `scene.surface`."""
    r = getattr(scene, which)
    if r is None:
        raise AgentMapError(f"scene {scene.id} has no {which} grid")
    return np.load((workspace or Workspace()).path(r.path))


def _error(e: Exception) -> str:
    return str(e) or type(e).__name__


# What a quick survey reads: every source of outlines and recorded heights that answers in a few seconds.
QUICK = ("building", "building_part", "bdtopo_batiment", "surveys")


class _Builder:
    def __init__(self, center: LatLon, size: float, ws: Workspace, use_laser: bool, quick: bool = False):
        from shapely.geometry import box

        self.center, self.size, self.ws, self.use_laser, self.quick = center, size, ws, use_laser, quick
        self.doubted: dict[
            str, tuple[str, float]
        ] = {}  # why a laser height may not be this house's, and its error
        self.flat = Frame(origin=LatLon(lat=center.lat, lon=center.lon))  # horizontal work only
        h = size / 2
        self.box = box(-h, -h, h, h)
        self.where = self._bounds(h)
        self.wide = self._bounds(h + MARGIN)
        tail = "_quick" if quick else "" if use_laser else "_nolaser"
        self.id = f"g_{center.lat:.5f}_{center.lon:.5f}_{size:.0f}{tail}".replace("-", "m")
        self.gaps: list[Gap] = []

    def _bounds(self, h: float) -> Bounds:
        lon, lat = to_world(self.flat, np.array([-h, h, -h, h]), np.array([-h, -h, h, h]))
        return Bounds(float(lat.min()), float(lon.min()), float(lat.max()), float(lon.max()))

    def gap(self, what: str, why: str, tried: list[str] | None = None) -> None:
        self.gaps.append(Gap(what=what, why=why, where=self.center, tried=tried or []))

    # ---- collecting -------------------------------------------------------------------------------------

    def run(self) -> Scene:
        self._collect()
        self._level()
        buildings = self._buildings()
        roads = [] if self.quick else self._roads(buildings)
        trees = [] if self.quick else self._trees(buildings)
        scene = Scene(
            id=self.id,
            frame=self.frame,
            center=self.center,
            size_m=(self.size, self.size),
            geoid_height=round(self.geoid, 3) if self.geoid is not None else None,
            buildings=buildings,
            roads=roads,
            trees=trees,
            things=[] if self.quick else self._things(),
            areas=[] if self.quick else self._areas(),
            lines=[] if self.quick else self._lines(),
            terrain=self.terrain_raster,
            surface=self.surface_raster,
        )
        self.got = self.terrain = self.surface = None  # the scene as text needs the room
        scene.gaps = self.gaps
        scene.licenses = _licenses(scene)
        self.ws.write("ground", f"{self.id}/scene.json", scene.model_dump_json().encode())
        return scene

    def _collect(self) -> None:
        from .sources import bdtopo, osm, overture, paris, plateau

        jobs: dict[str, Any] = {k: lambda k=k: overture.read(k, self.where) for k in overture.THEMES}
        jobs["osm"] = lambda: osm.read(self.where)
        if bdtopo.BOUNDS.contains(self.where):
            jobs["bdtopo_batiment"] = lambda: bdtopo.read("batiment", self.where)
            jobs["bdtopo_troncon_de_route"] = lambda: bdtopo.read("troncon_de_route", self.where)
        if paris.BOUNDS.contains(self.where):
            jobs |= {f"paris_{k}": lambda k=k: paris.read(k, self.where) for k in paris.DATASETS}
        if plateau.BOUNDS.contains(self.where):
            jobs["plateau"] = lambda: plateau.read(self.where)
        jobs["surveys"] = self._surveys
        if self.quick:
            jobs = {k: f for k, f in jobs.items() if k in QUICK}
            self.gap(
                "streets, trees, areas and laser heights", "left out of a quick survey; a full one has them"
            )
        got: dict[str, Any] = {}
        failed: dict[str, str] = {}
        with ThreadPoolExecutor(8) as pool:
            futures = {k: pool.submit(f) for k, f in jobs.items()}
            for k, f in futures.items():
                try:
                    got[k] = f.result()
                except AgentMapError as e:
                    failed[k] = _error(e)
        for k, why in failed.items():
            self.gap(f"source {k}", why, [k])
        if "building" in failed and "osm" in failed:
            raise AgentMapError(
                f"neither Overture nor OpenStreetMap could be read: {failed['building']}; {failed['osm']}"
            )
        self.got = got
        self.failed = failed

    def _surveys(self) -> dict[str, Survey]:
        out: dict[str, Survey] = {}
        for source in surface_sources():
            if not source.bounds.contains(self.wide) or (source.rank < 1000 and "laser" in out):
                continue
            if source.rank < 1000 and not self.use_laser:
                continue
            try:
                s = source.fetch(self.wide)
            except AgentMapError as e:
                self.gap(f"survey {source.id}", _error(e), [source.id])
                continue
            if s is not None:
                out["laser" if s.dsm_is_laser else "global"] = s
        return out

    # ---- heights of the ground and of everything on it --------------------------------------------------

    def _level(self) -> None:
        """Choose the vertical zero and put the surveys on the scene grid."""
        from . import geoid

        surveys = self.got.pop("surveys", {})
        self.survey = surveys.get("laser") or surveys.get("global")
        self.terrain_raster = self.surface_raster = None
        self.z0, self.geoid = 0.0, None
        if self.survey is None:
            self.gap("terrain", "no elevation source answered for this place")
            self.frame, self.terrain, self.surface = self.flat, None, None
            return
        s = self.survey
        try:
            self.geoid, _ = geoid.undulation(s.vertical, self.center.lat, self.center.lon)
        except AgentMapError as e:
            self.gap("ellipsoidal altitude", f"{_error(e)}; altitudes are above sea level instead")
        reach = self.size / 2 + MARGIN
        step = 0.5 if s.dsm_is_laser and self.size <= 1000 else 1.0 if s.dsm_is_laser else 5.0
        n = int(round(2 * reach / step))
        self.step, self.x0 = step, -reach + step / 2
        axis = self.x0 + step * np.arange(n)
        self.gx, self.gy = np.meshgrid(axis, axis, copy=False)  # views: a 2 km scene has 4.5 million cells
        self.terrain = self._resample(s.dtm, order=1) if s.dtm else None
        self.surface = self._resample(s.dsm, order=0 if s.dsm_is_laser else 1) if s.dsm else None
        self.survey = replace(
            s, dsm=None, dtm=None
        )  # on the scene grid now; the originals are as large again
        if self.terrain is not None:
            middle = np.hypot(self.gx, self.gy) < 5
            self.z0 = (
                float(np.nanmedian(self.terrain[middle])) if np.isfinite(self.terrain[middle]).any() else 0.0
            )
        self.frame = Frame(
            origin=LatLon(
                lat=self.center.lat, lon=self.center.lon, alt=round(self.z0 + (self.geoid or 0.0), 3)
            )
        )
        if s.dsm_is_laser:
            self._calm_water()
        for kind in ("terrain", "surface"):
            z = getattr(self, kind)
            if z is None:
                continue
            # Ellipsoid curvature drops the ground below the tangent plane by up to 20 cm at 1.5 km.
            z = (z - self.z0 - (self.gx**2 + self.gy**2) / (2 * 6371000.0)).astype(np.float32)
            setattr(self, kind, z)
            buffer = io.BytesIO()
            np.save(buffer, z)
            path = self.ws.write("ground", f"{self.id}/{kind}.npy", buffer.getvalue())
            setattr(
                self,
                f"{kind}_raster",
                Raster(
                    kind=kind,
                    path=path,
                    x0=self.x0,
                    y0=self.x0,
                    step=step,
                    shape=z.shape,
                    error=s.error,
                    native_step=s.native_step,
                    provenance=s.provenance,
                ),
            )
        if not s.dsm_is_laser:
            found = "no open laser survey found here" if self.use_laser else "laser surveys were not asked"
            self.gap(
                "laser survey",
                f"{found}; terrain is a 30 m radar model with streets and roofs mixed",
                [x.id for x in surface_sources() if x.rank < 1000],
            )

    def _calm_water(self) -> None:
        """Water swallows laser pulses, and the survey fills the hole with random slopes. Make it level.

        Bridges stay in the surface model. Boats go.
        """
        import shapely
        from rasterio.features import rasterize
        from rasterio.transform import Affine

        if self.terrain is None or self.surface is None:
            return
        t = Affine(self.step, 0, self.x0 - self.step / 2, 0, self.step, self.x0 - self.step / 2)
        reach = shapely.box(self.x0, self.x0, -self.x0, -self.x0)
        rows = self.got.get("water") or []
        water = [localise(self.flat, r["geometry"]) for r in rows if "Polygon" in r["geometry"].geom_type]
        water = [g for w in water if (g := shapely.make_valid(w).intersection(reach)).area > 400]
        if not water:
            return
        over = self.bridges()
        crossing = np.zeros(self.terrain.shape, bool)
        if over:
            crossing = rasterize([(g, 1) for g in over], crossing.shape, transform=t).astype(bool)
        for w in water:
            wet = rasterize([(w, 1)], self.terrain.shape, transform=t).astype(bool)
            level = np.nanpercentile(self.terrain[wet], 20) if wet.any() else np.nan
            if not np.isfinite(level):
                continue
            # A mapped shore is a metre or two off; a quay wall standing in the water polygon is not water.
            wet &= self.terrain < level + 1.5
            self.terrain[wet] = level
            self.surface[wet & ~crossing] = level

    def bridges(self) -> list:
        over = [
            localise(self.flat, r["geometry"]).buffer((r["width"] or 8) / 2 + 3)
            for r in self._road_rows()
            if r["level"] > 0
        ]
        return over + [
            localise(self.flat, r["geometry"])
            for r in self.got.get("infrastructure") or []
            if r.get("subtype") == "bridge" and "Polygon" in r["geometry"].geom_type
        ]

    def _resample(self, grid, order: int) -> np.ndarray:
        lon, lat = to_world(self.flat, self.gx.ravel(), self.gy.ravel())
        x, y = (lon, lat) if grid.epsg == 4326 else transformer(4326, grid.epsg).transform(lon, lat)
        return grid.sample(x, y, order=order).reshape(self.gx.shape).astype(np.float32)

    def _sample(self, xy, which: str = "terrain") -> np.ndarray:
        """Bilinear grid values at [n, 2] scene points; NaN outside, zeros when there is no grid."""
        from scipy.ndimage import map_coordinates

        xy = np.asarray(xy, float).reshape(-1, 2)
        z = getattr(self, which)
        if z is None:
            return np.zeros(len(xy))
        at = (xy[:, ::-1].T - self.x0) / self.step
        return map_coordinates(z, at, order=1, mode="constant", cval=np.nan)

    def _drape(self, coords) -> list[list[float]]:
        xy = np.asarray(coords, float)[:, :2]
        z = np.nan_to_num(self._sample(xy))
        return np.round(np.column_stack([xy, z]), 3).tolist()

    @property
    def laser(self) -> bool:
        return self.survey is not None and self.survey.dsm_is_laser and self.surface is not None

    # ---- buildings --------------------------------------------------------------------------------------

    def _buildings(self) -> list[Building]:
        import shapely

        out: list[Building] = []
        shapes = []
        rows = [("building", r) for r in self.got.get("building", [])]
        rows += [("building_part", r) for r in self.got.get("building_part", [])]
        if not rows:
            rows = [("osm", r) for r in self._osm_buildings()]
        else:
            rows = self._landmarks(rows)
        for kind, r in rows:
            shape = shapely.make_valid(localise(self.flat, r["geometry"]))
            if not shape.intersects(self.box) or shape.area < 2 or r.get("is_underground"):
                continue
            out.append(self._building(kind, r, shape))
            shapes.append(shape)
        self.shapes = shapes
        self.outline_tree = shapely.STRtree(shapes)
        if not out:
            self.gap("buildings", "no source has building outlines here")
            return out
        extra = self._extra_claims(shapes)
        self.seen_from_above = self._uncovered(out, shapes)
        for b, shape, claims in zip(out, shapes, extra, strict=True):
            self._measure(b, shape, claims)
        self._sample_neighbours(out, shapes)
        self._sightings(out)
        self._anywhere(out, shapes)
        seen_only = sum(b.provenance.source in DETECTED for b in out)
        if seen_only:
            self.gap(
                "outlines",
                f"{seen_only} of {len(out)} outlines were found by image recognition and by no mapper; such a one "
                "may be several houses, a roofed yard or nothing. outline_source in buildings.geojson tells which",
            )
        unknown = sum(b.height is None for b in out)
        guessed = sum(b.height is not None and b.height.evidence == Evidence.ASSUMED for b in out)
        if unknown + guessed:
            self.gap(
                "building heights",
                f"{unknown + guessed} of {len(out)} buildings have no recorded or measured height: "
                f"{unknown} are unknown, {guessed} carry an assumed value; its range95 is what counts. "
                "height_from_view reads a height off a street photo",
            )
        return out

    def _landmarks(self, rows: list[tuple[str, dict]]) -> list[tuple[str, dict]]:
        """Adds forts, towers and ruins that the map holds as monuments and not as buildings, so Overture drops them.

        A castle's outline often means its whole grounds, so one that holds mapped buildings is left out. An
        outline found by image recognition inside the monument is that monument, seen worse.
        """
        import shapely

        found = [r for r in self._osm_buildings(landmarks=True) if self._area_m2(r["geometry"]) <= 10_000]
        for r in sorted(found, key=lambda r: -r["geometry"].area):
            shape, guesses = shapely.make_valid(r["geometry"]), []
            whole = shapely.union_all(
                [shapely.Polygon(g.exterior) for g in shapely.get_parts(shape) if g.geom_type == "Polygon"]
            )
            for i, (_, other) in enumerate(rows):
                if not other["geometry"].intersects(shape):
                    continue
                theirs = shapely.make_valid(other["geometry"])
                shared = theirs.intersection(shape).area
                if not any(s["dataset"] == "OpenStreetMap" for s in other.get("sources") or []):
                    if theirs.intersection(whole).area > 0.4 * theirs.area:
                        guesses.append(i)
                elif shared > 0.1 * shape.area:
                    break
            else:
                rows = [v for i, v in enumerate(rows) if i not in guesses] + [("osm", r)]
        return rows

    def _area_m2(self, geometry) -> float:
        return localise(self.flat, geometry).area

    def _osm_buildings(self, landmarks: bool = False) -> list[dict]:
        from .sources import osm

        rows = []
        for e in self.got.get("osm", []):
            t = e["tags"]
            is_building = "building" in t or "building:part" in t
            is_landmark = t.get("historic") in LANDMARKS or t.get("man_made") in LANDMARKS
            if e["type"] == "node" or (not is_landmark or is_building if landmarks else not is_building):
                continue
            g = osm.geometry(e)
            if g is None or "Polygon" not in g.geom_type:
                continue
            rows.append(
                {
                    "id": f"osm:{e['type'][0]}{e['id']}",
                    "geometry": g,
                    "height": _number(t.get("height")),
                    "min_height": _number(t.get("min_height")),
                    "num_floors": _number(t.get("building:levels")),
                    "roof_shape": t.get("roof:shape"),
                    "class": t.get("building") or t.get("historic") or t.get("man_made"),
                    "names": {"primary": t.get("name")},
                    "sources": [
                        {"property": "", "dataset": "OpenStreetMap", "record_id": f"{e['type'][0]}{e['id']}"}
                    ],
                }
            )
        return rows

    def _building(self, kind: str, r: dict, shape) -> Building:
        source = overture_provenance(r)
        names = r.get("names") or {}
        b = Building(
            id=r["id"],
            polygons=rings(shape),
            base=r.get("min_height") or 0.0,
            name=names.get("primary"),
            names=dict(names.get("common") or []),
            use=r.get("class") or r.get("subtype"),
            facade_material=r.get("facade_material"),
            facade_color=r.get("facade_color"),
            part_of=r.get("building_id") if kind == "building_part" else None,
            has_parts=bool(r.get("has_parts")),
            provenance=source,
            roof=Roof(
                shape=r.get("roof_shape"),
                material=r.get("roof_material"),
                color=r.get("roof_color"),
                provenance=source if r.get("roof_shape") else None,
            ),
        )
        if r.get("num_floors"):
            b.floors = Quantity(
                id=f"{b.id}/floors",
                what="floors above ground",
                value=r["num_floors"],
                unit="floors",
                error=0.5,
                evidence=Evidence.OBSERVED,
                provenance=source,
                method="recorded in the map",
            )
            b.height_claims.append(heights.from_floors(b.id, r["num_floors"], source, b.use))
        if r.get("height"):
            b.height_claims.append(heights.from_record(b.id, r["height"], overture_provenance(r, "height")))
        return b

    def _extra_claims(self, shapes) -> list[dict]:
        """National databases matched to our outlines by overlap."""
        import shapely

        out: list[dict] = [{} for _ in shapes]
        for name in ("bdtopo_batiment", "plateau"):
            rows = self.got.get(name) or []
            if not rows:
                continue
            theirs = [shapely.make_valid(localise(self.flat, r["geometry"])) for r in rows]
            tree = shapely.STRtree(theirs)
            for i, shape in enumerate(shapes):
                best, covered = None, 0.0
                for j in tree.query(shape, predicate="intersects"):
                    a = shape.intersection(theirs[j]).area
                    if a > covered:
                        best, covered = int(j), a
                if best is not None and covered > 0.5 * shape.area:
                    # The share of their outline that ours covers says whether both mean the same building.
                    out[i][name] = rows[best] | {"mutual": covered / theirs[best].area}
        return out

    def _plateau(self, b: Building, r: dict) -> None:
        from .sources import plateau

        year = r["year"] if (r["year"] or 0) > 1990 else None
        p = Provenance(
            source="plateau", source_id=r["id"], url=r["url"], license=plateau.LICENSE, retrieved_at=now()
        )
        h = r["top"] or r["height"]
        if h and r["mutual"] > 0.5:
            what = "95th percentile of the modelled roof planes" if r["top"] else "surveyed height"
            b.height_claims.append(
                Quantity(
                    id=f"{b.id}/height/plateau",
                    what="height",
                    value=round(h, 2),
                    error=round(max(1.5, 0.03 * h) if r["top"] else math.hypot(1.5, 0.08 * h), 2),
                    evidence=Evidence.MEASURED,
                    provenance=p,
                    method=f"{what} in the national 3D city model" + (f", survey of {year}" if year else ""),
                )
            )
        if b.floors is None and r["floors"] and r["mutual"] > 0.5:
            b.floors = Quantity(
                id=f"{b.id}/floors",
                what="floors above ground",
                value=r["floors"],
                unit="floors",
                error=0.5,
                evidence=Evidence.OBSERVED,
                provenance=p,
                method="city planning survey, through the national 3D city model",
            )
            b.height_claims.append(heights.from_floors(b.id, r["floors"], p, b.use))

    def _uncovered(self, buildings: list[Building], shapes) -> dict[str, Any]:
        """What a laser sees of each building part on which, by the map, a taller part stands.

        A cathedral is mapped as slabs stacked on each other. From above only the top one is seen, so without this
        the platform under a tower would be as high as the tower.
        """
        import shapely

        tops = [
            max((c.value for c in b.height_claims), default=None) if b.part_of else None for b in buildings
        ]
        out = {}
        for i, (b, top) in enumerate(zip(buildings, tops, strict=True)):
            if top is None:
                continue
            above = [
                shapes[j]
                for j in self.outline_tree.query(shapes[i], predicate="intersects")
                if tops[j] is not None and tops[j] > top + 1
            ]
            if above:
                left = shapes[i].difference(shapely.union_all(above).buffer(1.0))
                out[b.id] = left if left.area > max(10, 0.1 * shapes[i].area) else None
        return out

    def _measure(self, b: Building, shape, extra: dict) -> None:
        ground = self._ground(shape)
        if ground is not None:
            b.ground_z = round(ground, 2)
            if self.lower > 1:
                self.doubted[b.id] = heights.SLOPE, self.lower / 2

        # The national record is about the whole building: it says nothing on a part that has a height of its own.
        r = None if b.part_of and b.height_claims else extra.get("bdtopo_batiment")
        if r and r.get("hauteur"):
            p = Provenance(source="ign-bdtopo", source_id=r["cleabs"], license=ETALAB_IGN, retrieved_at=now())
            s = r.get("precision_altimetrique") or 2.5
            b.roof.eaves = Quantity(
                id=f"{b.id}/eaves/ign-bdtopo",
                what="eaves",
                value=r["hauteur"],
                error=round(s, 2),
                evidence=Evidence.OBSERVED,
                provenance=p,
                method="gutter height in BD TOPO",
            )
            b.height_claims.append(heights.from_record(b.id, r["hauteur"], p, "BD TOPO gutter height"))
            if b.floors is None and r.get("nombre_d_etages"):
                b.floors = Quantity(
                    id=f"{b.id}/floors",
                    what="floors above ground",
                    value=r["nombre_d_etages"],
                    unit="floors",
                    error=1.0,
                    evidence=Evidence.OBSERVED,
                    provenance=p,
                    method="tax register, through BD TOPO",
                )
                b.height_claims.append(heights.from_floors(b.id, r["nombre_d_etages"], p, b.use))
        if extra.get("plateau"):
            self._plateau(b, extra["plateau"])
        shape = self.seen_from_above.get(b.id, shape)
        if self.laser and b.ground_z is not None and shape is not None:
            self._laser(b, shape)
        self._weigh(b)

    def _weigh(self, b: Building) -> None:
        best, b.conflicts = heights.weigh(b.id, b.height_claims)
        b.height = heights.doubted(best, *self.doubted[b.id]) if best and b.id in self.doubted else best

    def _ground(self, shape) -> float | None:
        """The low end of the terrain around a building, read 1.5 m outside it.

        The terrain model is interpolated under buildings and can dip into light wells, so points inside any
        building do not count. A part enclosed by its neighbours takes the nearest open ground.
        """
        import shapely

        if self.terrain is None:
            return None
        tree = self.outline_tree
        self.lower = 0.0  # metres that the ground under the houses next door lies below the ground found
        lowest = None
        for away in (1.5, 4, 10, 25, 50):
            edge = shapely.simplify(shape, 0.5).buffer(away, quad_segs=2).boundary
            n = min(2000, max(12, int(edge.length / 2)))
            points = shapely.line_interpolate_point(
                edge, np.linspace(0, 1, n, endpoint=False), normalized=True
            )
            covered = np.zeros(n, bool)
            covered[np.unique(tree.query(points, predicate="intersects")[0])] = True
            z = self._sample(shapely.get_coordinates(points))
            if lowest is None and np.isfinite(z).any():
                lowest = float(np.nanpercentile(z, 10))
            z = z[~covered & np.isfinite(z)]
            if len(z) >= max(3, 0.03 * n):
                found = float(np.percentile(z, 10))
                self.lower = found - lowest if lowest is not None else 0.0
                return found
        return None

    def _laser(self, b: Building, shape) -> None:
        x1, y1, x2, y2 = shape.bounds
        c1, r1 = (max(0, int((v - 3 - self.x0) / self.step)) for v in (x1, y1))
        c2, r2 = (int((v + 3 - self.x0) / self.step) + 2 for v in (x2, y2))
        cut = (slice(r1, r2), slice(c1, c2))
        if not self.surface[cut].size:
            return
        patch = heights.Patch(self.surface[cut], self.gx[cut], self.gy[cut], self.step)
        found = heights.laser(shape, patch, self.survey.error)
        if found is None:
            return
        source = self.survey.provenance
        top = found.top - b.ground_z
        if found.juts:
            self.doubted[b.id] = heights.JUTS, max(heights.DOUBTED, found.juts / 2)
        elif found.doubt:
            self.doubted[b.id] = heights.DOUBT, heights.DOUBTED
        when = f", flown {source.captured_at:%Y-%m-%d}" if source.captured_at else ""
        if top < 1.8:
            self.gap(
                f"building {b.id}",
                f"mapped, but the laser survey{when} shows open ground: demolished, built later, or a canopy",
                [source.source],
            )
            return
        seen = f"laser surface{when}, 95th percentile inside the outline"
        if found.coverage < 0.9:
            seen += f", {found.coverage:.0%} of the roof seen"
        b.height_claims.append(
            Quantity(
                id=f"{b.id}/height/{source.source}",
                what="height",
                value=round(top, 2),
                error=round(found.top_error, 2),
                evidence=Evidence.MEASURED,
                provenance=source,
                method=seen,
            )
        )
        roof = found.roof
        roof.material, roof.color = b.roof.material, b.roof.color
        roof.provenance = source
        if roof.shape is None:
            roof.shape = b.roof.shape
            roof.provenance = b.roof.provenance
        if roof.pitch_deg:
            roof.pitch_deg.id, roof.pitch_deg.provenance = f"{b.id}/pitch", source
        roof.eaves = Quantity(
            id=f"{b.id}/eaves",
            what="eaves",
            value=round(found.eaves - b.ground_z, 2),
            error=round(found.eaves_error, 2),
            evidence=Evidence.MEASURED,
            provenance=source,
            method="median laser surface 0.5 to 1.75 m inside the outline",
        )
        b.roof = roof

    def _sample_neighbours(self, buildings: list[Building], shapes) -> None:
        """Satellite laser samples, where we hold some: a measurement if a line crossed the roof, else a range."""
        import shapely

        from . import neighbours

        self.sampled = not self.laser and neighbours.samples_near(self.where) is not None
        if not self.sampled:
            return
        lon, lat = to_world(self.flat, *shapely.get_coordinates(shapely.centroid(shapes)).T)
        degrees = [shapely.transform(g, lambda p: np.column_stack(to_world(self.flat, *p.T))) for g in shapes]
        try:
            model = neighbours.modelled(self.where, degrees)
        except AgentMapError as e:
            self.gap("source globfp", _error(e), ["globfp"])
            model = np.full(len(shapes), np.nan)
        ids = [b.id for b in buildings]
        for b, claim in zip(
            buildings, neighbours.claims(ids, lat, lon, shapely.area(shapes), model, self.where), strict=True
        ):
            if claim is None:
                continue
            b.height_claims.append(claim)
            if claim.evidence == Evidence.MEASURED:
                self._weigh(b)
            elif b.height is None:
                b.height = claim

    def _sightings(self, buildings: list[Building]) -> None:
        """Heights that somebody read off street photos in this workspace, with `height_from_view`."""
        from .sighting import KIND

        seen: dict[str, list[Quantity]] = {}
        for q in self.ws.all(KIND, Quantity):
            seen.setdefault(q.id.split("/height/")[0], []).append(q)
        for b in buildings:
            if b.id in seen:
                b.height_claims += seen[b.id]
                self._weigh(b)

    def _anywhere(self, buildings: list[Building], shapes) -> None:
        """Every building that is still without a height gets the range that such buildings have worldwide."""
        import shapely

        from . import worldwide

        rest = [i for i, b in enumerate(buildings) if b.height is None]
        if not rest:
            return
        some = [shapes[i] for i in rest]
        lon, lat = to_world(self.flat, *shapely.get_coordinates(shapely.centroid(some)).T)
        try:
            found = worldwide.claims([buildings[i].id for i in rest], lat, lon, shapely.area(some))
        except AgentMapError as e:
            self.gap("source worldwide height maps", _error(e), ["tempo", "wsf3d"])
            return
        for i, q in zip(rest, found, strict=False):
            buildings[i].height = q
            buildings[i].height_claims.append(q)

    # ---- streets ----------------------------------------------------------------------------------------

    def _roads(self, buildings: list[Building]) -> list[Road]:
        import shapely

        carriage = None
        if self.got.get("paris_carriageway"):
            polys = [
                shapely.make_valid(localise(self.flat, r["geometry"])) for r in self.got["paris_carriageway"]
            ]
            # The survey is cut into sheets; seams must not end a cross-section.
            joined = shapely.union_all(shapely.buffer(polys, 0.05))
            carriage = shapely.STRtree(shapely.get_parts(joined))
        solid = [s for b, s in zip(buildings, self.shapes, strict=True) if b.base < 3 and not b.part_of]
        facades = shapely.STRtree(solid) if solid else None
        national = self._national_roads()

        out = []
        for r in self._road_rows():
            line = localise(self.flat, r["geometry"]).intersection(self.box)
            for i, part in enumerate(getattr(line, "geoms", [line])):
                if part.geom_type == "LineString" and part.length >= 1:
                    out.append(self._road(r, part, i, carriage, facades, national))
        if not out:
            self.gap("roads", "no source has streets here")
        under = [r for r in out if r.level < 0]
        if under:
            named = sorted({r.name or r.kind for r in under})
            self.gap(
                "underpasses",
                f"{len(under)} ways run below ground ({', '.join(named[:5])}); no source gives their depth, so they are "
                "drawn at ground level with level < 0, and the ramps down to them are not modelled",
            )
        return out

    def _road_rows(self) -> list[dict]:
        from .sources import osm

        rows = []
        for e in self.got.get("osm", []):
            t = e["tags"]
            kind = t.get("highway") or (f"rail:{t['railway']}" if "railway" in t else None)
            if e["type"] != "way" or not kind or t.get("area") == "yes":
                continue
            g = osm.geometry(e)
            if g is None or g.geom_type != "LineString":
                continue
            level = int(_number(t.get("layer")) or 0)
            if t.get("tunnel", "no") != "no" and level >= 0:
                level = -1
            elif t.get("bridge", "no") != "no" and level <= 0:
                level = 1
            rows.append(
                {
                    "id": f"osm:w{e['id']}",
                    "geometry": g,
                    "kind": kind,
                    "name": t.get("name"),
                    "names": {k[5:]: v for k, v in t.items() if k.startswith("name:")},
                    "lanes": _number(t.get("lanes")),
                    "oneway": {"yes": True, "-1": True, "no": False}.get(t.get("oneway", "")),
                    "surface": t.get("surface"),
                    "level": level,
                    "width": _number(t.get("width")),
                    "provenance": _osm_provenance(e),
                    "tags": {
                        k: t[k]
                        for k in (
                            "footway",
                            "service",
                            "sidewalk",
                            "maxspeed",
                            "lit",
                            "cycleway",
                            "parking:both",
                            "tunnel",
                            "bridge",
                            "covered",
                            "layer",
                        )
                        if k in t
                    },
                }
            )
        if rows:
            return rows
        for r in self.got.get("segment", []):
            flags = [v for f in r.get("road_flags") or [] for v in f["values"]]
            surface = r.get("road_surface") or []
            width = r.get("width_rules") or []
            names = r.get("names") or {}
            rows.append(
                {
                    "id": r["id"],
                    "geometry": r["geometry"],
                    "kind": r.get("class") if r["subtype"] == "road" else f"{r['subtype']}:{r.get('class')}",
                    "name": names.get("primary"),
                    "names": dict(names.get("common") or []),
                    "lanes": None,
                    "oneway": None,
                    "surface": surface[0]["value"] if len(surface) == 1 else None,
                    "level": -1 if "is_tunnel" in flags else 1 if "is_bridge" in flags else 0,
                    "width": width[0]["value"] if len(width) == 1 else None,
                    "provenance": overture_provenance(r),
                    "tags": {},
                }
            )
        return rows

    def _national_roads(self):
        import shapely

        rows = [r for r in self.got.get("bdtopo_troncon_de_route") or [] if r.get("largeur_de_chaussee")]
        if not rows:
            return None
        return rows, shapely.STRtree([localise(self.flat, r["geometry"]) for r in rows])

    def _road(self, r: dict, line, i: int, carriage, facades, national) -> Road:
        source = r["provenance"]
        road = Road(
            id=r["id"] + (f"#{i}" if i else ""),
            line=self._drape(line.coords),
            kind=r["kind"] or "unknown",
            name=r["name"],
            names=r["names"],
            lanes=int(r["lanes"]) if r["lanes"] else None,
            oneway=r["oneway"],
            surface=r["surface"],
            level=r["level"],
            provenance=source,
            tags=r["tags"],
        )
        driven = road.kind not in PATHS and ":" not in road.kind
        if road.level == 0 and road.kind != "steps":
            at_grade = road.kind != "footway"
            road.sections = streets.sections(
                line, carriage if driven else None, facades if at_grade else None
            )

        def claim(tag, value, error, evidence, provenance, method):
            road.width_claims.append(
                Quantity(
                    id=f"{road.id}/width/{tag}",
                    what="width",
                    value=round(value, 2),
                    error=round(error, 2),
                    evidence=evidence,
                    provenance=provenance,
                    method=method,
                )
            )

        cut = streets.typical([s.carriageway for s in road.sections if s.carriageway])
        if cut:
            p = Provenance(source="paris-plan-de-voirie", license=ODBL_PARIS, retrieved_at=now())
            claim(
                "kerbs",
                cut[0],
                math.hypot(0.15, cut[1]),
                Evidence.MEASURED,
                p,
                "median kerb-to-kerb cut through the city's street survey",
            )
        if r["width"]:
            claim(
                "tag", r["width"], max(0.5, 0.1 * r["width"]), Evidence.OBSERVED, source, "width in the map"
            )
        if national and driven and road.level == 0:
            rows, tree = national
            j = tree.query_nearest(line.interpolate(0.5, normalized=True), max_distance=6)
            if len(j) and _parallel(tree.geometries[j[0]], line):
                n = rows[int(j[0])]
                p = Provenance(
                    source="ign-bdtopo", source_id=n["cleabs"], license=ETALAB_IGN, retrieved_at=now()
                )
                w = float(n["largeur_de_chaussee"])
                claim(
                    "ign-bdtopo", w, max(1.5, 0.25 * w), Evidence.OBSERVED, p, "carriageway width in BD TOPO"
                )
        if driven and road.lanes:
            w = 3.25 * road.lanes
            claim(
                "lanes",
                w,
                math.hypot(1.0, 0.2 * w),
                Evidence.DERIVED,
                merged([source], "lanes"),
                f"{road.lanes} lanes x 3.25 m",
            )
        road.width, road.conflicts = heights.weigh(road.id, road.width_claims, "width")
        across = streets.typical([s.street for s in road.sections if s.street])
        if across:
            road.street_width = Quantity(
                id=f"{road.id}/street_width",
                what="street width",
                value=round(across[0], 2),
                error=round(math.hypot(0.7, across[1]), 2),
                evidence=Evidence.MEASURED,
                provenance=merged([source, ODBL_SOURCE], "cross-section"),
                method="median distance between building outlines across the street; the error includes its variation",
            )
        return road

    # ---- trees, furniture, areas ------------------------------------------------------------------------

    def _trees(self, buildings: list[Building]) -> list[Tree]:
        from . import canopy
        from .sources import osm

        out: list[Tree] = []
        for r in self.got.get("paris_tree") or []:
            x, y = self._xy(r["geometry"])
            if not self._in_box(x, y):
                continue
            p = Provenance(
                source="paris-les-arbres",
                source_id=str(r["idbase"]),
                url="https://opendata.paris.fr/explore/dataset/les-arbres/",
                license=ODBL_PARIS,
                retrieved_at=now(),
            )
            t = Tree(id=f"paris:{r['idbase']}", position=self._drape([(x, y)])[0], provenance=p)
            t.genus = r.get("genre")
            t.species = " ".join(v for v in (r.get("genre"), r.get("espece")) if v) or None
            if r.get("hauteurenm"):
                t.height = _tree_q(
                    t.id, "height", r["hauteurenm"], max(1.5, 0.2 * r["hauteurenm"]), p, "city register"
                )
            if r.get("circonferenceencm"):
                d = r["circonferenceencm"] / 100 / math.pi
                t.trunk_diameter = _tree_q(
                    t.id, "trunk diameter", d, 0.03, p, "girth in the city register / pi"
                )
            out.append(t)
        for e in self.got.get("osm", []):
            if e["type"] != "node" or e["tags"].get("natural") != "tree":
                continue
            x, y = self._xy(osm.geometry(e))
            if not self._in_box(x, y) or any(
                math.hypot(t.position[0] - x, t.position[1] - y) < 2.5
                for t in out
                if t.id.startswith("paris")
            ):
                continue
            p, tags = _osm_provenance(e), e["tags"]
            t = Tree(id=f"osm:n{e['id']}", position=self._drape([(x, y)])[0], provenance=p)
            t.species, t.genus = tags.get("species") or tags.get("taxon"), tags.get("genus")
            if _number(tags.get("height")):
                h = _number(tags["height"])
                t.height = _tree_q(t.id, "height", h, max(1.5, 0.2 * h), p, "height in the map")
            out.append(t)
        if self.laser and self.terrain is not None:
            canopy.measure(self, out, self.shapes)
        elif not out:
            self.gap("trees", "no source records single trees here and there is no laser survey to find them")
        return out

    def _things(self) -> list[Thing]:
        out: list[Thing] = []
        for r in self.got.get("paris_lamp") or []:
            x, y = self._xy(r["geometry"])
            if not self._in_box(x, y):
                continue
            p = Provenance(
                source="paris-eclairage-public",
                source_id=str(r.get("foyer") or r.get("cod_ouvrag")),
                license=ODBL_PARIS,
                retrieved_at=now(),
            )
            t = Thing(
                id=f"paris:lamp:{p.source_id}", kind="lamp", position=self._drape([(x, y)])[0], provenance=p
            )
            h = _number(r.get("support_hauteur"))
            if h:
                h = h / 100 if h > 60 else h
                t.height = _tree_q(t.id, "height", h, 0.5, p, "post height in the city register")
            wanted = {
                "mount": "lib_ouvrag",
                "post": "support_libelle",
                "post_material": "support_materiau",
                "lantern": "luminaire_libelle",
                "bracket": "console_libelle",
                "color_temperature_k": "lampe_temperature_couleur",
            }
            t.tags = {k: r[v] for k, v in wanted.items() if r.get(v) not in (None, "None", "")}
            out.append(t)
        city_lamps = bool(out)
        for e in self.got.get("osm", []):
            if e["type"] != "node":
                continue
            tags = e["tags"]
            kind = next((v for (k, w), v in THINGS.items() if tags.get(k) == w), None)
            if kind is None or (kind == "lamp" and city_lamps):
                continue
            x, y = self._xy(e)
            if not self._in_box(x, y):
                continue
            p = _osm_provenance(e)
            t = Thing(id=f"osm:n{e['id']}", kind=kind, position=self._drape([(x, y)])[0], provenance=p)
            t.heading = _number(tags.get("direction"))
            if _number(tags.get("height")):
                t.height = _tree_q(t.id, "height", _number(tags["height"]), 0.5, p, "height in the map")
            t.tags = {
                k: v for k, v in tags.items() if k in ("name", "material", "colour", "backrest", "lamp_type")
            }
            out.append(t)
        if not out:
            self.gap("street furniture", "no source records lamps, benches or signals here")
        return out

    def _areas(self) -> list[Area]:
        import shapely

        out = []
        for kind in ("water", "land_use", "land", "infrastructure"):
            for r in self.got.get(kind) or []:
                name = r.get("class") or r.get("subtype")
                if "Polygon" not in r["geometry"].geom_type or name == "land":
                    continue
                if (r.get("source_tags") or {}).get("building") not in (None, "no"):
                    continue
                g = shapely.make_valid(localise(self.flat, r["geometry"])).intersection(self.box)
                if g.area < 1:
                    continue
                names = r.get("names") or {}
                out.append(
                    Area(
                        id=r["id"],
                        kind=f"water:{name}" if kind == "water" else name,
                        polygons=rings(g),
                        name=names.get("primary"),
                        surface=r.get("surface"),
                        provenance=overture_provenance(r),
                    )
                )
        for r in self.got.get("paris_carriageway") or []:
            g = shapely.make_valid(localise(self.flat, r["geometry"])).intersection(self.box)
            if g.area >= 1:
                p = Provenance(
                    source="paris-plan-de-voirie",
                    source_id=str(r["objectid"]),
                    license=ODBL_PARIS,
                    retrieved_at=now(),
                )
                out.append(
                    Area(
                        id=f"paris:chaussee:{r['objectid']}",
                        kind="carriageway",
                        polygons=rings(g),
                        provenance=p,
                    )
                )
        return [a for a in out if a.polygons]

    def _lines(self) -> list[Line]:
        import shapely

        from .sources import osm

        out = []
        kerbs = [localise(self.flat, r["geometry"]) for r in self.got.get("paris_kerb") or []]
        if kerbs:
            # The city stores kerbs in pieces of a few decimetres; joined, they become usable lines.
            joined = shapely.line_merge(shapely.union_all(kerbs, grid_size=0.01)).intersection(self.box)
            p = Provenance(source="paris-plan-de-voirie", license=ODBL_PARIS, retrieved_at=now())
            for i, g in enumerate(shapely.get_parts(joined)):
                if g.geom_type == "LineString" and g.length >= 0.3:
                    out.append(
                        Line(
                            id=f"paris:kerb:{i}",
                            kind="kerb",
                            line=self._drape(g.simplify(0.02).coords),
                            provenance=p,
                        )
                    )
        for e in self.got.get("osm", []):
            kind = e["tags"].get("barrier")
            if e["type"] != "way" or kind not in LINES:
                continue
            g = osm.geometry(e)
            if g is None:
                continue
            g = localise(self.flat, g).intersection(self.box)
            for i, part in enumerate(shapely.get_parts(g)):
                if part.geom_type != "LineString":
                    continue
                p = _osm_provenance(e)
                line = Line(
                    id=f"osm:w{e['id']}" + (f"#{i}" if i else ""),
                    kind=kind,
                    line=self._drape(part.coords),
                    provenance=p,
                )
                h = _number(e["tags"].get("height"))
                if h:
                    line.height = _tree_q(line.id, "height", h, max(0.2, 0.1 * h), p, "height in the map")
                out.append(line)
        return out

    def _xy(self, g) -> tuple[float, float]:
        lon, lat = (g["lon"], g["lat"]) if isinstance(g, dict) else (g.x, g.y)
        x, y, _ = to_local(self.flat, lon, lat)
        return float(x), float(y)

    def _in_box(self, x: float, y: float) -> bool:
        return max(abs(x), abs(y)) <= self.size / 2


ODBL_SOURCE = Provenance(source="openstreetmap", license=ODBL_OSM)


def _number(text) -> float | None:
    """'12', '12 m', '12,5', '40 ft' to metres; None when it is not one number."""
    import re

    if text is None:
        return None
    m = re.fullmatch(r"\s*(-?\d+(?:[.,]\d+)?)\s*(m|ft|')?\s*", str(text))
    if not m:
        return None
    value = float(m[1].replace(",", "."))
    return value * 0.3048 if m[2] in ("ft", "'") else value


def _tree_q(id, what, value, error, provenance, method, evidence=Evidence.OBSERVED) -> Quantity:
    return Quantity(
        id=f"{id}/{what.replace(' ', '_')}",
        what=what,
        value=round(float(value), 2),
        error=round(float(error), 2),
        evidence=evidence,
        provenance=provenance,
        method=method,
    )


def _osm_provenance(e: dict) -> Provenance:
    return Provenance(
        source="openstreetmap",
        source_id=f"{e['type']}/{e['id']}",
        url=f"https://www.openstreetmap.org/{e['type']}/{e['id']}",
        license=ODBL_OSM,
        retrieved_at=now(),
    )


DETECTED = {"microsoft-buildings", "google-open-buildings"}  # outlines from image recognition
# Overture passes on data under the terms of whoever contributed it.
_CONTRIBUTORS = {
    "OpenStreetMap": ("openstreetmap", ODBL_OSM),
    "Microsoft ML Buildings": (
        "microsoft-buildings",
        License(
            id="ODbL-1.0",
            url="https://github.com/microsoft/GlobalMLBuildingFootprints",
            attribution="Microsoft",
            share_alike=True,
            commercial=True,
            derivatives=True,
        ),
    ),
}


def overture_provenance(r: dict, field: str = "") -> Provenance:
    """Who contributed a feature, or one of its fields, to Overture."""
    sources = r.get("sources") or []
    s = next((x for x in sources if field and x.get("property", "").strip("/").endswith(field)), None)
    s = s or next((x for x in sources if not x.get("property")), sources[0] if sources else {})
    name = s.get("dataset") or "Overture"
    if name in _CONTRIBUTORS:
        source, lic = _CONTRIBUTORS[name]
    else:
        source = name.lower().replace(" ", "-")
        lic = License(
            id=s.get("license") or "ODbL-1.0",
            url="https://docs.overturemaps.org/attribution/",
            attribution=f"{name}, Overture Maps Foundation",
            share_alike="ODbL" in (s.get("license") or "ODbL") or "-SA" in (s.get("license") or ""),
            commercial=True,
            derivatives=True,
        )
    return Provenance(
        source=source,
        source_id=s.get("record_id") or r.get("id"),
        license=lic,
        captured_at=None,
        retrieved_at=now(),
        parents=[f"overture:{r['id']}"],
    )


def outline_heights(r: dict) -> Quantity | None:
    """The height that map records alone give an Overture building, or None."""
    claims = []
    if r.get("num_floors"):
        use = r.get("class") or r.get("subtype")
        claims.append(heights.from_floors(r["id"], r["num_floors"], overture_provenance(r), use))
    if r.get("height"):
        claims.append(heights.from_record(r["id"], r["height"], overture_provenance(r, "height")))
    return heights.weigh(r["id"], claims)[0]


def _parallel(other, line, limit: float = 25) -> bool:
    p = line.interpolate(0.5, normalized=True)

    def heading(g):
        s = g.project(p)
        a, b = g.interpolate(max(0, s - 3)), g.interpolate(min(g.length, s + 3))
        return math.degrees(math.atan2(b.x - a.x, b.y - a.y))

    d = (heading(other) - heading(line)) % 180
    return min(d, 180 - d) < limit


def _licenses(scene: Scene) -> list[License]:
    """Every licence any value in the scene rests on."""
    seen: dict[str, License] = {}

    def walk(value):
        if isinstance(value, Provenance):
            if value.license.id != "none" and " AND " not in value.license.id:
                seen.setdefault(f"{value.license.id}|{value.license.attribution}", value.license)
        elif isinstance(value, list):
            for v in value:
                walk(v)
        elif hasattr(type(value), "model_fields"):
            for name in type(value).model_fields:
                walk(getattr(value, name))

    for group in (scene.buildings, scene.roads, scene.trees, scene.things, scene.areas, scene.lines):
        walk(group)
    walk(scene.terrain)
    walk(scene.surface)
    if any(b.height and b.height.provenance.source == "agentmap:worldwide" for b in scene.buildings):
        from .worldwide import PARENTS as MAPS

        walk(MAPS)
    if any(c.provenance.source == "agentmap:neighbours" for b in scene.buildings for c in b.height_claims):
        from .neighbours import PARENTS

        walk(PARENTS)
    return list(seen.values())


__all__ = ["geojson", "load", "raster", "rule", "survey"]
