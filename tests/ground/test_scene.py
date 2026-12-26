"""A made-up town with known answers, through the whole pipeline, without a network."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon, box

from agentmap.core import AgentMapError, Evidence, LatLon, License, Provenance, Workspace
from agentmap.ground import build, geoid, load, survey
from agentmap.ground.grid import Bounds, Grid, Survey
from agentmap.ground.local import transformer
from agentmap.ground.sources import osm, overture

CENTER = LatLon(lat=52.0, lon=5.0)
UTM = 32631
CX, CY = transformer(4326, UTM).transform(CENTER.lon, CENTER.lat)


def world(shape):
    """Metres around the centre to degrees."""
    import shapely

    back = transformer(UTM, 4326)
    return shapely.transform(shape, lambda p: np.column_stack(back.transform(p[:, 0] + CX, p[:, 1] + CY)))


HOUSE = box(20, 10, 32, 30)  # gabled, ridge runs north, eaves 6 m, ridge 6 + 6 * tan(40)
BLOCK = box(-40, 10, -20, 30)  # flat, 15 m
LOST = box(20, -40, 30, -30)  # mapped, but nothing stands there
SOURCES = [{"property": "", "dataset": "OpenStreetMap", "record_id": "w1", "license": "ODbL-1.0"}]


def feature(id, shape, **kw):
    return {"id": id, "geometry": world(shape), "sources": SOURCES, **kw}


def laser():
    step, n = 0.5, 480
    axis = -120 + step * (np.arange(n) + 0.5)
    x, y = np.meshgrid(axis, axis[::-1])
    ground = 3.0 + 0.01 * x
    top = ground.copy()
    house = (x > 20) & (x < 32) & (y > 10) & (y < 30)
    top[house] = (3.2 + 6 + (6 - np.abs(x - 26)) * np.tan(np.radians(40)))[house]
    block = (x > -40) & (x < -20) & (y > 10) & (y < 30)
    top[block] = 2.6 + 15
    r = np.hypot(x - 0, y + 30)
    noise = np.random.default_rng(1).normal(0, 1.0, x.shape)
    top[r < 4] = (ground + 9 - 0.3 * r**2 + noise)[r < 4]
    source = Provenance(source="test-laser", license=License(id="CC0-1.0", commercial=True, derivatives=True))
    left, upper = CX - 120, CY + 120
    return Survey(
        dsm=Grid(top.astype(np.float32), left, upper, step, UTM),
        dtm=Grid(ground.astype(np.float32), left, upper, step, UTM),
        provenance=source,
        error=0.1,
        vertical="test",
        native_step=step,
    )


@pytest.fixture
def town(monkeypatch, tmp_path):
    data = {
        "building": [
            feature("house", HOUSE, num_floors=2),
            feature("block", BLOCK, height=40.0),
            feature("lost", LOST),
        ],
    }
    way = world(LineString([(0, -90), (0, 90)]))
    elements = [
        {
            "type": "way",
            "id": 7,
            "tags": {"highway": "residential", "name": "Test Street", "lanes": "2"},
            "geometry": [{"lon": a, "lat": b} for a, b in way.coords],
        }
    ]
    lamp = world(Point(5, 5))
    elements.append(
        {
            "type": "node",
            "id": 9,
            "lat": lamp.y,
            "lon": lamp.x,
            "tags": {"highway": "street_lamp", "height": "6 m"},
        }
    )
    monkeypatch.setattr(overture, "read", lambda kind, where: data.get(kind, []))
    monkeypatch.setattr(osm, "read", lambda where: elements)
    monkeypatch.setattr(geoid, "undulation", lambda *a: (43.0, 0.1))

    class Source:
        id, rank, bounds = "test-laser", 1, Bounds(-90, -180, 90, 180)
        fetch = staticmethod(lambda where: laser())

    monkeypatch.setattr(build, "surface_sources", lambda: [Source])
    monkeypatch.setenv("AGENTMAP_HOME", str(tmp_path))
    return tmp_path


def test_known_town(town):
    s = survey(CENTER, 200, workspace=Workspace(town))
    house, block, lost = (s.building(k) for k in ("house", "block", "lost"))

    assert s.frame.origin.alt == pytest.approx(46.0, abs=0.05)
    ridge = 6 + 6 * np.tan(np.radians(40))
    assert house.height.evidence == Evidence.MEASURED
    assert house.height.value == pytest.approx(ridge, abs=max(0.5, 2 * house.height.error))
    assert house.roof.shape == "gabled"
    assert house.roof.pitch_deg.value == pytest.approx(40, abs=3)
    assert min(house.roof.ridge_heading, 180 - house.roof.ridge_heading) < 5
    assert 6 <= house.roof.eaves.value < 7.6

    assert block.height.value == pytest.approx(15, abs=0.5)
    assert block.roof.shape == "flat"
    assert [c.spread for c in block.conflicts] == [pytest.approx(25, abs=0.5)]  # the 40 m tag is wrong

    assert lost.height is None or lost.height.evidence == Evidence.ASSUMED
    assert any("lost" in g.what for g in s.gaps)

    street = next(r for r in s.roads if r.name == "Test Street")
    assert street.street_width.value == pytest.approx(40, abs=0.2)  # between x = -20 and x = 20
    assert street.width.value == pytest.approx(6.5) and street.width.evidence == Evidence.DERIVED

    assert len(s.trees) == 1
    assert s.trees[0].height.value == pytest.approx(9.5, abs=2.5)
    assert s.things[0].kind == "lamp" and s.things[0].height.value == 6
    assert s.share_alike
    assert load(s.id, Workspace(town)) == s


def test_tools_answer_from_the_saved_scene(town):
    from agentmap.ground.tools import measure_place, survey_place

    summary = survey_place("52.0, 5.0", 200)
    for path in (summary.scene_file, summary.plan_image, summary.oblique_image, summary.surface_grid):
        assert (town / path).stat().st_size > 0
    shapes = json.loads((town / summary.buildings_geojson).read_text())["features"]
    block = next(f for f in shapes if f["id"] == "block")
    lon, lat = block["geometry"]["coordinates"][0][0][0]
    assert block["properties"]["height_m"] == pytest.approx(15, abs=0.5)
    assert abs(lat - CENTER.lat) < 0.0005 and abs(lon - CENTER.lon) < 0.001
    a = measure_place(summary.scene_id, at=[26, 20], to=[-30, 20])
    assert a.building["id"] == "house" and a.building["roof"]["shape"] == "gabled"
    assert a.distance_m == 56 and a.heading == 270
    assert a.street["name"] == "Test Street"
    assert json.loads(a.model_dump_json())
    with pytest.raises(AgentMapError):
        measure_place(summary.scene_id, at=[900, 0])


def test_without_any_map_it_says_so(town, monkeypatch):
    def down(*a, **k):
        raise AgentMapError("service is down")

    monkeypatch.setattr(overture, "read", down)
    monkeypatch.setattr(osm, "read", down)
    with pytest.raises(AgentMapError, match="service is down"):
        survey(CENTER, 200, workspace=Workspace(town))


def test_one_failing_source_is_a_gap_not_a_crash(town, monkeypatch):
    def down(*a, **k):
        raise AgentMapError("service is down")

    monkeypatch.setattr(osm, "read", down)
    s = survey(CENTER, 200, workspace=Workspace(town))
    assert len(s.buildings) == 3
    assert any(g.what == "source osm" for g in s.gaps)


def test_osm_multipolygon_with_a_hole():
    def way(ref, role, ring):
        return {"type": "way", "ref": ref, "role": role, "geometry": [{"lon": a, "lat": b} for a, b in ring]}

    outer = [(0, 0), (4, 0), (4, 4), (0, 4), (0, 0)]
    e = {
        "type": "relation",
        "id": 1,
        "tags": {"building": "yes"},
        "members": [
            way(1, "outer", outer[:3]),
            way(2, "outer", outer[2:]),
            way(3, "inner", [(1, 1), (2, 1), (2, 2), (1, 2), (1, 1)]),
        ],
    }
    g = osm.geometry(e)
    assert isinstance(g, Polygon) and g.area == 15 and len(g.interiors) == 1


def test_a_fort_that_is_not_mapped_as_a_building_replaces_what_image_recognition_saw(town, monkeypatch):
    fort = box(-80, -80, -50, -50)

    def ring(shape):
        return [{"lon": a, "lat": b} for a, b in world(shape).exterior.coords]

    castle = {
        "type": "relation",
        "id": 5,
        "tags": {"type": "multipolygon", "historic": "castle", "name": "Fort"},
    }
    castle["members"] = [{"type": "way", "ref": 1, "role": "outer", "geometry": ring(fort)}]
    grounds = {"type": "way", "id": 6, "tags": {"historic": "castle"}, "geometry": ring(box(-45, 5, -15, 35))}
    tunnel = {"type": "way", "id": 8, "tags": {"highway": "primary", "tunnel": "yes", "name": "Low Road"}}
    tunnel["geometry"] = [{"lon": a, "lat": b} for a, b in world(LineString([(-90, 0), (90, 0)])).coords]
    rows, elements = overture.read("building", None), osm.read(None)
    guess = feature("guess", box(-75, -75, -55, -60))
    guess["sources"] = [{"property": "", "dataset": "Microsoft ML Buildings"}]
    monkeypatch.setattr(overture, "read", lambda k, w: [*rows, guess] if k == "building" else [])
    monkeypatch.setattr(osm, "read", lambda w: [*elements, castle, grounds, tunnel])
    s = survey(CENTER, 200, workspace=Workspace(town))
    ids = {b.id for b in s.buildings}
    assert "osm:r5" in ids and "guess" not in ids
    assert "osm:w6" not in ids and "block" in ids  # the grounds around a mapped building are not a building
    low = next(r for r in s.roads if r.name == "Low Road")
    assert low.level == -1 and low.tags["tunnel"] == "yes"
    assert any(g.what == "underpasses" and "Low Road" in g.why for g in s.gaps)
    assert '"width":null' in (town / f"files/ground/{s.id}/scene.json").read_text()


def test_a_floor_count_that_does_not_fit_the_height_is_doubted():
    from types import SimpleNamespace as N

    from agentmap.ground.tools import _floors

    def said(floors, height):
        return _floors(
            N(
                floors=N(value=floors, evidence="observed"),
                height=N(value=height, vague=False) if height else None,
            )
        )

    assert said(6, 20) == "6 (observed)" == said(6, None)
    assert "hard to believe" in said(1, 18.6) and "hard to believe" in said(17, 20)


def test_a_quick_survey_asks_only_for_outlines_and_coarse_ground(monkeypatch, tmp_path):
    import shapely

    from agentmap.ground import build
    from agentmap.ground.sources import osm, overture

    asked = []

    def read(kind, where):
        asked.append(kind)
        square = shapely.box(5.0001, 52.0001, 5.0003, 52.0002)
        return [{"id": "a", "geometry": square, "height": 12.0, "sources": []}] if kind == "building" else []

    def never(*_):
        raise AssertionError("a quick survey must not ask this")

    class Laser:
        id, rank, bounds, fetch = "laser", 1, build.Bounds(-90, -180, 90, 180), never

    monkeypatch.setattr(overture, "read", read)
    monkeypatch.setattr(osm, "read", never)
    monkeypatch.setattr(build, "surface_sources", lambda: [Laser])
    s = build.survey(LatLon(lat=52, lon=5), 100, workspace=Workspace(tmp_path), quick=True)
    assert sorted(asked) == ["building", "building_part"] and s.id.endswith("_quick")
    assert len(s.buildings) == 1 and s.buildings[0].height.value > 10 and not s.roads
    assert any("left out of a quick survey" in g.why for g in s.gaps)
    assert not any("no source" in g.why for g in s.gaps if g.what in ("roads", "trees", "street furniture"))


def test_a_wide_french_survey_asks_for_metre_cells_and_is_not_refused(monkeypatch):
    from agentmap.core import AgentMapError
    from agentmap.ground.grid import Bounds
    from agentmap.ground.surfaces import ign

    asked = []

    def fetch(url, params, **_):
        asked.append(params)
        raise AgentMapError("offline")

    monkeypatch.setattr(ign, "fetch", fetch)
    for half, cell in ((0.005, 0.5), (0.0095, 1.0)):  # 1.1 km and 2.1 km from south to north
        with pytest.raises(AgentMapError, match="offline"):
            ign.SOURCE.fetch(Bounds(48.86 - half, 2.341 - half, 48.86 + half, 2.341 + half))
        left, _, right, _ = map(float, asked[-1]["BBOX"].split(","))
        assert (right - left) / asked[-1]["WIDTH"] == cell


def test_a_slab_under_a_tower_is_not_measured_as_high_as_the_tower():
    import shapely

    from agentmap.ground.build import _Builder

    def part(id, height):
        return SimpleNamespace(id=id, part_of="church", height_claims=[SimpleNamespace(value=height)])

    shapes = [shapely.box(0, 0, 20, 20), shapely.box(0, 0, 8, 8), shapely.box(1, 1, 7, 7)]
    parts = [part("platform", 66), part("shaft", 100), part("spire", 142)]
    seen = _Builder._uncovered(SimpleNamespace(outline_tree=shapely.STRtree(shapes)), parts, shapes)
    assert "spire" not in seen and seen["shaft"] is None  # the spire hides all but a rim of the shaft
    assert seen["platform"].area == pytest.approx(400 - 81, abs=1)


def test_photographs_are_refused_on_a_wide_square_before_any_work():
    from agentmap.ground.tools import survey_place

    with pytest.raises(AgentMapError, match="500"):
        survey_place("52.0, 5.0", 800, photos=True)


def test_photographs_replace_the_plain_model_and_their_failure_keeps_it(town, monkeypatch):
    from types import SimpleNamespace

    from agentmap import walk
    from agentmap.forge import street
    from agentmap.ground.tools import survey_place

    done = SimpleNamespace(model_glb="files/forge/x.glb", share_alike=True, said=lambda: "3 of 4 fronts.")
    monkeypatch.setattr(street, "photographed", lambda s, ws: done)
    made = []
    monkeypatch.setattr(walk, "save", lambda *a, call: made.append(call) or "files/forge/x.html")
    found = survey_place("52.0, 5.0", 200, photos=True)
    assert found.walk_html == "files/forge/x.html"
    assert made[0]["arguments"] == {"place": "52.00000,5.00000", "size_m": 200, "photos": True}
    assert found.model_glb == done.model_glb and found.model_placed.endswith("ground. 3 of 4 fronts.")

    def torn(*a, call):
        raise AgentMapError("the file is torn")

    monkeypatch.setattr(walk, "save", torn)
    found = survey_place("52.0, 5.0", 200, photos=True)
    assert found.model_glb == done.model_glb and found.walk_html is None
    assert found.model_placed.endswith("No page to walk through: the file is torn")

    def none(s, ws):
        raise AgentMapError("no pictures here")

    monkeypatch.setattr(street, "photographed", none)
    found = survey_place("52.0, 5.0", 200, photos=True)
    assert found.model_glb.endswith("blocks.glb") and "no pictures here" in found.model_placed
