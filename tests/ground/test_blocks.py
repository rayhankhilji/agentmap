"""The 3D file of a scene: true sizes, faces outwards, and a guess that can be told from a measurement."""

import json
import struct

import numpy as np
import pytest

from agentmap.core import Evidence, Frame, LatLon, License, Provenance, Workspace
from agentmap.ground import blocks
from agentmap.ground.model import Building, Polygon, Quantity, Raster, Road, Scene, Tree

pytest.importorskip("mapbox_earcut")
CENTER = LatLon(lat=52, lon=5, alt=40)


def made(source):
    return Provenance(
        source=source, source_id="1", license=License(id="CC-BY-4.0", attribution=f"by {source}")
    )


def height(value, evidence, range95=None):
    return Quantity(
        id="h",
        what="height",
        value=value,
        error=1,
        range95=range95,
        evidence=evidence,
        provenance=made("laser"),
    )


@pytest.fixture
def scene(tmp_path):
    ws = Workspace(tmp_path)
    x = np.arange(-60, 61, 2.0)
    slope = np.tile(0.1 * x, (len(x), 1)).astype(np.float32)  # rises 1 m every 10 m to the east
    slope[:3, :3] = np.nan
    (tmp_path / "t.npy").parent.mkdir(exist_ok=True)
    np.save(tmp_path / "t.npy", slope)
    ring = [(10, 10), (30, 10), (30, 30), (10, 30)]
    hole = [(15, 15), (15, 25), (25, 25), (25, 15)]
    away = [(-30, 10), (-10, 10), (-10, 30), (-30, 30), (-30, 10)]
    kinds = [(ring, [hole], height(12, Evidence.MEASURED)), (away, [], height(18, Evidence.ASSUMED, (4, 54)))]
    buildings = [
        Building(
            id=f"b{i}", polygons=[Polygon(outer=o, holes=h)], ground_z=1.0, height=q, provenance=made("map")
        )
        for i, (o, h, q) in enumerate(kinds)
    ]
    road = Road(id="r", line=[(-40, 0, 0), (0, 0, 0), (40, -20, 0)], kind="primary", provenance=made("map"))
    terrain = Raster(
        kind="terrain",
        path="t.npy",
        x0=-60,
        y0=-60,
        step=2,
        shape=slope.shape,
        native_step=1,
        provenance=made("laser"),
    )
    s = Scene(
        id="s", frame=Frame(origin=CENTER), center=CENTER, size_m=(100, 100), buildings=buildings, roads=[road],
        trees=[], things=[], areas=[], lines=[], terrain=terrain, surface=None,
    )  # fmt: skip
    return s, ws


def test_blocks_have_their_size_and_say_what_is_a_guess(scene):
    m = blocks.model(*scene)
    courtyard, guess = m.root.find("building [b0]"), m.root.find("building [b1]")
    assert set(courtyard.geo.parts) == {"height_measured"} and set(guess.geo.parts) == {"height_guessed"}
    assert guess.extra["height_known_well_enough"] is False and guess.extra["height_range95_m"] == [4, 54]
    assert m.materials["height_guessed"].opacity < 0.6
    part = courtyard.geo.parts["height_measured"]
    a, b, c = (part.v[part.f[:, k]] for k in range(3))
    volume = np.einsum("ij,ij->", a, np.cross(b, c)) / 6  # positive only when the faces look outwards
    assert volume == pytest.approx((400 - 100) * (12 + blocks.SINK))
    assert courtyard.matrix[:3, 3] == pytest.approx([10, 10, 1])


def test_streets_lie_on_the_ground_and_look_up(scene):
    m = blocks.model(*scene)
    street = m.root.find("primary [r]")
    part = street.geo.parts["street_width_guessed"]
    assert part.v[:, 2] == pytest.approx(0.1 * part.v[:, 0] + blocks.LIFT, abs=1e-6)
    a, b, c = (part.v[part.f[:, k]] for k in range(3))
    assert (np.cross(b - a, c - a)[:, 2] > 0).all() and "no width known" in street.fact.note
    ground = m.root.find("terrain").geo.parts["terrain"]
    a, b, c = (ground.v[ground.f[:, k]] for k in range(3))
    assert np.isfinite(ground.v).all() and (np.cross(b - a, c - a)[:, 2] > 0).all()


def test_the_file_says_where_it_stands_and_whom_to_thank(scene):
    s, ws = scene
    data = ws.path(blocks.save(s, ws)).read_bytes()
    doc = json.loads(data[20 : 20 + struct.unpack("<I", data[12:16])[0]])
    about = doc["asset"]["extras"]["agentmap"]
    assert about["origin_wgs84"] == {"lat": 52, "lon": 5, "alt": 40} and "-z north" in about["axes"]
    assert "by laser" in doc["asset"]["copyright"] and "by map" in doc["asset"]["copyright"]
    assert any(m["name"] == "height_guessed" and m["alphaMode"] == "BLEND" for m in doc["materials"])


def test_a_place_without_terrain_is_drawn_level(scene):
    s, ws = scene
    m = blocks.model(s.model_copy(update={"terrain": None}), ws)
    assert np.ptp(m.root.find("terrain").geo.parts["terrain"].v[:, 2]) == 0
    assert "drawn level" in m.root.find("terrain").fact.note


def test_a_tree_is_drawn_at_its_height_and_all_share_one_mesh(scene):
    s, ws = scene
    crown = height(6, Evidence.MEASURED)
    kinds = [(20, crown), (9, None), (None, None)]
    trees = [
        Tree(id=f"t{i}", position=[5.0 * i, -30, 1], height=h and height(h, Evidence.MEASURED), crown_diameter=c, provenance=made("map"))
        for i, (h, c) in enumerate(kinds)
    ]  # fmt: skip
    found = blocks.model(s.model_copy(update={"trees": trees}), ws).root.find("trees").children
    assert len(found) == 2 and found[0].geo is found[1].geo
    low, high = found[0].geo.transform(found[0].matrix).bounds
    assert high[2] == pytest.approx(21) and high[0] - low[0] == pytest.approx(6, abs=0.4)
    assert "not known" in found[1].fact.note
