import json
import struct

import numpy as np
import pytest

pytest.importorskip("embreex")

from agentmap.core import AgentMapError, Evidence, License, Projection, Provenance  # noqa: E402
from agentmap.forge.camera import Pose, Shot  # noqa: E402
from agentmap.forge.geo import finish  # noqa: E402
from agentmap.forge.glb import glb  # noqa: E402
from agentmap.forge.ops import box, extrude, face, sweep, tube  # noqa: E402
from agentmap.forge.plane import Plane, rectify  # noqa: E402
from agentmap.forge.render import Scene  # noqa: E402
from agentmap.forge.scene import Fact, Material, Model, Node, at  # noqa: E402
from agentmap.forge.shape import HEADS, area, moulding, opening, rect  # noqa: E402


def volume(geo):
    return sum((np.linalg.det(p.v[p.f]) / 6).sum() for p in geo.parts.values())


@pytest.mark.parametrize("projection", list(Projection))
def test_every_projection_returns_to_the_same_pixel(projection):
    pose = Pose((3, -2, 2.3), 37, 12, 4, 1200, 600, projection, 80, k1=0.05)
    px = np.array([[600, 300], [10, 20], [1190, 580], [300, 450.0]])
    back, _ = pose.project(np.array(pose.position) + pose.rays(px) * 7)
    assert np.allclose(back, px, atol=1e-3)


def test_heading_and_pitch_mean_what_core_says():
    east = Pose((0, 0, 0), 90, 0)
    assert np.allclose(east.rays([[800, 500]])[0], [1, 0, 0], atol=1e-9)
    assert Pose((0, 0, 0), 0, 30).rays([[800, 500]])[0][2] == pytest.approx(0.5)
    # A point further right (south of east) lands right of the centre, a higher one above it.
    px, _ = east.project([[10, -1, 1]])
    assert px[0, 0] > 800 and px[0, 1] < 500


def test_rectified_photo_has_true_scale():
    plane = Plane.between((0, 0), (10, 0))
    pose = Pose((3, -8, 2), 0, projection=Projection.EQUIRECTANGULAR, width=2000, height=1000)
    img = np.zeros((1000, 2000, 3), np.uint8)
    hit = plane.hit(
        Shot(pose), np.stack(np.meshgrid(np.arange(2000) + 0.5, np.arange(1000) + 0.5), -1).reshape(-1, 2)
    )
    inside = (hit[:, 0] > 2) & (hit[:, 0] < 4) & (hit[:, 1] > 1) & (hit[:, 1] < 4)
    img.reshape(-1, 3)[inside] = 255
    flat = rectify(Shot(pose, _pixels=img), plane, (0, 10), (0, 6), 40)[..., 0] > 127
    rows, cols = np.nonzero(flat)
    assert np.allclose(
        [cols.min() / 40, cols.max() / 40, 6 - rows.max() / 40, 6 - rows.min() / 40], [2, 4, 1, 4], atol=0.06
    )


@pytest.mark.parametrize("kind", HEADS)
def test_openings_have_the_size_asked_for(kind):
    o = opening(1.2, 2.4, kind)
    assert area(o) > 0
    assert o[:, 1].max() == pytest.approx(2.4)
    assert o[:2, 0].tolist() == [-0.6, 0.6]


def test_solids_are_closed_and_face_outwards():
    assert volume(box((2, 3, 4), "m")) == pytest.approx(24)
    assert volume(extrude(rect(4, 4), 0, 1, "m", [rect(1, 1, 0, 1)])) == pytest.approx(15)
    ring = sweep(rect(4, 4), moulding(("line", 0.1, 0), ("line", 0, 0.1)), "m", closed=True)
    assert volume(ring) > 0
    assert volume(sweep([(0, 0), (5, 0)], [(0, 0), (0.1, 0), (0.1, 0.2), (0, 0.2)], "m")) == pytest.approx(
        0.1, rel=0.01
    )
    assert volume(tube([(0, 0, 0), (0, 0, 3)], 0.1, "m", 32)) == pytest.approx(np.pi * 0.03, rel=0.02)
    assert volume(box((1, 1, 1), "m").transform(np.diag([-1, 1, 1, 1]))) == pytest.approx(1)


def test_normals_are_sharp_on_a_box_and_smooth_on_a_column():
    _, n, _, f = finish(box((1, 1, 1), "m").parts["m"])
    assert len(f) == 12 and np.allclose(np.sort(np.abs(n), 1), [0, 0, 1])
    pos, n, _, _ = finish(tube([(0, 0, 0), (0, 0, 1)], 1, "m", 24).parts["m"])
    side = np.abs(n[:, 2]) < 0.5
    assert np.allclose((pos[side, :2] * n[side, :2]).sum(1), 1, atol=1e-3)


def model():
    pane = face(opening(1, 2, "round"), "glass")
    wall = Node(
        "wall",
        face(rect(6, 4, 3), "stone"),
        Plane.between((0, 0), (6, 0)).matrix,
        up="y",
        kind="wall",
        fact=Fact(Evidence.MEASURED, ("photo",), error=0.03),
    )
    wall.add(*(Node("window", pane, at(x, 1, 0.1), kind="window", up="y") for x in (1, 3, 5)))
    photo = Provenance(source="panoramax", license=License(id="etalab-2.0", attribution="A city"))
    return Model("house", Node("house", None).add(wall), sources={"photo": photo}).paint(
        Material("stone", (0.8, 0.7, 0.6)), Material("glass", (0.1, 0.1, 0.1), 0.05)
    )


def read(data):
    n = struct.unpack("<I", data[12:16])[0]
    return json.loads(data[20 : 20 + n])


def test_glb_shares_meshes_and_carries_evidence():
    doc = read(glb(model()))
    windows = [n for n in doc["nodes"] if n["name"].startswith("window")]
    assert len(windows) == 3 and len({n["mesh"] for n in windows}) == 1
    wall = next(n for n in doc["nodes"] if n["name"] == "wall")
    assert wall["extras"]["agentmap"] == {
        "kind": "wall",
        "evidence": "measured",
        "sources": ["photo"],
        "error_m": 0.03,
    }
    assert doc["asset"]["copyright"] == "A city"
    assert doc["asset"]["extras"]["agentmap"]["sources"]["photo"]["license"]["id"] == "etalab-2.0"


def test_export_refuses_unknown_materials_and_sources():
    m = model()
    m.materials.pop("glass")
    m.sources.clear()
    with pytest.raises(AgentMapError, match="glass.*|photo"):
        glb(m)


def test_render_sees_the_right_part_at_the_right_distance():
    scene = Scene(model())
    f = scene.render(Pose((3, -10, 2), 0, 0, 0, 200, 100, hfov=60))
    assert f.names[f.part[50, 100]] == "window"
    assert f.depth[50, 100] == pytest.approx(9.9, abs=0.02)
    assert f.part[2, 2] == -1 and np.isinf(f.depth[2, 2])
    full = scene.render(Pose((3, -10, 2), 0, 0, 0, 400, 200, Projection.EQUIRECTANGULAR))
    assert full.names[full.part[100, 200]] == "window"


def test_level_finds_the_tilt_of_a_camera():
    from dataclasses import replace

    from agentmap.forge.align import level, resect

    wall = Node("wall", face(rect(40, 12), "stone"), Plane.between((-20, 8), (20, 8)).matrix, up="y")
    pane = box((1, 0.2, 2), "glass")
    wall_z = [Node("window", pane, at(x, 7.95, z)) for x in range(-14, 15, 3) for z in (1, 4, 7)]
    m = Model("street", Node("street").add(wall, *wall_z)).paint(
        Material("stone", (0.8, 0.7, 0.6)), Material("glass", (0.1, 0.1, 0.1), 0.9)
    )
    true = Pose((0, 0, 2), 0, 1.5, -2.0, 980, 630, hfov=80)
    photo = Scene(m).render(true, sky_rays=2).color
    fit = level(Shot(replace(true, pitch=0.0, roll=0.0), _pixels=photo))
    assert fit.pose.pitch == pytest.approx(1.5, abs=0.15) and fit.pose.roll == pytest.approx(-2, abs=0.15)

    points = np.array([[x, 8, z] for x in (-6, 0, 5) for z in (0.5, 6.0)])
    px, _ = true.project(points)
    px[2] += 210  # one wrong pair
    start = replace(true, position=(0.4, -0.3, 2.2), heading=2.0, pitch=0.0, roll=0.0)
    found = resect(start, px, points)
    assert np.allclose(found.pose.position, true.position, atol=0.15) and found.used == 5


def test_placing_an_element_cuts_the_wall_and_shares_its_mesh():
    from agentmap.forge.elements import window
    from agentmap.forge.facade import Facade

    f = Facade.box(10, 4, "stone").place(window(1, 2, "round", reveal=0.3), [2, 5, 8], 1)
    front = f.node()
    v = front.geo.parts["stone"].v
    tri = v[front.geo.parts["stone"].f]
    flat = np.abs(tri[..., 2]).max(1) < 1e-9
    seen = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)[flat].sum() / 2
    assert seen == pytest.approx(40 - 3 * (1.5 + np.pi / 8), rel=0.002)
    assert v[:, 2].min() == pytest.approx(-0.3)
    assert len({id(n.geo) for n in front.children}) == 1


def test_the_louvre_block_builds_clean():
    from agentmap.forge.examples.louvre_block import build

    m = build()
    assert m.check() == []
    info = m.summary()
    assert info["parts"]["window"] == 99 and info["triangles_stored"] < 65_000
    assert m.root.find("chimney").fact.evidence is Evidence.DERIVED


def test_a_render_of_the_shape_alone_agrees_with_the_full_one():
    from test_compare import house

    scene, pose = Scene(house()), Pose((4.5, -9, 1.8), 8, 9, 0.5, 240, 180, hfov=95)
    full, bare = scene.render(pose, sky_rays=0), scene.render(pose, shape_only=True)
    for k in ("depth", "normal", "part", "material"):
        assert np.array_equal(getattr(full, k), getattr(bare, k))
