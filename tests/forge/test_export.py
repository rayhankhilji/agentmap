"""Packages for engines and tools. The house measures 10 x 6 x 4 m, its door looks south, a red post stands east."""

import json
import struct

import numpy as np
import pytest

pytest.importorskip("embreex")
pytest.importorskip("fast_simplification")

from agentmap.core import AgentMapError, Evidence, Frame, LatLon, License, Provenance  # noqa: E402
from agentmap.forge.geo import Geo  # noqa: E402
from agentmap.forge.ops import bar, box, extrude, face, sweep, tube  # noqa: E402
from agentmap.forge.plane import Plane  # noqa: E402
from agentmap.forge.scene import Fact, Material, Model, Node, at  # noqa: E402
from agentmap.forge.shape import moulding, offset, opening, rect  # noqa: E402

W, D, H, T = 10.0, 6.0, 4.0, 0.3


def bricks():
    rng = np.random.default_rng(1)
    img = np.empty((150, 300, 3), np.uint8)
    img[:] = (190, 176, 150)
    height = np.zeros((150, 300))
    for row in range(5):
        for k in range(-1, 4):
            x = k * 100 + (50 if row % 2 else 0)
            a, b = max(0, x + 3), min(300, x + 97)
            if a < b:
                img[row * 30 + 3 : row * 30 + 27, a:b] = np.array((176, 92, 66)) + rng.integers(-18, 18)
                height[row * 30 + 3 : row * 30 + 27, a:b] = 1
    gy, gx = np.gradient(height)
    n = np.stack([-gx, gy, np.ones_like(gx)], -1)
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    orm = np.stack([200 + 55 * height, 230 - 40 * height, 0 * height], -1).astype(np.uint8)
    return img, ((n * 0.5 + 0.5) * 255).astype(np.uint8), orm


def window():
    o = opening(1.0, 1.6, "segmental", 0.18)
    frame = extrude(o, -0.22, -0.14, "paint", [offset(o, -0.07)], bottom=False)
    cross = bar(-0.025, 0.025, 0.05, 1.55, -0.2, -0.13, "paint") + bar(
        -0.45, 0.45, 1.0, 1.05, -0.2, -0.13, "paint"
    )
    return Geo.join([frame, cross, face(offset(o, -0.05), "glass", z=-0.18)])


def house():
    """Walls with openings, twelve instanced windows, a door, a cornice, a balcony railing, a textured wall."""
    img, normal, orm = bricks()
    pane, hole = window(), opening(1.0, 1.6, "segmental", 0.18)
    root = Node("house", kind="building", fact=Fact(Evidence.MEASURED, ("survey",), error=0.05))
    for name, a, b, xs, door in (
        ("south", (0, 0), (W, 0), (1.2, 2.9, 7.1, 8.8), 5.0),
        ("east", (W, T), (W, D - T), (1.3, 4.1), None),
        ("north", (W, D), (0, D), (1.2, 3.7, 6.3, 8.8), None),
        ("west", (0, D - T), (0, T), (1.3, 4.1), None),
    ):
        holes = [hole + (x, 1.0) for x in xs]
        length = np.hypot(b[0] - a[0], b[1] - a[1])
        if door:
            holes.append(rect(1.2, 2.3, door, 0.02))
        wall = Node(
            f"wall {name}",
            extrude([(0, 0), (length, 0), (length, H), (0, H)], -T, 0, "brick", holes),
            Plane.between(a, b).matrix,
            kind="wall",
            up="y",
        )
        for x in xs:
            wall.add(Node("window", pane, at(x, 1.0, 0), kind="window", up="y"))
        if door:
            wall.add(
                Node("door", bar(-0.6, 0.6, 0, 2.3, -0.2, -0.14, "wood"), at(door, 0.02), kind="door", up="y")
            )
        root.add(wall)
    ring = [(0, 0), (W, 0), (W, D), (0, D)]
    profile = moulding(("line", 0.05, 0), ("ovolo", 0.1, 0.12), ("line", 0.04, 0), ("cyma", 0.12, 0.16))
    root.add(Node("cornice", sweep(ring, profile, "stone", closed=True), at(z=H - 0.32), kind="cornice"))
    root.add(Node("roof", box((W - 0.6, D - 0.6, 0.2), "stone", (W / 2, D / 2, H - 0.3)), kind="roof"))
    bars = [tube([(x, 0, 0), (x, 0, 0.9)], 0.01, "iron", 8) for x in np.arange(-0.8, 0.81, 0.1)]
    rails = [tube([(-0.85, 0, z), (0.85, 0, z)], 0.015, "iron", 8) for z in (0.05, 0.9)]
    rail = Node("railing", Geo.join(bars + rails), at(1.2, -0.12, 0.9), kind="railing")
    root.add(rail)
    fact = Fact(Evidence.ASSUMED, note="marks east")
    post = Node("post", box((0.5, 0.5, 2.0), "red", (W + 2, D / 2, 0)), kind="marker", fact=fact)
    survey = Provenance(
        source="survey",
        url="https://example.org",
        license=License(
            id="ODbL-1.0", attribution="(c) Example contributors", share_alike=True, commercial=True
        ),
    )
    return Model(
        "Test house",
        Node("place").add(root, post),
        sources={"survey": survey},
        frame=Frame(origin=LatLon(lat=48.86, lon=2.34, alt=40)),
    ).paint(
        Material("brick", texture=img, normal=normal, orm=orm, size=(0.75, 0.375)),
        Material("paint", (0.93, 0.92, 0.88), 0.5),
        Material("glass", (0.12, 0.16, 0.2), 0.05),
        Material("wood", (0.25, 0.36, 0.28), 0.6),
        Material("stone", (0.8, 0.77, 0.7), 0.85),
        Material("iron", (0.05, 0.05, 0.06), 0.5, 1.0),
        Material("red", (0.85, 0.08, 0.05), 0.6),
    )


@pytest.fixture(autouse=True, scope="module")
def simplified_once():
    """All targets simplify the same house in the same way, so do that once; every target still writes it."""
    from agentmap.forge import export as module

    real, done = module.reduce, {}

    def reduce(model, error, *rest):
        if model.name != "Test house":
            return real(model, error, *rest)
        if error not in done:
            done[error] = real(model, error, *rest)
        return done[error]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, "reduce", reduce)
        yield


def corners(path):
    from agentmap.forge.load import load_glb

    b = load_glb(path).flat().bounds
    return np.round(b, 2)


def test_glb_levels_get_lighter_and_keep_their_size(tmp_path):
    from agentmap.forge.export import export

    model = house()
    got = export(model, tmp_path, "gltf")
    assert json.loads((tmp_path / "manifest.json").read_text())["files"] == got["files"]
    for f in got["files"]:
        assert (tmp_path / f["file"]).stat().st_size == f["bytes"]
    levels = [f["file"] for f in got["files"] if f["role"].startswith("LOD")]
    assert len(levels) == 3
    triangles = [level["triangles"] for level in got["lods"]]
    assert triangles == sorted(triangles, reverse=True) and triangles[2] < triangles[0] / 3
    true = model.flat().bounds
    for name, error in zip(levels, (0.0, 0.02, 0.1), strict=True):
        assert np.allclose(corners(tmp_path / name), true, atol=error + 0.011)
    far = [level["from_distance_m"] for level in got["lods"][1:]]
    assert 0 < far[0] < far[1]


def test_collision_shapes_surround_the_model(tmp_path):
    from scipy.spatial import ConvexHull

    from agentmap.forge.export import export
    from agentmap.forge.load import load_glb

    export(house(), tmp_path, "gltf")
    shapes = load_glb(tmp_path / "Test_house_collision.glb")
    assert np.allclose(shapes.flat().bounds, house().flat().bounds, atol=0.15)
    checked = 0
    for node, _, _ in shapes.root.walk():
        if node.geo:
            v = np.concatenate([p.v for p in node.geo.parts.values()])
            hull = ConvexHull(v, qhull_options="QJ")
            assert (hull.equations[:, :3] @ v.T + hull.equations[:, 3:]).max() < 1e-3
            assert len(hull.vertices) >= 0.9 * len(
                np.unique(v.round(4), axis=0)
            )  # every corner is on the hull
            checked += 1
    assert checked > 10


@pytest.mark.parametrize("target", ["unreal", "unity"])
def test_fbx_files_have_the_binary_header(tmp_path, target):
    from agentmap.forge.export import export

    got = export(house(), tmp_path, target)
    files = [f["file"] for f in got["files"] if f["file"].endswith(".fbx")]
    assert files
    for f in files:
        raw = (tmp_path / f).read_bytes()
        assert raw.startswith(b"Kaydara FBX Binary  \0\x1a\0") and struct.unpack("<I", raw[23:27])[0] == 7400


def test_drawings_are_in_metres_and_pass_the_audit(tmp_path):
    ezdxf = pytest.importorskip("ezdxf")
    from agentmap.forge.export import export

    export(house(), tmp_path, "cad")
    drawings = sorted(tmp_path.glob("*.dxf"))
    assert len(drawings) == 6
    for path in drawings:
        doc = ezdxf.readfile(path)
        assert not doc.audit().errors and len(doc.modelspace()) and doc.units == ezdxf.units.M
    ifc = (tmp_path / "Test_house.ifc").read_text()
    assert ifc.startswith("ISO-10303-21;") and "IFC4" in ifc and "IFCWALL" in ifc


def test_everything_names_its_sources(tmp_path):
    from agentmap.forge.export import TARGETS, export

    for target in ("godot", "blender", "three", "obj"):
        assert target in TARGETS
        export(house(), tmp_path / target, target)
        assert "survey" in (tmp_path / target / "CREDITS.txt").read_text()
    with pytest.raises(AgentMapError):
        export(house(), tmp_path, "paper")


def test_pictures_copied_into_textures_are_named_with_parts_and_terms(tmp_path):
    import numpy as np

    from agentmap.core import License, Provenance
    from agentmap.forge.export import export
    from agentmap.forge.glb import save_glb
    from agentmap.forge.load import load_glb
    from agentmap.forge.ops import box
    from agentmap.forge.scene import Material, Model, Node

    def source(name, id, alike):
        lic = License(id=id, attribution=f"by {name}", share_alike=alike)
        return Provenance(source=name, source_id=name, license=lic)

    root = Node(
        "house", children=[Node("wall", box((1, 1, 1), "stone")), Node("door", box((1, 1, 1), "wood"))]
    )
    pixels = np.full((8, 8, 3), 120, np.uint8)
    model = Model("house", root).paint(
        Material("stone", texture=pixels, pictures=("street",)), Material("wood", (0.4, 0.2, 0.1))
    )
    model.sources = {
        "street": source("street", "CC-BY-SA-4.0", True),
        "laser": source("laser", "etalab-2.0", False),
    }
    back = load_glb(save_glb(model, tmp_path / "a.glb"))
    (copied,) = back.copied_pictures()
    assert copied["picture"] == "street" and copied["share_alike"] and copied["attribution"] == "by street"
    assert copied["materials"] == ["stone"] and copied["parts"] == ["wall"]
    export(model, tmp_path / "out", "gltf")
    text = (tmp_path / "out" / "CREDITS.txt").read_text()
    head, every = text.split("All sources")
    assert "street | CC-BY-SA-4.0, share-alike | by street" in head and "on parts: wall" in head
    assert "laser | " not in head and "laser" in every
    model.sources.pop("street")
    assert any("holds pixels of 'street'" in p for p in model.check())


def test_the_example_becomes_a_file_with_one_command(tmp_path, monkeypatch, capsys):
    from agentmap.forge.examples import louvre_block
    from agentmap.forge.load import load_glb

    out = tmp_path / "block.glb"
    monkeypatch.setattr("sys.argv", ["louvre_block", str(out)])
    louvre_block.main()
    assert "block.glb" in capsys.readouterr().out
    model = load_glb(out)
    assert {c["picture"] for c in model.copied_pictures()} == {
        i[:4] for i in louvre_block.PANORAMAS + louvre_block.VIEWS
    }
    assert not model.check()


def test_published_meshes_with_many_pictures_become_one_file(tmp_path):
    from types import SimpleNamespace

    from agentmap.forge.glb import save_glb
    from agentmap.forge.load import from_meshes, load_glb

    rng = np.random.default_rng(0)
    square, faces = (
        np.array([[0, 0, 0], [4, 0, 0], [4, 0, 3], [0, 0, 3]], float),
        np.array([[0, 1, 2], [0, 2, 3]]),
    )
    uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float)  # v down from the top of the picture
    meshes = [
        SimpleNamespace(
            xyz=square + (5 * i, 0, 0), faces=faces, uv=uv, image=rng.integers(0, 255, (16, 32, 3), np.uint8)
        )
        for i in range(60)
    ]
    top = np.zeros((64, 64, 3), np.uint8)
    top[:32] = 255  # the upper half of the picture is white
    meshes[0].image = top
    meshes += [
        SimpleNamespace(xyz=square + (0, 5 + i, 0), faces=faces, color=(200, 10, 10)) for i in range(2)
    ]
    lic = License(id="CC-BY-SA-4.0", attribution="City", share_alike=True)
    model = from_meshes(
        "city", meshes, Frame(origin=LatLon(lat=1, lon=2)), Provenance(source="city", license=lic)
    )
    back = load_glb(save_glb(model, tmp_path / "city.glb"))
    assert np.allclose(back.flat().bounds, model.flat().bounds, atol=1e-4)
    assert len(back.materials) == 61
    (copied,) = back.copied_pictures()
    assert copied["share_alike"] and len(copied["materials"]) == 60

    pytest.importorskip("embreex")
    from agentmap.forge.camera import Pose
    from agentmap.forge.render import Scene

    seen = Scene(back).render(Pose((2, -4, 1.5), 0, 0, 0, 80, 60, hfov=50), sky_rays=4).color
    assert seen[10:25, 30:50].mean() > 120 > 60 > seen[36:50, 30:50].mean()
