from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("embreex")

from test_compare import house  # noqa: E402

from agentmap.core import AgentMapError, Camera, Frame, LatLon, License, Provenance, View, Workspace  # noqa: E402
from agentmap.forge.camera import Pose, Shot  # noqa: E402
from agentmap.forge.check import against_views  # noqa: E402
from agentmap.forge.compare import fit_camera  # noqa: E402
from agentmap.forge.glb import save_glb  # noqa: E402
from agentmap.forge.load import load_glb  # noqa: E402
from agentmap.forge.render import Light, Scene  # noqa: E402

ORIGIN = LatLon(lat=48.86, lon=2.341)
TRUE = Pose((4.5, -9, 1.9), 8, 9, 0.5, 720, 540, hfov=85)


@pytest.fixture(scope="module")
def place(tmp_path_factory):
    """A workspace with a model file and one photo of it, whose recorded camera is wrong like a real one's."""
    ws = Workspace(tmp_path_factory.mktemp("ws"))
    model = house()
    model.frame = Frame(origin=ORIGIN)
    save_glb(model, ws.root / "house.glb")
    pixels = Scene(model).render(TRUE, Light(150, 40), sky_rays=4).color
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, "PNG")
    where = model.frame.to_world((4.9, -9.4, 0))
    ws.put("views", View(
        id="street:test:1",
        camera=Camera(position=LatLon(lat=where.lat, lon=where.lon), heading=9.3, pitch=7.6, roll=0, hfov=85,
                      position_error_m=2.0),
        provenance=Provenance(source="test", license=License(id="CC0-1.0")),
        width=720, height=540, path=ws.write("street", "1.png", buf.getvalue()),
    ))  # fmt: skip
    return ws, model, pixels


def test_a_file_comes_back_as_it_was(place):
    ws, model, _ = place
    back = load_glb(ws.root / "house.glb")
    a, b = Scene(model), Scene(back)
    assert np.allclose(a.v.min(0), b.v.min(0), atol=1e-4) and np.allclose(a.v.max(0), b.v.max(0), atol=1e-4)
    assert len(a.f) == len(b.f) and set(a.material_names) == set(b.material_names)
    assert back.frame.origin.lat == ORIGIN.lat
    pa, pb = (s.render(TRUE.scaled(300), sky_rays=0).color.astype(int) for s in (a, b))
    assert np.abs(pa - pb).mean() < 0.5
    east = Scene(load_glb(ws.root / "house.glb", turn=90))  # what faced north now faces east
    assert np.allclose(east.v.max(0)[1], -a.v.min(0)[0], atol=1e-3)


def test_a_model_is_compared_from_the_recorded_view(place):
    ws, _, _ = place
    got = against_views("house.glb", ["street:test:1"], ws=ws)
    v = got.views[0]
    assert v.camera_found and not got.gaps
    assert [v.camera[k] for k in "xyz"] == pytest.approx(TRUE.position, abs=0.08)
    assert v.camera["heading"] == pytest.approx(8, abs=0.3)
    assert v.miss_cm < 1.5 and got.preview == [v.sheet] and ws.path(v.sheet).exists()


def test_a_photo_of_something_else_does_not_give_numbers(place):
    _, model, _ = place
    noise = np.random.default_rng(3).integers(0, 255, (54, 72, 3), np.uint8).repeat(10, 0).repeat(10, 1)
    _, info = fit_camera(model, Shot(TRUE, _pixels=noise), search=True)
    assert not info["certain"]


def test_one_bay_further_along_is_not_taken_for_the_right_place(place):
    """The windows repeat every 4 m, so from 3 m off the nearest good fit is the wrong bay."""
    _, model, pixels = place
    off = replace(TRUE, position=(7.5, -9, 1.9))
    _, info = fit_camera(model, Shot(off, _pixels=pixels), search=True)
    assert info["rival"] > 1 and not info["certain"]


def test_errors_say_what_is_wrong(place, tmp_path):
    ws, _, _ = place
    with pytest.raises(AgentMapError, match="no view 'nope'"):
        against_views("house.glb", ["nope"], ws=ws)
    (tmp_path / "x.glb").write_bytes(b"not a model at all")
    with pytest.raises(AgentMapError, match="not a binary glTF"):
        load_glb(tmp_path / "x.glb")
    raw = (ws.root / "house.glb").read_bytes()
    (tmp_path / "cut.glb").write_bytes(raw[: len(raw) // 2])
    with pytest.raises(AgentMapError, match="damaged"):
        load_glb(tmp_path / "cut.glb")


def test_one_photo_is_not_enough_to_agree(place):
    from agentmap.forge.check import _verdict
    from agentmap.forge.tools import ViewComparison

    ws, model, _ = place
    got = against_views("house.glb", ["street:test:1"], ws=ws)
    assert got.verdict == "cannot tell" and got.views[0].speaks_for and "wrong models have passed" in got.why
    here = ws.all("views", View)[0]
    where = model.frame.to_world((9, -9, 0))
    there = here.model_copy(update={"camera": here.camera.model_copy(update={"position": where})})
    good = ViewComparison(view="a", camera_found=True, speaks_for=True)
    bad = ViewComparison(view="b", camera_found=True, contradicts=["roof 3 m too high"])
    assert _verdict([good, good], [here, here], model.frame)[0] == "cannot tell"  # twice from one place
    assert _verdict([good, good], [here, there], model.frame)[0] == "agrees"
    assert _verdict([good, good, bad], [here, there, here], model.frame)[0] == "contradicts"


def test_a_wrongly_recorded_heading_is_searched_for(place):
    ws, _, _ = place
    view = ws.all("views", View)[0]
    turned = view.model_copy(
        update={"id": "turned", "camera": view.camera.model_copy(update={"heading": 18.5})}
    )
    v = against_views("house.glb", [turned], ws=ws).views[0]
    assert v.camera_found and v.camera["heading"] == pytest.approx(8, abs=0.4)
    assert v.camera_moved["heading"] == pytest.approx(-10.5, abs=0.5)


def test_what_a_model_file_calls_assumed_is_in_the_answer(place, tmp_path):
    from agentmap.core import Evidence
    from agentmap.forge.scene import Fact, Material

    ws, _, _ = place
    model = house()
    model.frame = Frame(origin=ORIGIN)
    model.paint(Material("glass", (0.1, 0.12, 0.15), 0.1, fact=Fact(Evidence.ASSUMED, (), "colour made up")))
    save_glb(model, ws.root / "guessed.glb")
    assert against_views("guessed.glb", ["street:test:1"], ws=ws).made_up == ["glass: colour made up"]


def test_metal_and_roughness_pictures_are_read(tmp_path):
    from agentmap.forge.ops import box
    from agentmap.forge.scene import Material, Model, Node

    orm = np.full((8, 8, 3), (255, 204, 0), np.uint8)
    normal = np.full((8, 8, 3), (128, 128, 255), np.uint8)
    model = Model("m", Node("m", box((1, 1, 1), "plaster")))
    model.paint(Material("plaster", (0.8, 0.8, 0.8), orm=orm, normal=normal))
    back = load_glb(save_glb(model, tmp_path / "m.glb")).materials["plaster"]
    assert back.metallic < 0.01 and back.roughness == pytest.approx(0.8, abs=0.01)
    assert b'"TANGENT"' in (tmp_path / "m.glb").read_bytes()


def test_solved_cameras_become_shots(place):
    from agentmap.forge.camera import solved
    from agentmap.recon.scene import CameraFit

    ws, _, _ = place
    for width, model, params in (
        (720, "SIMPLE_RADIAL", [196.4, 180, 135, 0.02]),
        (4000, "EQUIRECTANGULAR", []),
    ):
        fit = CameraFit(view_id="a", path="files/street/1.png", width=width, height=width * 3 // 4, model=model,
                        params=params, solved_width=360, rotation=TRUE.rotation.tolist(), centre=list(TRUE.position),
                        points=9, reprojection_error=0.5)  # fmt: skip
        pose = solved(type("Scene", (), {"cameras": [fit]}), ws)["a"].pose
        assert np.allclose(pose.rotation, TRUE.rotation) and np.allclose(pose.position, TRUE.position)
