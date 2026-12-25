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
TRUE = Pose((4.5, -9, 1.9), 8, 9, 0.5, 1000, 750, hfov=85)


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
        width=1000, height=750, path=ws.write("street", "1.png", buf.getvalue()),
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
    noise = np.random.default_rng(3).integers(0, 255, (75, 100, 3), np.uint8).repeat(10, 0).repeat(10, 1)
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
