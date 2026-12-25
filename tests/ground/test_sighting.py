"""A wall 20 m north of the camera and 12 m high, projected here, must come back with its height and its name."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from agentmap.core import AgentMapError, Camera, Frame, LatLon, License, Provenance, View, Workspace
from agentmap.ground import sighting
from agentmap.ground.locate import Outline, Surroundings
from agentmap.ground.model import Polygon
from agentmap.ground.photo import Photo

HERE = LatLon(lat=52.0, lon=5.0)
MADE = Provenance(source="test", license=License(id="CC-BY-4.0", attribution="somebody"))
W, H, FOV, PITCH = 1400, 1050, 90, 15


def square(id, x0, y0, x1, y1):
    ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return Outline(id=id, polygons=[Polygon(outer=ring)], ring=[], provenance=MADE)


@pytest.fixture
def around(monkeypatch):
    # The level is known here; finding it in a picture is tested in test_photo.
    def level(self, image):
        cov = self.cov.copy()
        cov[1:3, 1:3] = np.eye(2) * 0.3**2
        return SimpleNamespace(photo=Photo(**{**self.__dict__, "cov": cov}))

    monkeypatch.setattr(Photo, "level", level)
    near, far = square("near", -15, 20, 15, 30), square("far", -40, 80, 40, 90)
    return Surroundings(
        frame=Frame(origin=HERE), radius_m=300, buildings=[near, far], streets=[], licenses=[]
    )


def view(heading=0.0):
    camera = Camera(position=HERE, position_error_m=2, heading=heading, pitch=PITCH, roll=0, hfov=FOV)
    return View(id="street:test:1", camera=camera, provenance=MADE, width=W, height=H)


def pixel(distance, z, lens=2.1):
    """Straight ahead of a camera that looks north and up."""
    a = math.atan2(z - lens, distance) - math.radians(PITCH)
    return W / 2, H / 2 - W / 2 / math.tan(math.radians(FOV / 2)) * math.tan(a)


def test_the_height_and_the_building_come_back(around):
    q = sighting.height_in_view(view(), pixel(20, 12), pixel(20, 0), None, around)
    assert q.id == "near/height/street:test:1" and abs(q.value - 12) < 1
    assert q.range95[0] < 12 < q.range95[1] and 1 <= q.error < 3
    assert q.provenance.license.attribution == "somebody" and q.provenance.parents == ["street:test:1"]
    assert abs(around.frame.to_local(q.line[1])[1] - 20) < 1.5


def test_the_foot_tells_the_near_wall_from_the_far_one(around):
    around.buildings[0] = square("near", -15, 200, 15, 210)
    around.buildings[1] = square("far", -40, 40, 40, 50)
    around._edges = None
    q = sighting.height_in_view(view(), pixel(40, 25), pixel(40, 0), None, around)
    assert q.id.startswith("far/") and q.range95[0] < 25 < q.range95[1]


def test_a_foot_too_far_off_to_place_is_refused(around):
    around.buildings[0] = square("near", -15, 200, 15, 210)
    around._edges = None
    with pytest.raises(AgentMapError, match="cannot tell the height"):
        sighting.height_in_view(view(), pixel(80, 30), pixel(80, 0), None, around)


def test_a_wall_that_is_not_on_the_map_gives_no_height(around):
    with pytest.raises(AgentMapError, match="no wall on the map fits"):
        sighting.height_in_view(view(), pixel(7, 8), pixel(7, 0), None, around)


def test_a_range_too_wide_to_use_is_refused(around, monkeypatch):
    monkeypatch.setattr(sighting, "VAGUE", 1.2)
    with pytest.raises(AgentMapError, match="cannot tell the height: anything from"):
        sighting.height_in_view(view(), pixel(20, 12), pixel(20, 0), None, around)


def test_pixels_in_the_wrong_order_are_refused(around):
    with pytest.raises(AgentMapError, match="higher in the picture"):
        sighting.height_in_view(view(), pixel(20, 0), pixel(20, 12), None, around)


def test_the_tool_keeps_what_it_read(around, monkeypatch, tmp_path):
    from agentmap.ground import tools

    monkeypatch.setenv("AGENTMAP_HOME", str(tmp_path))
    monkeypatch.setattr("agentmap.ground.locate.around", lambda *_: around)
    ws = Workspace()
    (tmp_path / "p.png").write_bytes(b"")
    Image.new("RGB", (W, H)).save(tmp_path / "p.png")
    for id in ("street:test:1", "street:test:2"):
        ws.put("views", view().model_copy(update={"path": "p.png", "id": id}))
        got = tools.height_from_view(id, list(pixel(20, 12)), list(pixel(20, 0)))
    assert got.building_id == "near" and got.map_says == "unknown" and "2 pictures" in got.all_views
    assert len((tmp_path / "records" / "sightings.jsonl").read_text().splitlines()) == 2
