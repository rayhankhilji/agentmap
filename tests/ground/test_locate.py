"""What a viewer sees, in a plan where every answer is known by construction."""

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, box

from agentmap.core import AgentMapError, Frame, LatLon
from agentmap.ground import around, locate
from agentmap.ground.local import to_world
from agentmap.ground.sources import overture

CENTER = LatLon(lat=52.0, lon=5.0)
FRAME = Frame(origin=CENTER)


def at(x, y):
    lon, lat = to_world(FRAME, x, y)
    return LatLon(lat=float(lat), lon=float(lon))


def world(shape):
    return shapely.transform(shape, lambda p: np.column_stack(to_world(FRAME, p[:, 0], p[:, 1])))


@pytest.fixture
def here(monkeypatch):
    def row(id, shape, **kw):
        return {"id": id, "geometry": world(shape), "sources": [{"dataset": "OpenStreetMap"}], **kw}

    data = {
        "building": [
            row("low", box(-10, 20, 10, 30), height=8.0),
            row("tower", box(-20, 60, 20, 80), height=60.0),
            row("unknown", box(30, -10, 40, 10)),
        ],
        "segment": [
            row("s", LineString([(0, -200), (0, 200)]), subtype="road", names={"primary": "North Street"}),
            row("e", LineString([(-200, -8), (200, -8)]), subtype="road", names={"primary": "East Street"}),
        ],
    }
    monkeypatch.setattr(overture, "read", lambda kind, where, release=None: data[kind])
    monkeypatch.setattr(overture, "latest_release", lambda: "test")
    locate._tile.cache_clear()
    yield around(CENTER, 250)
    locate._tile.cache_clear()


def test_looking_north(here):
    v = here.looking_at(CENTER, heading=0, fov=90, reach=150)
    assert [f.building_id for f in v.facades] == ["low"]  # the tower is hidden behind it on the ground plan
    f = v.facades[0]
    assert f.distance_m == pytest.approx(20, abs=0.1)
    assert f.facing == pytest.approx(180, abs=0.1) and f.angle < 1.5
    # The wall spans atan(10/20) = 26.6 degrees to either side.
    assert f.share_of_view == pytest.approx(2 * 26.565 / 90, abs=0.02)
    assert v.along_street == "North Street" and v.on_street == "North Street"
    assert v.open_share == pytest.approx(1 - f.share_of_view, abs=1e-6)


def test_panorama_sees_both_and_directions_wrap(here):
    v = here.looking_at(CENTER, heading=350, fov=360)
    assert {f.building_id for f in v.facades} == {"low", "unknown"}
    east = next(f for f in v.facades if f.building_id == "unknown")
    assert east.heading == pytest.approx(90, abs=1) and east.facing == pytest.approx(270, abs=0.1)


def test_line_of_sight_uses_heights(here):
    ground = here.line_of_sight(CENTER, at(0, 59.5))
    assert (
        not ground.clear and ground.blocked_by == "low" and ground.blocked_at_m == pytest.approx(20, abs=0.1)
    )
    # To 50 m up on the tower: the ray passes the low roof at 2 + 48 * 20 / 60 = 18 m.
    assert here.line_of_sight(CENTER, at(0, 60), height_b_m=50).clear
    # To 10 m up it passes at 4.7 m, below the 8 m roof.
    assert not here.line_of_sight(CENTER, at(0, 60), height_b_m=10).clear


def test_unknown_height_blocks_at_eye_level_but_is_uncertain_above(here):
    assert here.line_of_sight(CENTER, at(60, 0)).model_dump(include={"clear", "certain"}) == {
        "clear": False,
        "certain": True,
    }
    assert here.line_of_sight(CENTER, at(60, 0), height_b_m=40).certain is False


def test_a_target_on_the_wall_is_visible(here):
    assert here.line_of_sight(CENTER, at(0, 20.0)).clear
    assert here.line_of_sight(CENTER, at(0, 20.5)).clear  # just inside, as map outlines are a little off


def test_position_inside_a_building(here):
    assert here.at(at(0, 25)).id == "low"
    v = here.looking_at(at(0, 25), heading=0, fov=60)
    assert v.inside == "low" and v.facades[0].building_id == "tower"


def test_limits(here):
    with pytest.raises(AgentMapError):
        here.looking_at(at(400, 0), 0)
    with pytest.raises(AgentMapError):
        around(CENTER, 5000)
