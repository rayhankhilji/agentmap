"""Offline only: the answers here are made by hand from the documentation, not recorded."""

import math
import os
import struct

import httpx
import numpy as np
import pytest

from agentmap.core import AgentMapError, LatLon, Projection
from agentmap.street import mvt
from agentmap.street.net import Net
from agentmap.street.sources.base import Area
from agentmap.street.sources.mapillary import HOUR, ZOOM, Mapillary, hfov, pose

TOKEN = "MLY|not|real"
AREA = Area(center=LatLon(lat=25.3575, lon=55.3880), radius_m=50)
ITEM = {
    "id": "101",
    "geometry": {"type": "Point", "coordinates": [55.3881, 25.3576]},
    "computed_geometry": {"type": "Point", "coordinates": [55.3880, 25.3575]},
    "altitude": 9.0,
    "computed_altitude": 4.5,
    "compass_angle": 80.0,
    "computed_compass_angle": 88.0,
    "camera_type": "perspective",
    "camera_parameters": [0.5, 0.01, 0.0],
    "exif_orientation": 1,
    "width": 4000,
    "height": 3000,
    "is_pano": False,
    "captured_at": 1_700_000_000_000,
    "sequence": "abc",
    "creator": {"username": "someone", "id": "1"},
    "make": "Maker",
    "model": "Model",
    "quality_score": 0.8,
    "thumb_256_url": "https://images.example/256?sig",
    "thumb_1024_url": "https://images.example/1024?sig",
    "thumb_2048_url": "https://images.example/2048?sig",
    "thumb_original_url": "https://images.example/original?sig",
}


def rotation_vector(heading, pitch, roll):
    """World-to-camera angle-axis, built from the camera's axes and not from the code under test."""
    h, p, r = map(math.radians, (heading, pitch, roll))
    forward = np.array([math.sin(h) * math.cos(p), math.cos(h) * math.cos(p), math.sin(p)])
    level_right = np.array([math.cos(h), -math.sin(h), 0])
    level_up = np.cross(level_right, forward)
    right = math.cos(r) * level_right - math.sin(r) * level_up  # clockwise: the right side goes down
    m = np.array([right, np.cross(forward, right), forward])
    angle = math.acos((np.trace(m) - 1) / 2)
    axis = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]]) / (2 * math.sin(angle))
    return list(axis * angle)


def key(field, kind):
    return bytes([field << 3 | kind])


def chunk(field, data):
    assert len(data) < 128
    return key(field, 2) + bytes([len(data)]) + data


def tile(properties, px, py):
    """A vector tile with one point in the layer `image`."""
    out = chunk(1, b"image")
    values, tags = b"", b""
    for i, (name, value) in enumerate(properties.items()):
        out += chunk(3, name.encode())
        if isinstance(value, bool):
            values += chunk(4, key(7, 0) + bytes([value]))
        elif isinstance(value, str):
            values += chunk(4, chunk(1, value.encode()))
        else:
            values += chunk(4, key(3, 1) + struct.pack("<d", value))
        tags += bytes([i, i])

    def varint(n):
        return bytes([n & 127 | 128]) + varint(n >> 7) if n > 127 else bytes([n])

    geometry = bytes([9]) + varint(px * 2) + varint(py * 2)
    out += values + chunk(2, chunk(2, tags) + key(3, 0) + b"\x01" + chunk(4, geometry))
    size = varint(len(out))
    return key(3, 2) + size + out


def source(tmp_path, handler):
    return Mapillary(Net(root=tmp_path, transport=httpx.MockTransport(handler)))


@pytest.fixture
def token(monkeypatch):
    monkeypatch.setenv("MAPILLARY_TOKEN", TOKEN)


def detail(tmp_path, **changes):
    item = {k: v for k, v in (ITEM | changes).items() if v is not None}
    mly = source(tmp_path, lambda r: httpx.Response(200, json={"data": [item]}))
    return mly.detail([mly._from_tile({"id": 101}, AREA.center)])[0]


def test_without_a_token_nothing_is_asked(tmp_path, monkeypatch):
    monkeypatch.delenv("MAPILLARY_TOKEN", raising=False)

    def handler(request):
        raise AssertionError("asked")

    mly = source(tmp_path, handler)
    found = mly.index(AREA)
    assert found.views == [] and not found.complete
    assert "MAPILLARY_TOKEN" in found.problem and "mapillary.com/dashboard/developers" in found.problem
    with pytest.raises(AgentMapError, match="MAPILLARY_TOKEN"):
        mly.detail([mly._from_tile({"id": 1}, AREA.center)])


def test_index_reads_the_image_layer(tmp_path, token):
    x, y = mvt.tile_of(AREA.center.lat, AREA.center.lon, ZOOM)
    fx = (AREA.center.lon + 180) / 360 * 2**ZOOM - x
    lat = math.asinh(math.tan(math.radians(AREA.center.lat)))
    fy = (1 - lat / math.pi) / 2 * 2**ZOOM - y
    properties = {
        "id": "101",
        "captured_at": 1.7e12,
        "compass_angle": 80.0,
        "is_pano": True,
        "sequence_id": "abc",
    }
    data = tile(properties, round(fx * 4096), round(fy * 4096))
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, content=data)

    found = source(tmp_path, handler).index(AREA)
    assert [v.id for v in found.views] == ["mapillary:101"]
    v = found.views[0]
    assert v.camera.heading == 80 and v.camera.projection == Projection.EQUIRECTANGULAR
    assert v.extra["sequence"] == "abc" and v.provenance.captured_at.year == 2023
    assert seen[0].headers["authorization"] == f"OAuth {TOKEN}"
    assert seen[0].url.path == f"/maps/vtp/mly1_public/2/14/{x}/{y}"


def test_the_token_stays_in_the_header(tmp_path, token):
    def handler(request):
        assert TOKEN not in str(request.url) and "access_token" not in str(request.url)
        assert request.headers["authorization"] == f"OAuth {TOKEN}"
        if request.url.host.startswith("graph"):
            return httpx.Response(200, json={"data": [ITEM]})
        return httpx.Response(403, text=f"bad token {TOKEN}")

    mly = source(tmp_path, handler)
    with pytest.raises(AgentMapError) as error:
        mly.index(AREA)
    assert TOKEN not in str(error.value)
    view = mly.detail([mly._from_tile({"id": 101}, AREA.center)])[0]
    assert TOKEN not in view.model_dump_json()
    files = [f for f in tmp_path.rglob("*") if f.is_file()]
    assert files and all(TOKEN.encode() not in f.read_bytes() and TOKEN not in str(f) for f in files)


def test_detail(tmp_path, token):
    v = detail(tmp_path, computed_rotation=rotation_vector(90, 5, -3))
    assert (v.camera.position.lon, v.camera.position.lat) == (55.3880, 25.3575)
    assert v.camera.position.alt is None and v.extra["altitude_msl"] == 4.5
    assert (v.camera.heading, v.camera.pitch, v.camera.roll) == pytest.approx((90, 5, -3))
    assert v.camera.hfov == pytest.approx(90)
    assert [r["width"] for r in v.extra["renditions"]] == [256, 1024, 2048, 4000]
    assert v.provenance.license.attribution == "someone, via Mapillary"
    assert v.extra["camera_model"] == "Maker Model"


def test_detail_without_reconstruction_knows_less(tmp_path, token):
    missing = dict.fromkeys(("computed_geometry", "computed_compass_angle", "camera_parameters", "creator"))
    v = detail(tmp_path, **missing)
    assert v.camera.position.lat == 25.3576
    assert v.camera.heading == 80 and v.camera.pitch is None and v.camera.roll is None
    assert v.camera.hfov is None


def test_detail_of_a_picture_stored_sideways(tmp_path, token):
    # Held upright, stored with orientation 6: the sensor's right side points down, its top to the right.
    sensor = rotation_vector(40, 0, 90)
    v = detail(tmp_path, computed_rotation=sensor, exif_orientation=6)
    assert (v.width, v.height) == (3000, 4000)
    assert (v.camera.heading, v.camera.pitch, v.camera.roll) == pytest.approx((40, 0, 0), abs=1e-6)
    assert v.camera.hfov == pytest.approx(2 * math.degrees(math.atan(0.75)))


def test_missing_pictures_are_left_out_and_answers_expire(tmp_path, token):
    calls = []

    def handler(request):
        calls.append(request.url.params["image_ids"])
        return httpx.Response(200, json={"data": [ITEM]})

    mly = source(tmp_path, handler)
    views = [mly._from_tile({"id": i}, AREA.center) for i in (102, 101)]
    assert [v.id for v in mly.detail(views)] == ["mapillary:101"]
    mly.detail(views)
    assert calls == ["101,102"]
    for f in (f for f in tmp_path.rglob("*") if f.is_file()):
        old = f.stat().st_mtime - HOUR - 1
        os.utime(f, (old, old))
    mly.detail(views)
    assert len(calls) == 2


@pytest.mark.parametrize(
    ("vector", "expected"),
    [
        # A camera at rest looks along its z axis, straight up in the world. A quarter turn about east brings
        # the view to the horizon, facing north.
        ((math.pi / 2, 0, 0), (0, 0, 0)),
        # Less of that turn leaves it looking above the horizon, more of it below.
        ((math.radians(80), 0, 0), (0, 10, 0)),
        ((math.radians(100), 0, 0), (0, -10, 0)),
        # The rows of the matrix are the camera's right, down and forward: south, down, east. By hand, that is
        # a third of a turn about (1, -1, 1).
        (
            (2 * math.pi / 3 / math.sqrt(3), -2 * math.pi / 3 / math.sqrt(3), 2 * math.pi / 3 / math.sqrt(3)),
            (90, 0, 0),
        ),
    ],
)
def test_pose_by_hand(vector, expected):
    heading, pitch, roll = pose(vector)
    assert (heading + 180) % 360 - 180 == pytest.approx(expected[0], abs=1e-9)
    assert (pitch, roll) == pytest.approx(expected[1:], abs=1e-9)


@pytest.mark.parametrize("angles", [(10, 0, 0), (200, 20, 0), (300, -15, 12), (135, 5, -100), (359, 80, 30)])
def test_pose_round_trip(angles):
    assert pose(rotation_vector(*angles)) == pytest.approx(angles)


def test_pose_is_unknown_looking_straight_up():
    assert pose((0, 0, 0)) is None


def test_field_of_view():
    assert hfov(Projection.PERSPECTIVE, [0.5, 0, 0], 4000, 3000) == pytest.approx(90)
    assert hfov(Projection.FISHEYE, [0.5, 0, 0], 4000, 3000) == pytest.approx(math.degrees(2))
    assert hfov(Projection.EQUIRECTANGULAR, [], 8000, 4000) == 360
    assert hfov(Projection.PERSPECTIVE, [], 4000, 3000) is None
