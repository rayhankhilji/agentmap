"""Light transport against scenes whose answer is known: a level street and one long wall."""

import numpy as np
import pytest

pytest.importorskip("numba")
pytest.importorskip("cv2")

from agentmap.atmosphere.place import NORTH, overcast
from agentmap.atmosphere.rays import project, rays
from agentmap.atmosphere.trace import FAR, gather, mirror, shine
from agentmap.core import Camera, Projection

EYE, WALL, TALL = 2.0, 10.0, 8.0  # camera height; wall 10 m to the north, 8 m high


@pytest.fixture(scope="module")
def street():
    d = rays(NORTH, 2048, 1024)
    with np.errstate(divide="ignore"):
        ground = np.where(d[..., 2] < 0, -EYE / d[..., 2], FAR)
        wall = np.where(d[..., 1] > 0, WALL / d[..., 1], FAR)
    wall = np.where((wall * d[..., 2] < TALL - EYE) & (wall * d[..., 2] > -EYE), wall, FAR)
    dist = np.minimum(np.minimum(ground, wall), FAR).astype(np.float32)
    thick = np.where(wall < ground, 5.0, 50.0).astype(np.float32)
    return dist, thick


def spots(*xy):
    p = np.array([[[x, y, -EYE] for x, y in xy]], np.float32)
    return p, np.broadcast_to(np.array([0, 0, 1], np.float32), p.shape).copy()


def test_shadow_of_a_wall_has_the_right_length(street):
    # Sun in the north at 45 degrees: the 8 m wall throws an 8 m shadow, from y = 10 to y = 2.
    sun = np.array([[0, 1, 1]], np.float32) / np.sqrt(2)
    p, n = spots(*[(0.0, y) for y in (9.0, 6.0, 2.4, 1.6, -3.0)])
    assert shine(p, n, sun.astype(np.float32), 0.0, *street)[0].tolist() == [0, 0, 0, 1, 1]


def test_open_ground_gets_the_whole_sky_and_the_wall_takes_its_share(street):
    sky = overcast()
    black = np.zeros((64, 128, 3), np.float32)
    p, n = spots((0.0, -400.0), (0.0, 0.0))
    light, opened = gather(p, n, sky, black, *street, 4096, 0)
    assert light[0, 0] == pytest.approx([1, 1, 1], abs=0.02)
    # An endless wall seen up to angle t takes (1 - cos t) / 2 of an even sky.
    t = np.arctan(TALL / WALL)
    assert opened[0, 1] == pytest.approx(1 - (1 - np.cos(t)) / 2, abs=0.02)


def test_still_water_mirrors_the_wall(street):
    sky = np.zeros((64, 128, 3), np.float32) + np.array([0, 0, 1], np.float32)
    wall = np.zeros((64, 128, 3), np.float32) + np.array([1, 0, 0], np.float32)
    p, n = spots((0.0, 5.0), (0.0, 1.0), (0.0, -8.0))
    view = p / np.linalg.norm(p, axis=-1, keepdims=True)
    # Seen from the camera, the reflection at y = 5 climbs 2 m in the next 5 m and meets the wall.
    out = mirror(p, n, view, np.full(p.shape[:2], 0.001, np.float32), sky, wall, *street)
    assert out[0, 0] == pytest.approx([1, 0, 0])
    assert out[0, 1] == pytest.approx([0, 0, 1])
    assert out[0, 2] == pytest.approx([0, 0, 1])


@pytest.mark.parametrize(
    "camera",
    [
        Camera(heading=57, pitch=8, roll=3, hfov=90),
        Camera(heading=300, pitch=-5, projection=Projection.EQUIRECTANGULAR),
    ],
)
def test_pixels_and_directions_are_inverse(camera):
    x, y = project(camera, 64, 32, rays(camera, 64, 32))
    gx, gy = np.meshgrid(np.arange(64), np.arange(32))
    assert np.abs(x - gx).max() < 1e-3
    assert np.abs(y - gy).max() < 1e-3


def test_heading_and_pitch_point_where_they_say():
    d = rays(Camera(heading=90, pitch=30, hfov=60), 3, 3)[1, 1]
    assert d == pytest.approx([np.cos(np.pi / 6), 0, 0.5], abs=1e-6)
    # Roll is positive when the camera's right side goes down.
    d = rays(Camera(heading=0, roll=10, hfov=60), 3, 3)[1, 2]
    assert d[2] < 0
