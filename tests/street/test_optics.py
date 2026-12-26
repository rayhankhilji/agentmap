import math

import numpy as np
import pytest
from PIL import Image

from agentmap.core import AgentMapError, Camera, Projection
from agentmap.street import optics


@pytest.mark.parametrize("pose", [(0, 0, 0), (10, 20, 5), (300, -70, -100), (179.5, 45, 30)])
def test_angles_undo_rotation(pose):
    assert optics.angles(optics.rotation(*pose)) == pytest.approx(pose, abs=1e-9)


def test_axes_follow_the_conventions():
    right, up, forward = optics.rotation(90)  # looking east
    assert forward == pytest.approx([1, 0, 0]) and right == pytest.approx([0, -1, 0])
    assert optics.rotation(0, pitch=30)[2][2] > 0  # pitch up looks up
    assert optics.rotation(0, roll=10)[0][2] < 0  # turned clockwise, the right side dips


def panorama(camera: Camera, width: int = 2048) -> Image.Image:
    """A synthetic world painted by direction: red = east, green = north, blue = up. Smooth, so any error in
    the geometry shows up as an error in colour."""
    lon = ((np.arange(width) + 0.5) / width - 0.5) * 2 * np.pi
    lat = (0.5 - (np.arange(width // 2) + 0.5) / (width // 2)) * np.pi
    lon, lat = np.meshgrid(lon, lat)
    cam = np.stack([np.sin(lon) * np.cos(lat), np.sin(lat), np.cos(lon) * np.cos(lat)], axis=-1)
    world = cam @ optics.camera_rotation(camera)
    return Image.fromarray(np.uint8(np.round(127.5 + 127 * world)))


@pytest.mark.parametrize(
    "look", [(0, 0, 90), (100, 35, 60), (185, -40, 100), (359, 5, 30), (57, 0, 90), (20, 88, 80)]
)
def test_a_view_shows_the_directions_it_claims(look):
    source = Camera(heading=237, pitch=6, roll=-4, projection=Projection.EQUIRECTANGULAR)
    heading, pitch, hfov = look
    rays = optics.view_rays(heading, pitch, hfov, 160, 120)
    view = optics.reproject(panorama(source), source, rays, 160 / hfov)
    truth = 127.5 + 127 * rays / np.linalg.norm(rays, axis=2, keepdims=True)
    assert np.abs(np.asarray(view, float) - truth).max() < 2.5


def test_perspective_sources_are_black_where_they_did_not_look():
    source = Camera(heading=0, hfov=60)
    white = Image.new("RGB", (400, 300), "white")
    rays = optics.view_rays(25, 0, 60, 200, 100)
    view = np.asarray(optics.reproject(white, source, rays, 3.0))
    assert (view[:, 0] == 255).all() and (view[:, -1] == 0).all()


def test_a_wall_is_drawn_to_scale():
    # 10 m north of the camera, 2 cm per pixel: the pixel straight ahead is where 5 m from the left edge is.
    rays = optics.plane_rays(
        np.zeros(3), np.array([-5, 10, 4]), np.array([1, 0, 0]), np.array([0, 0, 1]), 500, 300, 0.02
    )
    assert rays.shape == (300, 500, 3)
    assert rays[200, 250] == pytest.approx([0.01, 10, -0.01], abs=1e-5)


def test_no_heading_is_an_error_not_a_guess():
    with pytest.raises(AgentMapError, match="heading"):
        optics.camera_rotation(Camera())


def test_density():
    assert optics.density(Camera(projection=Projection.EQUIRECTANGULAR), 3600) == 10
    assert optics.density(Camera(hfov=90), 1600) == pytest.approx(800 * math.pi / 180)


def test_the_fast_interpolation_gives_what_the_slow_one_gives(monkeypatch):
    import sys

    from PIL import Image

    noise = np.random.default_rng(1).integers(0, 255, (30, 60, 3), np.uint8)
    image = np.asarray(Image.fromarray(noise).resize((480, 240), Image.Resampling.BICUBIC))
    v, u = np.mgrid[20:200:1.3, -40:500:1.7]
    u[3, 4] = np.nan
    fast = optics.sample(image, u, v, wrap=True).astype(float)
    monkeypatch.setitem(sys.modules, "cv2", None)
    slow = optics.sample(image, u, v, wrap=True).astype(float)
    # OpenCV's cubic is a little sharper; a shift of half a pixel would give 18 instead of 3.
    off = np.abs(fast - slow)
    assert np.percentile(off, 99) <= 3 and off.max() <= 12 and not fast[3, 4].any()
