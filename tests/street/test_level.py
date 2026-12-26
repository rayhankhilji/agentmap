"""The tilt and heading of a panorama, read from a drawn street whose true pose is known."""

import numpy as np
import pytest
from PIL import Image

from agentmap.street import level, optics

W, H = 2048, 1024


def street_pano(heading, pitch, roll, half=6.0, tall=12.0):
    """A straight street running north between two walls with windows, as a camera with that pose sees it."""
    lon = (np.arange(W) + 0.5) / W * 2 * np.pi - np.pi
    lat = np.pi / 2 - (np.arange(H) + 0.5) / H * np.pi
    c = np.cos(lat)[:, None]
    own = np.stack([np.sin(lon) * c, np.repeat(np.sin(lat)[:, None], W, 1), np.cos(lon) * c], -1)
    d = own @ optics.rotation(heading, pitch, roll)
    t = half / np.maximum(np.abs(d[..., 0]), 1e-6)
    north, up = d[..., 1] * t, d[..., 2] * t + 2.5
    wall = (up > 0) & (up < tall) & (np.abs(north) < 60)
    window = (north % 3 > 1) & (north % 3 < 2.2) & (up % 3 > 1) & (up % 3 < 2.6)
    grey = np.where(d[..., 2] > 0, 225, 110)
    grey = np.where(wall, np.where(window, 50, 170), grey).astype(np.uint8)
    return np.asarray(Image.fromarray(grey))


NORTH = np.bincount([0], [100.0], minlength=360)  # all walls on the map run north


@pytest.mark.parametrize("pose", [(0, 0, 0), (12, 6, -5), (350, -8, 4), (95, 3, 9)])
def test_the_pose_is_found(pose):
    pytest.importorskip("cv2")
    heading, pitch, roll = pose
    tagged = (heading + 7) % 360  # what the compass said
    found = level.solve(street_pano(heading, pitch, roll), tagged, NORTH)
    assert found["pitch"] == pytest.approx(pitch, abs=1) and found["roll"] == pytest.approx(roll, abs=1)
    assert abs((found["heading"] - heading + 180) % 360 - 180) < 1.5 and found["clear"] > 0.05


def test_an_empty_picture_tells_nothing():
    pytest.importorskip("cv2")
    assert level.solve(np.full((H, W), 128, np.uint8), 0, NORTH) is None


@pytest.mark.parametrize("turn", [0, 12, -15])
def test_a_flat_picture_held_askew_is_noticed(turn):
    pytest.importorskip("cv2")
    whole = Image.fromarray(street_pano(90, 0, 0)).crop((774, 262, 1274, 762)).resize((900, 900))
    leaning = whole.rotate(-turn, resample=Image.Resampling.BICUBIC, fillcolor=128).crop((150, 150, 750, 750))
    assert level.lean(leaning) == pytest.approx(turn, abs=2)
    assert level.lean(Image.new("L", (600, 600), 128)) is None


def test_walls_turn_a_heading_far_only_where_they_are_clear():
    pose = {"heading": 344.0, "pitch": 1.0, "roll": 0.5, "agree": 0.9, "clear": 0.36}
    # 31 degrees off the record in a square whose walls run in many directions: the record was right.
    assert level.trusted(pose, 15.0) == pose | {"heading": 15.0, "clear": 0.0}
    assert level.trusted(pose | {"clear": 0.8}, 15.0)["heading"] == 344
    assert level.trusted(pose, 350.0)["heading"] == 344
