"""Cameras put right together, on a made-up street whose truth is known."""

import time
from dataclasses import replace

import numpy as np
import pytest
from test_plan import pano, place_with

from agentmap.street import align, optics
from agentmap.street.place import Facade

pytest.importorskip("cv2")
LONG, HIGH = 40.0, 12.0


def painted(seed: int) -> np.ndarray:
    """A wall of windows, no two alike, 5 cm per pixel."""
    rng = np.random.default_rng(seed)
    wall = np.full((round(HIGH / 0.05), round(LONG / 0.05)), 170.0)
    for x in np.arange(1.0, LONG - 2, 2.6):
        for y in np.arange(1.0, HIGH - 2, 3.0):
            a, b = round((x + rng.uniform(0, 0.8)) / 0.05), round((y + rng.uniform(0, 0.5)) / 0.05)
            w, h = rng.integers(12, 30), rng.integers(20, 34)
            wall[b : b + h, a : a + w] = rng.integers(20, 110)
            wall[b + h // 2, a : a + w] = 230
    return wall + rng.normal(0, 3, wall.shape)


def photographed(eye, turn, walls, paint) -> np.ndarray:
    w, h = align.WIDTH, align.WIDTH // 2
    u, v = np.meshgrid(
        (np.arange(w) + 0.5) / w * 2 * np.pi - np.pi, np.pi / 2 - (np.arange(h) + 0.5) / h * np.pi
    )
    rays = np.stack([np.cos(v) * np.sin(u), np.sin(v), np.cos(v) * np.cos(u)], -1) @ turn
    out = np.full((h, w), 240.0)
    for wall, picture in zip(walls, paint, strict=True):
        head = rays[..., :2] @ wall.outward
        far = -((eye[:2] - wall.left) @ wall.outward) / np.where(head < -1e-3, head, np.nan)
        s = ((eye[:2] - wall.left) + far[..., None] * rays[..., :2]) @ wall.along
        z = eye[2] + far * rays[..., 2]
        on = (s >= 0) & (s < LONG) & (z >= 0) & (z < HIGH)
        rows, columns = ((HIGH - z[on]) / 0.05).astype(int), (s[on] / 0.05).astype(int)
        out[on] = picture[rows.clip(0, picture.shape[0] - 1), columns.clip(0, picture.shape[1] - 1)]
    return out.astype(np.uint8)


@pytest.fixture(scope="module")
def street():
    """Five cameras between two walls, recorded up to a metre and a degree wrong."""
    old = align.WIDTH
    align.WIDTH = 2048
    walls = [
        Facade(np.array([0.0, 6.0]), np.array([LONG, 6.0]), HIGH),
        Facade(np.array([LONG, -6.0]), np.array([0.0, -6.0]), HIGH),
    ]
    paint = [painted(1), painted(2)]
    place = place_with([(0, 6), (LONG, 6), (LONG, 16), (0, 16)], tops=[HIGH])
    rng, poses = np.random.default_rng(3), []
    for k in range(5):
        eye, turn = np.array([4.0 + 8 * k, 0.0, 2.5]), optics.rotation(90, 0, 0)
        grey = photographed(eye, turn, walls, paint)
        off = np.array([*rng.uniform(-0.7, 0.7, 2), 0.05])
        wrong = align._turned(np.radians([0.1, rng.uniform(-1, 1), 0.1])) @ turn
        poses.append(align.Pose(pano(place, *eye[:2], f"p{k}"), eye + off, wrong, grey))
    yield walls, poses
    align.WIDTH = old


def test_cameras_put_right_together_meet_at_the_seams(street):
    walls, poses = street
    before = [
        align.seam(p, q, walls[0], 8.0 + 8 * k)
        for k, (p, q) in enumerate(zip(poses, poses[1:], strict=False))
    ]
    assert max(b if b is not None else 99 for b in before) > 30
    now, planes, kept_out = align.solve(poses, ["a"] * 5, [4.0] * 5, walls, time.monotonic() + 120)
    seams = align.cuts(now, planes[0])
    assert all(s.fits for s in seams) and np.median([s.cm for s in seams]) < 8
    assert kept_out < 10
    ends = np.array([p.eye[0] for p in now])
    assert abs((ends[-1] - ends[0]) - 32) < 1.2  # the street keeps its length
    turned = now[2].corrected.camera
    assert (
        abs((turned.heading - 90 + 180) % 360 - 180) < 0.7 and now[2].corrected.extra["levelled"]["aligned"]
    )


def test_nothing_is_corrected_without_time_or_likeness(street):
    walls, poses = street
    assert align.solve(poses, ["a"] * 5, [4.0] * 5, walls, time.monotonic() - 1) is None
    blank = [replace(p, grey=np.full_like(p.grey, 128)) for p in poses]
    assert align.solve(blank, ["a"] * 5, [4.0] * 5, walls, time.monotonic() + 60) is None
    assert align.seam(blank[0], blank[1], walls[0], 8.0) is None
    assert not align.Seam(8.0, None).fits and not align.Seam(8.0, 15.1).fits
