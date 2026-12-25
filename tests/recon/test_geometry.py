"""A made-up street with known answers: a flat textured wall with one recess, seen from full spheres."""

import cv2
import numpy as np
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation

from agentmap.recon import motion
from agentmap.recon.cameras import PosedCamera
from agentmap.recon.facade import Wall, measure_relief, paint
from agentmap.recon.walls import find_walls, level

WALL = Wall(np.array([0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), 6.0, 5.0)  # faces east
RECESS = (2.0, 4.0, 1.5, 3.5, -0.30)  # from, to, bottom, top, offset


@pytest.fixture(scope="module")
def pattern():
    noise = np.random.default_rng(3).uniform(0, 255, (500, 600, 3)).astype(np.float32)
    out = cv2.GaussianBlur(noise, (0, 0), 2.5)
    return np.clip((out - out.mean()) * 4 + 128, 0, 255)


def render(camera: PosedCamera, pattern) -> np.ndarray:
    v, u = np.mgrid[0 : camera.height, 0 : camera.width] + 0.5
    lon, lat = (u / camera.width - 0.5) * 2 * np.pi, (v / camera.height - 0.5) * np.pi
    ray = np.stack([np.sin(lon) * np.cos(lat), np.sin(lat), np.cos(lon) * np.cos(lat)], -1) @ camera.rotation
    image = np.zeros((*u.shape, 3), np.float32)
    y0, y1, z0, z1, depth = RECESS
    for offset in (depth, 0.0):
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (offset - camera.centre[0]) / ray[..., 0]
        y, z = camera.centre[1] + t * ray[..., 1], camera.centre[2] + t * ray[..., 2]
        hole = (y > y0) & (y < y1) & (z > z0) & (z < z1)
        hit = (t > 0) & (y > 0) & (y < 6) & (z > 0) & (z < 5) & (hole if offset else ~hole)
        got = cv2.remap(
            pattern,
            (y * 100 - 0.5).astype(np.float32),
            ((5 - z) * 100 - 0.5).astype(np.float32),
            cv2.INTER_LINEAR,
        )
        image[hit] = got[hit]
    return image.astype(np.uint8)


@pytest.fixture(scope="module")
def street(tmp_path_factory, pattern):
    root = tmp_path_factory.mktemp("street")
    cameras = []
    for i, y in enumerate((0.0, 1.5, 3.0, 4.5, 6.0)):
        r = Rotation.from_euler("zyx", [3 * i, 20 * i, 2], degrees=True).as_matrix()
        upright = np.array([[0, 1.0, 0], [0, 0, -1.0], [-1.0, 0, 0]])  # looks west
        c = PosedCamera(str(i), f"{i}.png", 2048, 1024, r @ upright, np.array([5.0, y, 2.2]))
        Image.fromarray(render(c, pattern)).save(root / c.path)
        cameras.append(c)
    return root, cameras


def test_relief_and_texture_match_the_known_wall(street, pattern):
    root, cameras = street
    relief = measure_relief(WALL, cameras, root, cell=0.05, step=0.04, behind=0.6, front=0.6)
    x = (np.arange(relief.offset.shape[1]) + 0.5) * 0.05
    z = 5 - (np.arange(relief.offset.shape[0]) + 0.5) * 0.05
    inner = np.ix_((z > 1.9) & (z < 3.1), (x > 2.4) & (x < 3.6))
    outer = np.ix_((z > 3.9) & (z < 4.6), (x > 0.5) & (x < 5.5))
    assert np.median(relief.offset[inner]) == pytest.approx(-0.30, abs=0.02)
    assert np.median(relief.offset[outer]) == pytest.approx(0.0, abs=0.01)
    texture = paint(relief, cameras, root, cell=0.01)
    assert texture.image.shape == (500, 600, 3)
    got = texture.image[40:110, 50:550].astype(float).ravel()
    assert np.corrcoef(got, pattern[40:110, 50:550].ravel())[0, 1] > 0.95


def test_cameras_are_recovered_from_pairs_and_noisy_positions():
    rng = np.random.default_rng(0)
    n = 24
    true = np.c_[np.arange(n) * 3.0, np.sin(np.arange(n) / 4) * 4, np.full(n, 2.0)]
    turn = Rotation.random(n, random_state=1).as_matrix()
    pairs = []
    for i in range(n):
        for j in range(i + 1, min(n, i + 5)):
            noise = Rotation.from_rotvec(rng.normal(0, 0.001, 3)).as_matrix()
            t = turn[j] @ (true[i] - true[j])
            wrong = rng.random() < 0.05
            r = Rotation.random(random_state=j).as_matrix() if wrong else noise @ turn[j] @ turn[i].T
            pairs.append(motion.Pair(i, j, r, t / np.linalg.norm(t), 200, 5.0))
    recorded = true + [0.6, -0.4, 0.3] + rng.normal(0, 0.1, true.shape)
    r = motion.orient_to_world(motion.average_rotations(n, pairs), pairs, recorded)
    c = motion.place(r, pairs, recorded, np.full(n, 0.5), np.array(["one"] * n))
    off = np.degrees(Rotation.from_matrix(r @ np.swapaxes(turn, 1, 2)).magnitude())
    assert np.median(off) < 3
    drift = c - true
    assert np.abs(drift - drift.mean(0)).max() < 0.25
    scale, _, _ = motion.similarity(c, true)
    assert abs(scale - 1) < 0.005


def test_walls_face_the_street_and_have_true_size():
    rng = np.random.default_rng(0)
    west = np.c_[rng.normal(0, 0.03, 4000), rng.uniform(0, 20, 4000), rng.uniform(0, 15, 4000)]
    floor = np.c_[rng.uniform(0, 10, 4000), rng.uniform(0, 20, 4000), rng.normal(0, 0.02, 4000)]
    centres = np.c_[np.full(6, 6.0), np.linspace(2, 18, 6), np.full(6, 2.4)]
    wall = find_walls(np.r_[west, floor], centres)[0]
    assert wall.normal @ [1, 0, 0] > 0.999
    assert wall.width == pytest.approx(20, abs=0.3)
    assert wall.height == pytest.approx(15, abs=0.3)


def test_a_street_rolled_around_its_own_line_is_stood_upright():
    rng = np.random.default_rng(0)
    n = 5000
    sides = [
        np.c_[np.full(n, x) + rng.normal(0, 0.03, n), rng.uniform(0, 40, n), rng.uniform(0, 15, n)]
        for x in (0.0, 14.0)
    ]
    floor = np.c_[rng.uniform(0, 14, n), rng.uniform(0, 40, n), rng.normal(0, 0.02, n)]
    centres = np.c_[np.full(12, 7.0), np.linspace(2, 38, 12), np.full(12, 2.4)]
    roll = Rotation.from_rotvec([0, np.radians(0.5), 0]).as_matrix()
    back = level(np.concatenate([*sides, floor]) @ roll.T, centres @ roll.T)
    assert np.degrees(back) == pytest.approx([0, -0.5, 0], abs=0.05)
