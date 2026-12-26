"""Roofs of known shape, sampled as a laser would, must come back as that shape; a heap of rubble must not."""

import numpy as np
import pytest
import shapely

from agentmap.ground import blocks
from agentmap.ground.roofs import fit

pytest.importorskip("mapbox_earcut")
STEP = 0.5


def seen(shape, roof, noise=0.03):
    x1, y1, x2, y2 = shape.bounds
    x, y = np.meshgrid(np.arange(x1 - 1, x2 + 1, STEP), np.arange(y1 - 1, y2 + 1, STEP))
    z = np.where(shapely.contains_xy(shape, x, y), roof(x, y), 0.0)
    return x, y, z + np.random.default_rng(0).normal(0, noise, x.shape)


def gable(x, y):
    return 12 - 0.8 * abs(y - 105)


def volume(geo):
    p = geo.parts["block"]
    a, b, c = (p.v[p.f[:, k]] for k in range(3))
    return np.einsum("ij,ij->", a, np.cross(b, c)) / 6


def test_a_gable_has_its_ridge_and_a_closed_body():
    shape = shapely.box(500, 100, 520, 110)
    roof = fit(shape, *seen(shape, gable), STEP, 2.0, 11.5)
    assert roof.top == pytest.approx(12, abs=0.1) and roof.error < 0.1 and len(roof.faces) == 2
    body = blocks._under(roof, np.array([500, 100]), 0.0, 0.0)
    assert volume(body) + 0 == pytest.approx(20 * 10 * 10, rel=0.02)  # to the open floor, which lies at zero


def test_a_step_stands_upright_and_a_courtyard_stays_open():
    shape = shapely.box(0, 0, 30, 30) - shapely.box(10, 10, 20, 20)
    roof = fit(shape, *seen(shape, lambda x, y: np.where(x < 15, 9.0, 14.0)), STEP, 2.0, 14.0)
    assert sum(shapely.Polygon(f[0], f[1:]).area for f in roof.faces) == pytest.approx(800, abs=1)
    heights = {round(float(roof.z(i, f[0]).mean())) for i, f in enumerate(roof.faces)}
    assert heights == {9, 14}
    assert volume(blocks._under(roof, np.zeros(2), 0.0, 0.0)) == pytest.approx(400 * 9 + 400 * 14, rel=0.02)


def test_rubble_keeps_its_lid():
    shape = shapely.box(0, 0, 20, 20)
    rough = np.random.default_rng(1).uniform(4, 14, (100, 100))
    x, y, z = seen(shape, lambda x, y: rough[: x.shape[0], : x.shape[1]])
    assert fit(shape, x, y, z, STEP, 2.0, 13.0) is None


def test_a_tower_on_the_roof_does_not_lift_it():
    shape, tower = shapely.box(0, 100, 30, 110), shapely.box(10, 102, 16, 108)
    x, y, z = seen(shape, lambda x, y: np.where(shapely.contains_xy(tower, x, y), 40.0, gable(x, y)))
    roof = fit(shape, x, y, z, STEP, 2.0, 11.5, covered=tower.buffer(1))
    assert roof.top == pytest.approx(12, abs=0.1)
