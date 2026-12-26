"""What a laser survey shows between houses: a tree is kept, a guess across a lane is not."""

from types import SimpleNamespace

import numpy as np
import shapely

from agentmap.ground.canopy import _spans

STEP, EDGE = 0.5, -30.0
X, Y = np.meshgrid(EDGE + STEP * np.arange(121), EDGE + STEP * np.arange(121))
HOUSES = [shapely.box(-20, -25, -2.5, 25), shapely.box(2.5, -25, 20, 25)]  # a lane five metres wide


def scene(lane):
    z = np.where(abs(X) >= 2.5, 15.0, lane)
    return SimpleNamespace(step=STEP, x0=EDGE, surface=np.where(abs(X) > 20, 0, z).astype(np.float32))


def test_a_flat_span_from_roof_to_roof_is_no_tree():
    level, slope = np.full(X.shape, 15.0), 15 * (X + 2.5) / 5
    for lane in (level, slope):
        assert _spans(scene(lane), np.array([0.0]), np.zeros(1), np.array([12.0]), HOUSES).all()


def test_a_tree_in_a_lane_stands_clear_and_stays():
    leaves = np.random.default_rng(0).normal(0, 0.4, X.shape)
    crown = np.maximum(0, 8 - 2.0 * (X**2 + Y**2) + leaves)
    seen = scene(crown)
    seen.surface = np.where(abs(X) >= 2.5, 5.0, crown)  # low sheds on both sides
    assert not _spans(seen, np.zeros(1), np.zeros(1), np.array([9.0]), HOUSES).any()


def test_a_tree_in_the_open_needs_no_clear_ring():
    leaves = np.random.default_rng(0).normal(0, 0.4, X.shape)
    wood = SimpleNamespace(step=STEP, x0=EDGE, surface=(12 + leaves).astype(np.float32))
    assert not _spans(wood, np.zeros(1), np.zeros(1), np.array([30.0]), []).any()
