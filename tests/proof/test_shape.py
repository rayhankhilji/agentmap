"""The shape score, both ways: a right model scores high, a damaged one low, and what lies far outside changes nothing."""

import runpy

import numpy as np
import pytest
import trimesh

score = runpy.run_path("proof/score/shape.py")["score"]
HOUSE = {"x": 30, "size": (24, 12, 30)}


@pytest.fixture(scope="module")
def scan(tmp_path_factory):
    """A flat street with one flat-roofed house, 12 m high, on ground at 30 m."""
    c = np.arange(-60, 60, 0.25)
    x, y = (g.ravel() for g in np.meshgrid(c, c))
    house = (abs(x - 30) < 12) & (abs(y) < 15)  # the ground height is read near the origin, so that stays open
    path = tmp_path_factory.mktemp("scan") / "scan.npz"
    np.savez(path, xyz=np.stack([x, y, np.where(house, 12.0, 0.0) + 30], 1), cls=np.where(house, 6, 2))
    return path


def box(size, x, y=0):
    return trimesh.creation.box(size, trimesh.transformations.translation_matrix((x, size[1] / 2 + y, 0)))


def scored(scan, tmp_path, *parts, ground=120):
    parts = [box((ground, 0.1, ground), 0, -0.1), *parts]
    trimesh.util.concatenate(parts).export(tmp_path / "m.glb")
    return score(str(tmp_path / "m.glb"), scan)


def test_right_model_scores_high_however_far_it_reaches(scan, tmp_path):
    for ground in (120, 4000):
        s = scored(scan, tmp_path, box(HOUSE["size"], HOUSE["x"]), ground=ground)
        assert s["built_iou"] > 0.95 and s["within_1m"] > 0.95 and s["height_med"] < 0.1
        assert s["missing"] == 0 and s["invented"] < 0.05 and s["shift"] == [0, 0]


def test_damaged_models_score_low(scan, tmp_path):
    gone = scored(scan, tmp_path)
    assert gone["built_iou"] == 0 and gone["missing"] == 1 and gone["height_med"] is None
    low = scored(scan, tmp_path, box((24, 8, 30), 30))
    assert low["height_med"] == pytest.approx(4, abs=0.1) and low["within_1m"] < 0.05
    half = scored(scan, tmp_path, box((24, 12, 15), 30))
    assert half["built_iou"] == pytest.approx(0.5, abs=0.05) and half["missing"] == pytest.approx(0.5, abs=0.05)
    extra = scored(scan, tmp_path, box(HOUSE["size"], 30), box((24, 12, 30), -30))
    assert extra["invented"] == pytest.approx(0.5, abs=0.05) and extra["missing"] == 0


def test_moved_model_is_reported_as_moved(scan, tmp_path):
    s = scored(scan, tmp_path, box(HOUSE["size"], 26))
    assert s["shift"] == [4, 0] and s["built_iou"] < 0.8 < 0.9 < s["built_iou_fitted"]
