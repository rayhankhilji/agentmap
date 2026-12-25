"""The shape score must not depend on how far a model reaches beyond the scored area."""

import runpy

import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")


def test_wide_surroundings_do_not_change_the_score(tmp_path):
    score = runpy.run_path("proof/score/shape.py")["score"]
    c = np.arange(-60, 60, 0.25)
    x, y = (g.ravel() for g in np.meshgrid(c, c))
    house = (abs(x - 30) < 12) & (abs(y) < 15)  # the ground height is read near the origin, so that stays open
    np.savez(tmp_path / "scan.npz", xyz=np.stack([x, y, np.where(house, 12.0, 0.0) + 30], 1), cls=np.where(house, 6, 2))
    house_box = trimesh.creation.box((24, 12, 30), trimesh.transformations.translation_matrix((30, 6, 0)))
    results = []
    for width in (120, 4000):
        ground = trimesh.creation.box((width, 0.1, width), trimesh.transformations.translation_matrix((0, -0.05, 0)))
        trimesh.util.concatenate([house_box, ground]).export(tmp_path / "m.glb")
        results.append(score(str(tmp_path / "m.glb"), tmp_path / "scan.npz"))
    assert results[0]["missing"] == results[1]["missing"] == 0
    assert results[1]["built_iou"] > 0.95
