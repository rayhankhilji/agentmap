"""The scene score: a street one can walk through passes, a hole, a wall and a wrong height are found."""

import runpy

import numpy as np
import pytest
import trimesh

m = runpy.run_path("proof/score/scene.py")
STREET = {
    "line": [[-40, 0], [40, 0]],
    "buildings": [
        {"id": "a", "outline": [[-30, 6], [-10, 6], [-10, 20], [-30, 20]]},
        {"id": "b", "outline": [[5, 6], [25, 6], [25, 20], [5, 20]]},
    ],
}


def box(x0, x1, y0, y1, z0, z1):
    """In metres east, north, up; stored as y up, north = -z."""
    size = (x1 - x0, z1 - z0, y1 - y0)
    return trimesh.creation.box(size, trimesh.transformations.translation_matrix(((x0 + x1) / 2, (z0 + z1) / 2, -(y0 + y1) / 2)))


def scored(tmp_path, *parts, a=12.0, b=9.0, ground=((-50, 50),)):
    parts = [*(box(x0, x1, -30, 30, -0.1, 0) for x0, x1 in ground), box(-30, -10, 6, 20, 0, a), box(5, 25, 6, 20, 0, b), *parts]
    trimesh.util.concatenate(parts).export(tmp_path / "m.glb")
    return m["score"](str(tmp_path / "m.glb"), STREET, reference())


def reference():
    c = np.arange(-45, 45, 0.4)
    x, y = (g.ravel() for g in np.meshgrid(c, c))
    z = np.where((x > -30) & (x < -10) & (y > 6) & (y < 20), 12.0, np.where((x > 5) & (x < 25) & (y > 6) & (y < 20), 9.0, 0.0))
    return {"xyz": np.stack([x, y, z + 212], 1), "cls": np.where(z > 0, 6, 2)}


def test_a_right_street_is_walkable_and_as_high_as_surveyed(tmp_path):
    s = scored(tmp_path)
    assert s["walkable"] == 1 and s["stops"] == []
    assert s["heights"]["within_1m"] == 1 and s["heights"]["median_off_m"] == pytest.approx(0, abs=0.01)


def test_a_car_can_be_walked_around_but_a_wall_cannot(tmp_path):
    assert scored(tmp_path, box(0, 4, -1, 1, 0, 1.5))["walkable"] == 1
    s = scored(tmp_path, box(0, 0.2, -30, 30, 0, 3))
    assert 0.9 < s["walkable"] < 1 and s["stops"]


def test_a_hole_in_the_ground_stops_the_walk(tmp_path):
    s = scored(tmp_path, ground=((-50, -10), (10, 50)))
    assert s["walkable"] == pytest.approx(0.75, abs=0.03)


def test_thick_ground_and_a_slope_are_no_obstacle(tmp_path):
    assert scored(tmp_path, box(-50, 50, -30, 30, -8, -7))["walkable"] == 1
    slope = box(-60, 60, -30, 30, -0.1, 0)
    slope.apply_transform(trimesh.transformations.rotation_matrix(0.1, (0, 0, 1)))
    slope.export(tmp_path / "s.glb")
    street = STREET | {"ground": [-4.0, 4.0]}
    assert m["score"](str(tmp_path / "s.glb"), street)["walkable"] == 1


def test_an_arch_overhead_does_not_stop_it(tmp_path):
    assert scored(tmp_path, box(-5, 5, -30, 30, 4, 6))["walkable"] == 1


def test_wrong_and_missing_buildings_are_found(tmp_path):
    s = scored(tmp_path, a=15.0)["heights"]
    assert s["within_1m"] == 0.5 and s["each"][0]["off_m"] == pytest.approx(3, abs=0.05)
    assert scored(tmp_path, b=0.5)["heights"]["missing"] == 1
