from __future__ import annotations

import math

import numpy as np
import pytest
from test_plan import pano, place_with

from agentmap.street import plan, scale


def wall_seen_from(x: float, y: float) -> np.ndarray:
    """A panorama facing north, from 2.5 m above the ground, of a patterned wall along x = 0 to its west."""
    h, w = scale.WIDTH // 2, scale.WIDTH
    heading = (np.arange(w) + 0.5) / w * 2 * np.pi - np.pi
    pitch = np.pi / 2 - (np.arange(h) + 0.5)[:, None] / h * np.pi
    west, north = -np.sin(heading) * np.cos(pitch), np.cos(heading) * np.cos(pitch)
    with np.errstate(divide="ignore", invalid="ignore"):
        far = np.where(west > 0.05, x / west, np.nan)
    along, up = y + far * north, plan.EYE + far * np.sin(pitch)
    pattern = np.random.default_rng(3).integers(0, 255, (40, 160))
    row, column = np.nan_to_num(up // 0.5).astype(int) % 40, np.nan_to_num(along // 0.5).astype(int) % 160
    return np.where(np.isfinite(far) & (up > 0) & (up < 12), pattern[row, column], 128).astype(np.uint8)


@pytest.mark.parametrize("error", [-0.8, 0.0, 1.0])
def test_the_distance_to_a_wall_is_measured_from_the_next_pictures(monkeypatch, error):
    place = place_with([(-10, 0), (0, 0), (0, 40), (-10, 40)], tops=[12])
    views = []
    for i, y in enumerate((16.0, 20.0, 24.0)):
        v = pano(place, 5.0, y, f"p{i}")
        views.append(v.model_copy(update={"extra": v.extra | {"sequence": "drive"}}))
    vp = plan.Viewpoints(views, place)
    vp.error[:] = 2.0
    wall = place.facade(np.array([0.0, 20.0]), vp.xy)
    true = {v.id: wall_seen_from(5.0 + error, 16.0 + 4 * i) for i, v in enumerate(views)}
    monkeypatch.setattr(scale, "_picture", lambda _, v: true[v.id])
    monkeypatch.setattr(scale.level, "apply", lambda *_: {})
    seen = scale.Seen(wall, "left", 20.0, 1)
    assert scale.measure(None, vp, place, [seen], lambda vs: {v.id: v for v in vs})[seen] == pytest.approx(
        error, abs=0.15
    )
    assert scale.measure(None, vp, place, [seen], lambda _: {}) == {}  # no full record to be had
    vp.error[:] = 4.0  # then the way between the pictures is not known well enough either
    assert scale.measure(None, vp, place, [seen], lambda vs: {v.id: v for v in vs}) == {}


def test_both_sides_of_the_street_speak_for_the_same_error():
    peak = lambda at, high: high * np.exp(-(((scale.STEPS - at) / 0.4) ** 2))  # noqa: E731
    left = [scale.Seen(None, "left", 10.0 * n, n) for n in range(4)]
    right = scale.Seen(None, "right", 15.0, 1)
    unseen = scale.Seen(None, "right", 25.0, 2, compare=False)
    vague = peak(-0.6, 0.3) + peak(2.0, 0.32)  # alone it would take the wrong one
    curves = {s: peak(0.6, 0.7) for s in left} | {right: vague, unseen: None}
    found = scale.combine(curves, ["drive"] * 4)
    assert found[right] == pytest.approx(-0.6) and found[unseen] == pytest.approx(-0.6)
    assert scale.combine({right: vague * 0 + 0.1}, ["drive"] * 4) == {}
    assert math.isclose(found[left[0]], 0.6)
