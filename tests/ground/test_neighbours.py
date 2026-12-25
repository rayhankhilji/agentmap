import numpy as np
import pytest

from agentmap.core import Evidence, LatLon
from agentmap.ground import neighbours
from agentmap.ground.grid import Bounds
from agentmap.ground.sources import icesat, overture

HERE = Bounds(9.998, 19.998, 10.002, 20.002)


@pytest.fixture
def town(monkeypatch, tmp_path):
    """400 made-up buildings: one in four a tower, a satellite that measured them, no model."""
    from shapely.geometry import box

    monkeypatch.setenv("AGENTMAP_HOME", str(tmp_path))
    monkeypatch.setattr(neighbours, "cache_dir", lambda: tmp_path)
    rng = np.random.default_rng(3)
    at = rng.uniform(-0.01, 0.01, (400, 2)) + (20, 10)
    rows = [{"id": f"b{i}", "geometry": box(x, y, x + 2e-4, y + 2e-4)} for i, (x, y) in enumerate(at)]
    heights = np.where(rng.random(400) < 0.25, rng.normal(40, 5, 400), rng.normal(6, 1, 400))

    class Roof:
        def __init__(self, height):
            self.height = height

    monkeypatch.setattr(overture, "read", lambda kind, where: rows)
    monkeypatch.setattr(icesat, "photons", lambda where, n: icesat.Photons(asked=n))
    monkeypatch.setattr(icesat, "roofs", lambda found, outlines: {i: Roof(h) for i, h in enumerate(heights)})
    monkeypatch.setattr(neighbours, "modelled", lambda where, shapes: np.full(len(shapes), np.nan))
    return neighbours.gather(LatLon(lat=10, lon=20))


def test_the_range_covers_what_the_laser_saw(town):
    s = town
    d = np.hypot((s.lat[:, None] - s.lat) * 111_000, (s.lon[:, None] - s.lon) * 109_600)
    q = neighbours.predict(d, s.area, s.model, s.area, s.model, s.laser, skip_within=200)
    inside = (s.laser >= q[:, 0]) & (s.laser <= q[:, 4])
    assert np.isfinite(q).all() and inside.mean() > 0.9


def test_an_unmeasured_building_gets_a_range_and_a_crossed_one_its_measurement(town):
    s = town
    guess, hit = neighbours.claims(
        ["new", s.ids[0]], [10, s.lat[0]], [20, s.lon[0]], [480] * 2, [np.nan] * 2, HERE
    )
    assert guess.evidence == Evidence.ASSUMED
    assert guess.range95[0] < 8 and guess.range95[1] > 35  # a shop or a tower, nobody knows
    assert hit.evidence == Evidence.MEASURED and hit.value == s.laser[0]


def test_nothing_is_said_far_from_the_samples(town):
    elsewhere = Bounds(48.858, 2.338, 48.862, 2.344)
    assert neighbours.claims(["x"], [48.86], [2.341], [600], [np.nan], elsewhere) == [None]
    q = neighbours.predict(
        np.full((1, 30), 5000.0), np.ones(1), np.ones(1), np.ones(30), np.ones(30), np.ones(30)
    )
    assert np.isnan(q).all()
