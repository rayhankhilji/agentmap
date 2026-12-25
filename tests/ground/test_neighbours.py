import numpy as np

from agentmap.core import Evidence
from agentmap.ground import neighbours
from agentmap.ground.grid import Bounds

HERE = Bounds(25.355, 55.385, 25.360, 55.391)


def test_the_range_covers_what_the_laser_saw():
    s = neighbours.places()[0]
    north, east = s.lat * 111_000, s.lon * 100_600
    d = np.hypot(north[:, None] - north[None], east[:, None] - east[None])
    q = neighbours.predict(d, s.area, s.model, s.area, s.model, s.laser, skip_within=200)
    ok = np.isfinite(q[:, 2])
    inside = (s.laser >= q[:, 0]) & (s.laser <= q[:, 4])
    assert ok.mean() > 0.95
    assert inside[ok].mean() > 0.9


def test_an_unmeasured_building_gets_a_range_and_a_crossed_one_its_measurement():
    s = neighbours.places()[0]
    got = neighbours.claims(
        ["new", s.ids[0]], [25.3575, s.lat[0]], [55.388, s.lon[0]], [600, 272], [np.nan] * 2, HERE
    )
    guess, hit = got
    assert guess.evidence == Evidence.ASSUMED
    assert guess.range95[0] < guess.value < guess.range95[1]
    assert guess.range95[1] - guess.range95[0] > 15  # towers and shops mix here
    assert hit.evidence == Evidence.MEASURED and hit.value == s.laser[0]


def test_nothing_is_said_far_from_the_samples():
    paris = Bounds(48.858, 2.338, 48.862, 2.344)
    assert neighbours.claims(["x"], [48.86], [2.341], [600], [np.nan], paris) == [None]
    q = neighbours.predict(
        np.full((1, 30), 5000.0), np.ones(1), np.ones(1), np.ones(30), np.ones(30), np.ones(30)
    )
    assert np.isnan(q).all()
