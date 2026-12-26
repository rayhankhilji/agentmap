"""Where the pictures of a ride were taken, read from the corners of the houses."""

import numpy as np
import pytest
from test_plan import place_with

from agentmap.street import drift


def street(widths):
    """A street northwards, 10 m wide, with houses set a little forwards and back so that their corners show."""
    rings, y = [], 0.0
    for k, w in enumerate(widths):
        x = 5 + 0.6 * (k % 2)
        rings += [
            [(x, y), (x + 9, y), (x + 9, y + w), (x, y + w)],
            [(-x - 9, y + 3), (-x, y + 3), (-x, y + 3 + w), (-x - 9, y + 3 + w)],
        ]
        y += w
    return place_with(*rings, tops=[12] * len(rings))


def seen(place, eye, noise, rng):
    """What `drift.uprights` gives there: a peak at every corner in sight, and as many edges that mean nothing."""
    p = drift.corners(place)
    p = p[np.linalg.norm(p - eye, axis=1) < 28]
    p = p[place.clear(eye, np.column_stack([p, np.full(len(p), 5.0)]), 2.5, 1.5)]
    angle = np.degrees(np.arctan2(*(p - eye).T)) % 360
    angle = np.concatenate([angle, rng.uniform(0, 360, int(noise * len(p)))])
    apart = np.abs((np.arange(720) / 2 + 0.25 - angle[:, None] + 180) % 360 - 180)
    votes = np.exp(-(apart**2) / 2).sum(0)
    return (votes - votes.mean()) / votes.std()


UNEVEN = [6, 9, 5, 12, 7, 5, 10, 8, 6, 11, 5, 7, 9, 6, 13, 5, 8, 10]


def ride(widths, lag, noise=1.0):
    place, rng = street(widths), np.random.default_rng(1)
    true = np.column_stack([np.zeros(40), 25 + 2.5 * np.arange(40.0)])
    votes = [seen(place, p, noise, rng) for p in true]
    return place, true - (0, 1) * np.broadcast_to(lag, 40)[:, None], true, votes


@pytest.mark.parametrize("lag", [0.0, 5.0, np.linspace(2, 6, 40)])
def test_a_late_receiver_is_found_and_taken_back(lag):
    place, recorded, true, votes = ride(UNEVEN, lag)
    move, error = drift.solve(place, recorded, votes)
    sure = np.isfinite(error)
    assert sure.mean() > 0.6
    assert np.abs(recorded + move - true)[sure].max() < 1.6 and error[sure].min() >= 1


def test_pictures_that_show_no_corners_say_nothing():
    place, recorded, _, _ = ride(UNEVEN, 5.0)
    rng = np.random.default_rng(2)
    move, error = drift.solve(place, recorded, list(rng.normal(size=(40, 720))))
    assert np.isnan(move).all() and np.isnan(error).all()


def test_equal_houses_do_not_tell_which_is_which():
    place, recorded, true, votes = ride([8] * 18, 5.0)
    move, _ = drift.solve(place, recorded, votes)
    off = np.abs(recorded + move - true).max(1)
    assert not (off > 1.6).any()  # NaN, or right; never a whole house off


def test_too_few_pictures_say_nothing():
    place, recorded, _, votes = ride(UNEVEN, 5.0)
    assert np.isnan(drift.solve(place, recorded[:10], votes[:10])[0]).all()
