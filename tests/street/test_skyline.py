"""Where a ride with few pictures stood, read from roofs against the sky and the joints between houses."""

import math
from types import SimpleNamespace

import numpy as np
from test_drift import seen
from test_plan import place_with

from agentmap.core import Camera, LatLon, License, Provenance, View
from agentmap.street import api, facades, skyline
from agentmap.street.shots import Shot


def town():
    """A street northwards, 12 m wide, with houses of many heights and a side street on either side."""
    rng = np.random.default_rng(4)
    rings, tops = [], []
    for side in (-1, 1):
        y = 0.0
        while y < 330:
            wide = float(rng.uniform(5, 13))
            if not any(a < y + wide / 2 < a + 9 for a in ((60, 190) if side < 0 else (110, 250))):
                x = 6 + 0.6 * float(rng.uniform(0, 1))
                ring = [(x, y), (x + 9, y), (x + 9, y + wide), (x, y + wide)]
                rings.append(ring if side > 0 else [(-a, b) for a, b in ring][::-1])
                tops.append(float(rng.uniform(8, 19)))
            y += wide
    return place_with(*rings, tops=tops)


def roofs_from(place, eye):
    """The skyline by walking outwards along every heading, unlike `skyline.by_sky`, which cuts rays with walls."""
    out = np.zeros(360)
    step = np.arange(0.5, 100, 0.25)
    walls = [(place.a[k], place.b[k], place.top[k]) for k in range(len(place.a))]
    for a, b, top in walls:
        n = max(2, int(np.linalg.norm(b - a) / 0.2))
        d = a + (b - a) * np.linspace(0, 1, n)[:, None] - eye
        away = np.linalg.norm(d, axis=1)
        at = (np.degrees(np.arctan2(d[:, 0], d[:, 1])) % 360).round().astype(int) % 360
        near = away < step[-1]
        np.maximum.at(out, at[near], np.degrees(np.arctan2(top - skyline.EYE, away[near])))
    return np.clip(out, 2.5, 78)


def ride(place, lag, count=14):
    rng = np.random.default_rng(1)
    true = np.column_stack([np.zeros(count), 40 + 13.0 * np.arange(count)])
    looks = [
        SimpleNamespace(
            sky=roofs_from(place, p) + rng.normal(0, 1.5, 360), votes=seen(place, p, 1, rng), walls=[]
        )
        for p in true
    ]
    return true - np.asarray(lag), true, looks


def test_few_pictures_are_put_where_the_roofs_say():
    place = town()
    for lag in ((0, 10), (4, -7)):  # aside and ahead
        recorded, true, looks = ride(place, lag)
        move, error = skyline.solve(place, [], recorded, looks)
        assert np.linalg.norm(recorded + move - true, axis=1).max() < 1.6
        assert error.min() >= 1.5


def test_pictures_of_another_stretch_are_not_put_anywhere():
    place = town()
    recorded, _, looks = ride(place, (0, 60))
    assert skyline.solve(place, [], recorded, looks) is None


def test_too_few_pictures_say_nothing():
    place = town()
    recorded, _, looks = ride(place, (0, 6), skyline.FEWEST - 1)
    assert skyline.solve(place, [], recorded, looks) is None


def test_roofs_are_found_under_a_cloudy_sky():
    rng = np.random.default_rng(0)
    rows, columns = len(skyline.RISE), len(skyline.HEADINGS)
    clouds = 200 + 25 * np.sin(np.arange(columns) / 15)[None] + rng.normal(0, 2, (rows, columns))
    picture = np.stack([clouds - 10, clouds, clouds + 15], 2)
    high = np.where(np.arange(columns) < 150, 40.0, 22.0)
    wall = skyline.RISE[:, None] < high
    picture[wall] = rng.uniform(40, 150, (int(wall.sum()), 1))
    assert np.median(np.abs(skyline.roofs(picture.clip(0, 255).astype(np.uint8)) - high)) <= 1


def test_joints_between_houses_are_met():
    colours = [(150, 60, 50), (220, 210, 190), (90, 90, 95), (200, 160, 80)]
    ends = [-14, -5, 3, 9, 16]
    x = skyline._metres(round(2 * skyline.HALF / skyline.METRE))
    strip = np.full((120, len(x), 3), 128, np.uint8)
    for a, b, c in zip(ends, ends[1:], colours, strict=False):
        strip[:, (x >= a) & (x < b)] = c
    found = skyline.changes(strip)
    assert all(found[np.abs(x - e) < 0.5].max() > 1.5 for e in ends[1:4])
    # The same wall 4 m further back along the way.
    fronts = [
        facades.Stretch(facades.Facade(np.array([6.0, -a]), np.array([6.0, -b]), 12.0), "right", 0, 1)
        for a, b in zip(ends, ends[1:], strict=False)
    ]
    along = fronts[0].facade.along
    wall = SimpleNamespace(side="right", along=along, away=6.0, changes=found)
    way = np.array([0.0, 1.0])
    met = skyline.by_joints(fronts, np.array([0.0, -4.0]), way, [wall])
    i, j = np.unravel_index(int(met.argmax()), met.shape)
    assert math.isclose(skyline.ALONG[i], 4, abs_tol=0.6) and abs(skyline.ASIDE[j]) <= 1


def test_the_street_goes_on_before_and_after_the_stretch():
    place = town()
    place.streets.append(("Long Street", np.array([[0.0, -100], [0.0, 400]])))
    part = np.array([[0.0, 200], [0.0, 100]])
    whole = skyline.beyond(place, part)
    assert whole[0][1] > 300 and whole[-1][1] < 0  # still the same way round


def test_a_picture_states_where_it_really_stood():
    where = {"position": LatLon(lat=50.0, lon=4.0), "position_error_m": 4.0, "heading": 0.0}
    source = View(
        id="panoramax:a",
        camera=Camera(**where),
        provenance=Provenance(source="panoramax", license=License(id="CC-BY-SA-4.0")),
    )
    vp = SimpleNamespace(moved={"panoramax:a": (LatLon(lat=50.0001, lon=4.0), 1.5)})
    shot = Shot(source, "front", heading=90.0)
    (now,) = api._standing(vp, [shot])
    assert now.source.camera.position.lat == 50.0001 and now.source.camera.position_error_m == 1.5
    assert now.source.extra["recorded_position"] == {"lat": 50.0, "lon": 4.0, "error_m": 4.0}
    assert now.id != shot.id  # one made before must not come back from the store with the old position
    assert api._standing(vp, [now]) == [now]
    assert api._standing(SimpleNamespace(moved={}), [shot]) == [shot]
