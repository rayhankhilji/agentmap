import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "proof/score"))
from front_metres import Place

LAT, LON = 45.0, 7.0


def at(x, y):
    from math import cos, radians

    return {"lat": LAT + y / 111200, "lon": LON + x / (111320 * cos(radians(LAT)))}


def house(x0, y0, x1, y1):
    return {"type": "way", "tags": {"building": "yes"}, "geometry": [at(*p) for p in ((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0))]}


def picture(x, y, direction, half=180):
    return at(x, y) | {"direction": direction, "left": half, "right": half}


@pytest.fixture(scope="module")
def place():
    # one house north of the street with a closed yard behind it, and one house south of the street
    yard = {"type": "relation", "tags": {"building": "yes"}, "members": [
        {"role": "outer", "geometry": [at(*p) for p in ((-20, 10), (20, 10), (20, 50), (-20, 50), (-20, 10))]},
        {"role": "inner", "geometry": [at(*p) for p in ((-10, 20), (10, 20), (10, 40), (-10, 40), (-10, 20))]}]}
    return Place(LAT, LON, [yard, house(-20, -30, 20, -10)])


def test_only_walls_on_the_street_space_count(place):
    assert place.metres == pytest.approx(160 + 120, abs=0.5)  # the yard's own 80 m are left out


def test_a_camera_shows_what_faces_it_and_not_the_back(place):
    seen = place.share(place.shown([picture(0, 0, 0)])) * place.metres
    assert seen == pytest.approx(60, abs=0.5)  # 40 m of wall on each side, of which 5 m at each end are seen too slantingly


def test_only_what_lies_in_the_picture_counts(place):
    north = place.shown([picture(0, 0, 0, 40)])
    assert north and all(place.pieces[i][1] > 0 for i in north)
    assert not north & place.shown([picture(0, 0, 180, 40)])


def test_a_house_between_hides_the_wall(place):
    behind = Place(LAT, LON, [house(-20, 10, 20, 20), house(-20, 30, 20, 40)])
    back = {i for i, p in enumerate(behind.pieces) if abs(p[1] - 29.7) < 0.01}
    assert back and not back & behind.shown([picture(0, 0, 0)])


def test_a_camera_just_inside_a_wall_moves_out(place):
    assert place.shown([picture(0, 12, 180)])


def test_the_start_must_lie_in_the_street():
    with pytest.raises(ValueError):
        Place(LAT, LON, [house(-5, -5, 5, 5)])
