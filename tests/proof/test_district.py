"""The district score has to follow the camera: right side only, nothing through a building, nothing without a picture."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("district", Path(__file__).parents[2] / "proof/score/district.py")
district = importlib.util.module_from_spec(spec)
spec.loader.exec_module(district)


def way(i, tags, *points):
    return {"type": "way", "id": i, "tags": tags, "geometry": [{"lat": y / 111200, "lon": x / 111320} for x, y in points]}


STREET = way(1, {"highway": "residential"}, (0, -100), (0, 100))


def picture(n, y, wide):
    return {"id": str(n), "lat": y / 111200, "lon": 0, "drive": "a", "time": str(n), "wide": wide, "heading": 180}


def see(archive, *extra):
    streets, buildings = district.pieces(0, 0, [STREET, *extra])
    return streets, district.shown(streets, buildings, district.cameras(0, 0, archive).values())


def test_all_round_pictures_show_both_sides():
    streets, found = see([picture(n, n * 10 - 100, 360) for n in range(10, 31)])
    assert len(streets) == 40 and {streets[i][2] for i in found} == {"left", "right"}
    streets, found = see([picture(n, n * 10 - 200, 360) for n in range(10, 31)])
    assert len(found) == 40


def test_recorded_heading_is_not_trusted():
    streets, found = see([picture(n, n * 10 - 150, 60) for n in range(10, 13)])  # drives north, claims south
    assert found and all(streets[i][4] > -50 for i in found)


def test_no_picture_no_side_and_walls_hide():
    assert see([])[1] == set()
    wall = way(2, {"building": "yes"}, (4, -100), (5, -100), (5, 100), (4, 100), (4, -100))
    streets, found = see([picture(n, n * 10 - 200, 360) for n in range(10, 31)], wall)
    assert {streets[i][2] for i in found} == {"left"}
