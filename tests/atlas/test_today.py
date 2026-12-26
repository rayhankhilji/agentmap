import json

import numpy as np
import pytest

from agentmap.atlas import today
from agentmap.atlas.streets import square_of
from agentmap.core import LatLon
from agentmap.overhead import sources

SQUARE = [[[4.0, 45.0], [5.0, 45.0], [5.0, 46.0], [4.0, 46.0], [4.0, 45.0]]]
DRAWN = [[[4.0, 45.0], [5.0, 45.0], [5.2, 45.5], [5.0, 46.0], [4.0, 46.0], [4.0, 45.0]]]


def test_a_bounding_box_is_a_claim_and_an_outline_is_not():
    both = {"type": "MultiPolygon", "coordinates": [SQUARE, DRAWN]}
    assert [c for _, c in today.split(both, False)] == [True, False]
    assert all(c for _, c in today.split(both, True))
    assert not any(c for _, c in today.split(["FR"], False))


def test_every_exception_names_a_source_that_exists():
    known = {s.id for s in sources.catalog()} | {c.id for c in today.cities.catalog()}
    assert not (today.CLAIMED.keys() | today.FINEST_IN_TOWNS.keys()) - known
    drawn = today.areas()
    assert set(drawn) == set(today.MEASURES) and all(drawn.values())


def test_squares_are_covered_as_overhead_itself_would_say():
    pytest.importorskip("rasterio")
    lat = np.array([45.76, 48.86, 40.71, 6.45, 51.5, -33.87, 23.8])
    lon = np.array([4.83, 2.34, -74.0, 3.39, -0.12, 151.2, 90.4])
    got = today.burn([p for p, _ in today.areas()["aerial_1m"]], square_of(lon, lat))
    for i in range(len(lat)):
        found = sources.covering(LatLon(lat=lat[i], lon=lon[i]))
        assert got[i] == any(s.gsd_m <= 1 and s.bands != "relief" for s in found)
    assert got.tolist() == [True, True, True, False, False, True, False]


def test_a_tile_counts_by_its_ground_and_only_once(monkeypatch):
    pytest.importorskip("pyproj")
    from agentmap.overhead import dynamic

    corners = np.array([[500_000, 3_000_000], [500_000, 3_000_000], [500_384, 3_000_000]])
    monkeypatch.setattr(dynamic, "_earthview", lambda: {"40N": corners})
    lon = np.linspace(56.9, 57.1, 25)
    square = np.unique(square_of(*(v.ravel() for v in np.meshgrid(lon, np.linspace(27.0, 27.2, 25)))))
    share = today.ground_of_tiles(square)
    lat = np.radians(90 - (square // today.COLUMNS + 0.5) / today.GRID)
    ground = (share * (111_195 / today.GRID) ** 2 * np.cos(lat)).sum()
    assert ground == pytest.approx(2 * 384**2, rel=0.02)
    assert today.epsg_of("40N") == 32640 and today.epsg_of("56S") == 32756


def test_an_average_is_over_people_and_a_claim_stays_apart():
    h = object.__new__(today.Homes)
    h.people = np.array([3.0, 1.0, 4.0])
    h.sure = {"aerial_1m": np.array([1.0, 0.0, 0.0])}
    h.claim = {"aerial_1m": np.array([0.0, 1.0, 0.0])}
    out = h.average(np.array([0, 0, 1]), 2)
    assert out["aerial_1m.covered"].tolist() == [0.75, 0.0]
    assert out["aerial_1m.claimed"].tolist() == [0.25, 0.0]
    assert json.dumps(today.rows(out, lambda i: {"name": i}))


def test_outlines_count_by_the_ground_they_cover():
    """A drone's picture of a tenth of a square must not fill it, and two on top of each other count once."""
    side = 1 / today.GRID
    west, north = today.OFFSET / today.GRID + 10, 50 - today.OFFSET / today.GRID
    square = np.array([40 * today.GRID * today.COLUMNS + 190 * today.GRID + i for i in range(3)])

    def box(a, b):
        x, y = (west + a * side, west + b * side), (north, north - side)
        return {"type": "Polygon", "coordinates": [[(x[0], y[0]), (x[1], y[0]), (x[1], y[1]), (x[0], y[1])]]}

    got = today.ground_of_outlines([box(0, 0.25), box(0, 0.25), box(0.5, 1.5)], square)
    assert np.allclose(got, [0.75, 0.5, 0], atol=0.01)
