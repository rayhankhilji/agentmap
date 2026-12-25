"""The rule of docs/board/atlas/method.md, on streets small enough to work out by hand."""

import numpy as np
import pyarrow as pa
import pytest
import shapely

pytest.importorskip("scipy")

from agentmap.atlas import coverage, streets
from agentmap.atlas.layout import SCALE
from agentmap.core import AgentMapError


def scene(lines, pictures):
    """Lines as lists of (x, y); pictures as (x, y, walk)."""
    points = np.array([p for line in lines for p in line], float)
    start = np.cumsum([0] + [len(line) for line in lines])
    x, y, walk = (np.array(c) for c in zip(*pictures, strict=True)) if pictures else (np.empty(0),) * 3
    seen = {"x": x.astype(float), "y": y.astype(float), "walk": walk.astype(bool)}
    seen |= {"sharp": np.zeros(len(x), bool), "recent": np.ones(len(x), bool)}
    _, _, metres, tiers = coverage.judge(seen, (points[:, 0], points[:, 1], start))
    return {"street": metres.sum()} | {n: metres[t].sum() for n, t in tiers.items()}


ROAD = [(0, 0), (1000, 0)]


def test_a_drive_covers_its_street_and_not_the_side_street():
    side = [(500, 0), (500, 300)]
    got = scene([ROAD, side], [(x, 3, True) for x in range(5, 1000, 10)])
    assert got["street"] == pytest.approx(1300)
    assert got["walk"] == pytest.approx(1000)
    assert got["photo"] == 0
    assert got["any_walk"] == pytest.approx(1010, abs=10)  # the naive rule reaches into the side street


def test_one_panorama_covers_thirty_metres():
    assert scene([ROAD], [(505, 4, True)])["walk"] == pytest.approx(30, abs=1)


def test_too_far_is_not_covered():
    assert scene([ROAD], [(500, 17, True)])["walk"] == 0
    assert scene([ROAD], [])["walk"] == 0


def test_photos_count_only_where_no_panorama_does():
    got = scene([ROAD], [(x, 0, x < 500) for x in range(5, 1000, 10)])
    assert got["walk"] == pytest.approx(510, abs=10)
    assert got["walk"] + got["photo"] == pytest.approx(1000)


def test_a_two_way_boulevard_is_half_covered_by_one_drive():
    other = [(1000, 12), (0, 12)]
    assert scene([ROAD, other], [(x, 1, True) for x in range(5, 1000, 10)])["walk"] == pytest.approx(1000)


def test_against_an_independent_computation():
    """The same rule with exact geometry instead of points: both must agree within the size of a piece."""
    r = np.random.default_rng(3)
    lines = [np.cumsum(r.normal(0, 40, (12, 2)), 0) + r.uniform(0, 1500, 2) for _ in range(40)]
    pictures = r.uniform(0, 1500, (3000, 2))
    got = scene([list(map(tuple, line)) for line in lines], [(x, y, True) for x, y in pictures])
    shapes = [shapely.LineString(line) for line in lines]
    reach: list[list] = [[] for _ in lines]
    for p in map(shapely.Point, pictures):
        d = [s.distance(p) for s in shapes]
        i = int(np.argmin(d))
        if d[i] <= coverage.NEAR:
            at = shapes[i].project(p)
            reach[i].append((max(at - coverage.ALONG, 0), min(at + coverage.ALONG, shapes[i].length)))
    want = 0.0
    for spans in reach:
        end = 0.0
        for a, b in sorted(spans):
            want += max(b - max(a, end), 0)
            end = max(end, b)
    assert got["street"] == pytest.approx(sum(s.length for s in shapes))
    assert got["walk"] == pytest.approx(want, rel=0.03)


def test_lengths_and_lines_from_overture_geometry():
    lines = [
        shapely.LineString([(2.0, 48.0), (2.0, 48.01)]),
        shapely.LineString([(2, 48), (2.01, 48), (2.02, 48)]),
    ]
    lon, lat, start = streets.decode(pa.array([shapely.to_wkb(s, byte_order=1) for s in lines], pa.binary()))
    assert start.tolist() == [0, 2, 5] and lat[1] == 48.01
    key, metres = streets.lengths(lon, lat, start, np.array([0, 5]))
    by_class = {c: metres[key % 32 == c].sum() for c in (0, 5)}
    assert by_class[0] == pytest.approx(1111.9, abs=0.3)  # geodesic lengths
    assert by_class[5] == pytest.approx(1492.51, abs=0.05)
    west, south, east, north = coverage.edges(
        *divmod(int(streets.square_of(np.array([2.0]), np.array([48.0]))[0]), 43200)
    )
    assert (
        west <= 2.0 < east and south < 48.0 <= north and (east - west) * SCALE == pytest.approx(SCALE / 120)
    )


def test_a_resumed_census_stays_with_its_release(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(streets, "files_of", lambda release: (asked.append(release) or release or "new", []))
    streets.fetch(tmp_path, 1)
    streets.fetch(tmp_path, 1)
    assert asked == [None, "new"]
    with pytest.raises(AgentMapError, match="empty folder"):
        streets.fetch(tmp_path, 1, release="other")
