"""The point cloud reader against a tiny survey made here: one block of 30 m on flat ground at 100 m."""

import io
import json

import numpy as np
import pytest

from agentmap.core import AgentMapError

laspy = pytest.importorskip("laspy")
pytest.importorskip("rasterio")

from pyproj import Transformer  # noqa: E402

from agentmap.ground import net  # noqa: E402
from agentmap.ground.grid import Bounds, Grid  # noqa: E402
from agentmap.ground.surfaces import usgs  # noqa: E402

LAT, LON = 38.6, -90.2
WHERE = Bounds(LAT - 0.0004, LON - 0.0005, LAT + 0.0004, LON + 0.0005)
EPSG = 26915


def scene():
    """Points in UTM: ground, a 20 x 20 m roof, a tree over its edge, and echoes that must not count."""
    e, n = Transformer.from_crs(4326, EPSG, always_xy=True).transform(LON, LAT)
    gx, gy = (v.ravel() for v in np.meshgrid(np.arange(-60, 60, 0.4), np.arange(-60, 60, 0.4)))
    roof = (abs(gx) < 10) & (abs(gy) < 10)
    z = np.where(roof, 130.0, 100.0)
    kind = np.where(roof, 6, 2)
    extra = np.array(
        [
            [5.1, 5.1, 134.0, 5],  # a branch over the roof
            [30.1, 30.1, 900.0, 18],  # high noise
            [-30.1, 30.1, 20.0, 7],  # low noise
            [30.1, -30.1, 180.0, 1],  # a bird
        ]
    )
    x, y = np.r_[gx, extra[:, 0]] + e, np.r_[gy, extra[:, 1]] + n
    return e, n, x, y, np.r_[z, extra[:, 2]], np.r_[kind, extra[:, 3]].astype(np.uint8)


def laz(x, y, z, kind, seconds) -> bytes:
    head = laspy.LasHeader(point_format=6, version="1.4")
    head.offsets, head.scales = [x.min(), y.min(), 0], [0.01, 0.01, 0.01]
    las = laspy.LasData(head)
    las.x, las.y, las.z, las.classification = x, y, z, kind
    las.gps_time = np.full(len(x), seconds)
    out = io.BytesIO()
    las.write(out, do_compress=True)
    return out.getvalue()


@pytest.fixture
def survey(monkeypatch):
    def build(unit=1.0):
        e, n, x, y, z, kind = scene()
        mx, my = Transformer.from_crs(EPSG, 3857, always_xy=True).transform(x, y)
        cx, cy = Transformer.from_crs(4326, 3857).transform(LAT, LON)
        half = len(x) // 2
        side = 512
        # Two levels, the deeper ones listed in a file of their own.
        deep = "1-1-1-0"
        files = {
            "ept.json": json.dumps(
                {
                    "bounds": [cx - 300, cy - 300, 0, cx - 300 + side, cy - 300 + side, side],
                    "dataType": "laszip",
                    "srs": {"horizontal": "3857"},
                }
            ).encode(),
            "ept-hierarchy/0-0-0-0.json": json.dumps({"0-0-0-0": half, deep: -1, "1-9-9-0": 5}).encode(),
            f"ept-hierarchy/{deep}.json": json.dumps({deep: len(x) - half}).encode(),
            "ept-data/0-0-0-0.laz": laz(mx[::2], my[::2], z[::2] / unit, kind[::2], 2.0e8),
            f"ept-data/{deep}.laz": laz(mx[1::2], my[1::2], z[1::2] / unit, kind[1::2], 2.0e8),
        }

        def serve(url, *a, **kw):
            name = url.split("/TEST_2017/")[1]
            if name not in files:
                raise AgentMapError("x answered 404 as usual for /a")
            return files[name]

        monkeypatch.setattr(net, "fetch", serve)
        box = (round(e) - 25.0, round(n) - 25.0, round(e) + 35.0, round(n) + 35.0)
        flat = Grid(np.full((400, 400), 100, np.float32), box[0] - 100, box[3] + 100, 1, EPSG)
        return e, n, usgs._surface(usgs._Cloud.open("TEST_2017"), box, EPSG, flat)

    return build


@pytest.mark.parametrize("unit", [1.0, 0.3048])
def test_roof_height_place_and_date(survey, unit):
    e, n, (grid, spread, when) = survey(unit)
    assert grid.epsg == EPSG and grid.step == 1.0
    assert grid.sample([e], [n])[0] == pytest.approx(130, abs=0.02)
    assert grid.sample([e + 20], [n])[0] == pytest.approx(100, abs=0.02)
    # The roof is 20 m wide in real metres, not in the longer ones of Web Mercator.
    assert (grid.z > 120).sum() == pytest.approx(400, abs=45)
    # Branch, noise and bird are gone.
    assert np.nanmax(grid.z) == pytest.approx(130, abs=0.02) and np.nanmin(grid.z) > 99.9
    assert spread < 0.02
    assert when.year == 2018


def test_heights_that_fit_no_unit_are_refused(survey):
    assert survey(0.7)[2] is None


def test_unit_needs_enough_ground():
    assert usgs._unit(np.ones(10), np.ones(10)) is None
    near_sea = np.random.default_rng(1).normal(0, 0.05, 1000)
    assert usgs._unit(near_sea, near_sea) is None  # at 0 m both units look alike


def test_deepest_level_is_left_out_when_over_budget(monkeypatch):
    cloud = usgs._Cloud("x", [0, 0, 0, 100, 100, 100])
    counts = {(0, 0, 0, 0): 10, (1, 0, 0, 0): 20, (1, 1, 1, 0): 20, (2, 0, 0, 0): 90}
    monkeypatch.setattr(usgs, "_MAX_POINTS", 60)
    monkeypatch.setattr(cloud, "nodes", lambda box: counts)
    take, density = cloud.chosen((0, 0, 100, 100))
    assert len(take) == 3 and density == pytest.approx(50 / 100**2)


@pytest.mark.parametrize(
    ("name", "year"),
    [
        ("USGS_LPC_IL_4County_Cook_2017_LAS_2019", 2017),
        ("CA_LosAngeles_1_B23", 2023),
        ("WA_KingCo_1_2021", 2021),
        ("ARRA-CA_GoldenGate_2010", 2010),
        ("NY_NewYorkCity", 0),
    ],
)
def test_year_from_the_name(name, year):
    assert usgs._year(name) == year


def test_newest_survey_that_covers_the_box_comes_first(monkeypatch):
    def feature(name, west, east):
        ring = [[west, 0], [east, 0], [east, 1], [west, 1], [west, 0]]
        return {
            "properties": {"name": name, "url": f"https://x/{name}/ept.json"},
            "geometry": {"type": "Polygon", "coordinates": [ring]},
        }

    index = [
        feature("A_2012", 0, 1),
        feature("B_2023", 0, 0.5),
        feature("C_2018", 0, 1),
        feature("D_2024", 3, 4),
    ]
    monkeypatch.setattr(net, "fetch", lambda *a, **k: json.dumps({"features": index}).encode())
    assert usgs._surveys(Bounds(0.4, 0.4, 0.6, 0.6)) == ["C_2018", "A_2012", "B_2023"]


def test_gps_time():
    assert usgs._when(np.array([2.0e8])).year == 2018
    assert usgs._when(np.array([1.2e9])).year == 2018
    assert usgs._when(np.array([345600.0])) is None  # seconds of the week
    assert usgs._when(np.empty(0)) is None


def test_islands_have_their_own_height_datum():
    def at(lat, lon):
        return usgs._vertical(Bounds(lat, lon, lat, lon))

    assert at(40.7, -74) == "EPSG:5703"
    assert at(18.47, -66.1) == "EPSG:6641" and at(18.34, -64.9) == "EPSG:6642"
    assert at(21.3, -157.9) == "EPSG:5714"


@pytest.mark.live
@pytest.mark.parametrize(
    ("lat", "lon", "height"),
    [(38.6247, -90.1848, 192), (47.6205, -122.3493, 184)],  # Gateway Arch, Space Needle
)
def test_live_known_heights(lat, lon, height):
    s = usgs.SOURCE.fetch(Bounds(lat - 0.0007, lon - 0.0009, lat + 0.0007, lon + 0.0009))
    assert np.nanmax(s.dsm.z) - np.nanmedian(s.dtm.z) == pytest.approx(height, abs=4)
