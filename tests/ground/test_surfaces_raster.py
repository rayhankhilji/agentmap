"""The shared raster helpers and the small decisions of each survey source. No network."""

import numpy as np
import pytest

from agentmap.core import AgentMapError

pytest.importorskip("rasterio")

from agentmap.ground import net
from agentmap.ground.grid import Bounds, Grid
from agentmap.ground.surfaces import _raster as r
from agentmap.ground.surfaces import ahn, canada, england, flanders, linz, norway, swisstopo, usgs

SOURCES = [ahn, canada, england, flanders, linz, norway, swisstopo, usgs]


@pytest.fixture(autouse=True)
def own_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTMAP_CACHE", str(tmp_path))


def tiff(z, left=0.0, top=0.0, step=1.0, nodata=None, epsg=28992) -> bytes:
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin

    z = np.asarray(z, np.float32)
    with MemoryFile() as f:
        with f.open(
            driver="GTiff",
            height=z.shape[0],
            width=z.shape[1],
            count=1,
            dtype="float32",
            crs=f"EPSG:{epsg}",
            transform=from_origin(left, top, step, step),
            nodata=nodata,
        ) as d:
            d.write(z, 1)
        return bytes(f.read())


def test_no_data_becomes_nan_and_real_heights_stay():
    z = r.clean([[-9999, -32767, 3.4028235e38, np.inf], [0, -6.7, 4000, 77]], nodata=77)
    assert np.isnan(z[0]).all() and np.isnan(z[1, 3])
    assert z[1, :3].tolist() == pytest.approx([0, -6.7, 4000])


def test_paste_joins_tiles_and_leaves_gaps_empty():
    a = Grid(np.array([[1, np.nan], [3, 4]], np.float32), 0, 2, 1, 28992)
    b = Grid(np.array([[9, 5], [9, 6]], np.float32), 1, 2, 1, 28992)
    out = r.paste([a, None, b], (0, -1, 4, 2), 1, 28992)
    want = [[1, 9, 5, np.nan], [3, 4, 6, np.nan], [np.nan] * 4]
    np.testing.assert_array_equal(out.z, np.array(want, np.float32))
    assert r.paste([None], (0, 0, 2, 2), 1, 28992) is None


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
def test_tiff_inside_a_multipart_answer(newline):
    body = tiff([[1, 2]])
    head = newline.join(
        [b"--wcs", b"Content-Type: text/xml", b"", b"<x/>", b"--wcs", b"Content-ID: 1.tif", b""]
    )
    got = r._tiff_part(head + newline + body + newline + b"--wcs--")
    assert r.read_tiff(got, 28992).z.tolist() == [[1, 2]]


def test_error_page_is_asked_again_and_then_reported(monkeypatch):
    ages = []

    def page(url, params=None, *, max_age_days=30, **kw):
        ages.append(max_age_days)
        return b"<Exception><Text>out of   order</Text></Exception>"

    monkeypatch.setattr(net, "fetch", page)
    with pytest.raises(AgentMapError, match=r"example\.org returned no raster: out of order"):
        r.fetch_tiff("https://example.org/wcs", {}, 28992)
    assert ages == [30, 0]


def test_missing_file_is_not_a_failed_service(monkeypatch):
    def fail(url, **kw):
        raise AgentMapError(f"x answered {url} as usual for /a")

    monkeypatch.setattr(net, "fetch", fail)
    assert r.fetch_optional("404") is None
    with pytest.raises(AgentMapError):
        r.fetch_optional("500")


@pytest.mark.parametrize("module", SOURCES, ids=lambda m: m.__name__.rsplit(".", 1)[1])
def test_failure_reaches_the_caller(module, monkeypatch):
    def fail(*a, **kw):
        raise AgentMapError("x answered 503 as usual for /a")

    monkeypatch.setattr(net, "fetch", fail)
    b = module.SOURCE.bounds
    lat, lon = (b.south + b.north) / 2, (b.west + b.east) / 2
    with pytest.raises(AgentMapError):
        module.SOURCE.fetch(Bounds(lat, lon, lat + 0.001, lon + 0.001))


def test_ahn_takes_the_newest_generation_of_each_sheet(monkeypatch):
    box = r.project(Bounds(52.3728, 4.8936, 52.3738, 4.8946), 28992, 0.5)
    left, top = box[0] // 1000 * 1000, box[1] // 1000 * 1000 + 1000
    asked = []

    def serve(url, **kw):
        asked.append(url)
        if "AHN5_KM" not in url:
            raise AgentMapError("x answered 403 as usual for /a")
        return tiff(np.full((2000, 2000), 20 if "_R_" in url else 1), left, top, 0.5, -9999)

    monkeypatch.setattr(net, "fetch", serve)
    s = ahn.SOURCE.fetch(Bounds(52.3728, 4.8936, 52.3738, 4.8946))
    assert np.nanmedian(s.dsm.z) == 20 and np.nanmedian(s.dtm.z) == 1
    assert s.provenance.source_id.startswith("AHN5 ")
    assert s.provenance.license.id == "CC-BY-4.0" and s.provenance.captured_at is None
    assert not any("AHN4" in u for u in asked)


def test_ahn_outside_the_country_is_not_covered(monkeypatch):
    antwerp = Bounds(51.219, 4.402, 51.22, 4.403)

    def none(url, **kw):
        if url.endswith("index.html"):
            return b"<html>"
        raise AgentMapError("x answered 403 as usual for /a")

    monkeypatch.setattr(net, "fetch", none)
    assert ahn.SOURCE.fetch(antwerp) is None


def test_ahn_store_that_refuses_everything_is_a_failure(monkeypatch):
    def refuse(url, **kw):
        raise AgentMapError("x answered 403 as usual for /a")

    monkeypatch.setattr(net, "fetch", refuse)
    with pytest.raises(AgentMapError):
        ahn.SOURCE.fetch(Bounds(51.219, 4.402, 51.22, 4.403))


def test_swiss_sheets_take_the_newest_year_and_the_fine_grid():
    def item(year):
        name = f"swissalti3d_{year}_2600-1199"
        files = [f"{name}_{s}_2056_5728.{e}" for s in ("0.5", "2") for e in ("tif", "xyz.zip")]
        return {"id": name, "assets": {f: {"href": f"https://x/{f}"} for f in files}}

    got = swisstopo._newest({"features": [item(2019), item(2025), item(2022)]})
    assert got == {"2600-1199": (2025, "https://x/swissalti3d_2025_2600-1199_0.5_2056_5728.tif")}


@pytest.mark.parametrize(
    ("x", "y", "sheet"),
    [(1748700, 5427600, "BQ31"), (1757000, 5920300, "BA32"), (1492001, 6233999, "AS21")],
)
def test_new_zealand_map_sheets(x, y, sheet):
    assert linz._sheet(x, y) == sheet


def test_norwegian_zone_follows_the_longitude():
    assert [norway._zone(v) for v in (5.3, 10.7, 18.9, 29.7)] == [25832, 25832, 25833, 25835]


def test_canadian_date_only_when_the_newest_survey_holds_the_box():
    def project(name, year, east):
        ring = [[0, 0], [east, 0], [east, 1], [0, 1], [0, 0]]
        return {
            "id": name,
            "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {"datetime": f"{year}-05-01T12:00:00Z"},
        }

    old, new = project("old", 2015, 1), project("new", 2023, 0.5)
    assert canada._newest([old, new], Bounds(0.1, 0.1, 0.2, 0.2))["id"] == "new"
    assert canada._newest([old, new], Bounds(0.1, 0.4, 0.2, 0.6)) is None
    assert canada._newest([old, new], Bounds(0.1, 0.7, 0.2, 0.8))["id"] == "old"


def test_flanders_outside_the_extent_asks_nothing(monkeypatch):
    monkeypatch.setattr(net, "fetch", lambda *a, **k: pytest.fail("no request expected"))
    assert flanders.SOURCE.fetch(Bounds(51.6, 2.6, 51.601, 2.601)) is None


def test_every_source_states_its_licence():
    for m in SOURCES:
        for lic in [v for k, v in vars(m).items() if k in ("_LICENSE", "_BY", "_ZERO")]:
            assert lic.url and lic.attribution and lic.commercial and lic.derivatives
            assert not lic.share_alike
    assert len({m.SOURCE.id for m in SOURCES}) == len(SOURCES)


@pytest.mark.live
@pytest.mark.parametrize(
    ("module", "lat", "lon", "height", "within"),
    [
        (ahn, 51.9054, 4.4665, 185, 5),  # Euromast, Rotterdam
        (ahn, 53.2193, 6.5680, 97, 3),  # Martinitoren, Groningen
        (swisstopo, 47.3860, 8.5173, 126, 2),  # Prime Tower, Zurich, roof
        (flanders, 50.8467, 4.3525, 96, 4),  # town hall, Brussels
        (norway, 59.9122, 10.7550, 117, 9),  # Radisson Blu Plaza, Oslo
        (canada, 45.4972, -73.5702, 188, 12),  # Place Ville Marie, Montreal
        (linz, -36.8485, 174.7622, 328, 6),  # Sky Tower, Auckland
    ],
)
def test_live_known_heights(module, lat, lon, height, within):
    s = module.SOURCE.fetch(Bounds(lat - 0.0006, lon - 0.0009, lat + 0.0006, lon + 0.0009))
    q = 100 if module is not swisstopo else 95
    assert np.nanpercentile(s.dsm.z, q) - np.nanmedian(s.dtm.z) == pytest.approx(height, abs=within)
