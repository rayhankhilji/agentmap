"""Modelled heights and laser photons, on small synthetic answers in the services' own formats."""

import io
import json
import struct
import zipfile

import numpy as np
import pytest

from agentmap.core import AgentMapError
from agentmap.ground.grid import Bounds

shapely = pytest.importorskip("shapely")
pytest.importorskip("pyproj")

from agentmap.ground.sources import icesat, openheights  # noqa: E402

SHARJAH = Bounds(25.3498, 55.3805, 25.3652, 55.3955)


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTMAP_CACHE", str(tmp_path))


def ring(x, y, r, clockwise=True):
    p = [(x - r, y - r), (x - r, y + r), (x + r, y + r), (x + r, y - r), (x - r, y - r)]
    return p if clockwise else p[::-1]


def shapefile(shapes):
    """A zipped shapefile of [(rings, height)], written to the published layout."""
    body, table = b"", b""
    for i, (rings, height) in enumerate(shapes):
        xy = np.array([p for r in rings for p in r], "<f8")
        starts = np.cumsum([0] + [len(r) for r in rings[:-1]])
        record = struct.pack("<i4d2i", 5, *xy.min(0), *xy.max(0), len(rings), len(xy))
        record += np.array(starts, "<i4").tobytes() + xy.tobytes()
        body += struct.pack(">2i", i + 1, len(record) // 2) + record
        table += b" " + f"{i:24d}".encode() + f"{height:24.15f}".encode()

    def field(name):
        return name.encode().ljust(11, b"\0") + b"N" + bytes(4) + bytes([24, 15]) + bytes(14)

    head = struct.pack("<4BIHH20x", 3, 125, 4, 25, len(shapes), 32 + 64 + 1, 49)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("t.shp", bytes(100) + body)
        z.writestr("t.dbf", head + field("FID") + field("Height") + b"\r" + table)
    return out.getvalue()


def test_globfp_reads_only_the_box_and_keeps_holes(tmp_path, monkeypatch):
    name = "1638_55.0_25.0_60.0_30.0_AE_IR_MU.zip"
    path = tmp_path / "ground" / "globfp" / name
    path.parent.mkdir(parents=True)
    path.write_bytes(
        shapefile(
            [
                ([ring(56.5, 25.3, 0.001)], 9.0),
                ([ring(55.388, 25.3575, 0.001), ring(55.388, 25.3575, 0.0005, False)], 24.5),
                ([ring(55.390, 25.3575, 0.0001)], 0.0),
            ]
        )
    )
    files = [{"name": name, "size": 1, "download_url": "unused"}]
    files.append({"name": "786_1.25_48.75_2.5_50.0_FR.zip", "size": 1, "download_url": "unused"})
    monkeypatch.setattr(openheights, "_GLOBFP_PARTS", (1,))
    monkeypatch.setattr(openheights.http, "get", lambda *a, **k: json.dumps({"files": files}).encode())
    (r,) = openheights.height_claims(SHARJAH, ["globfp"])
    assert r.height == 24.5 and r.year == 2020 and r.per_building
    assert r.error is None and r.checked_error == 15.5
    assert r.footprint.area == pytest.approx(0.002**2 - 0.001**2)
    assert r.provenance.source_id == "1638/1" and r.provenance.license.id == "CC-BY-4.0"


def test_globfp_refuses_a_tile_that_is_too_big(monkeypatch):
    files = [{"name": "1638_55.0_25.0_60.0_30.0_AE.zip", "size": 9e8, "download_url": "unused"}]
    monkeypatch.setattr(openheights, "_GLOBFP_PARTS", (1,))
    monkeypatch.setattr(openheights.http, "get", lambda *a, **k: json.dumps({"files": files}).encode())
    with pytest.raises(AgentMapError, match="900 MB"):
        openheights.globfp(SHARJAH)


def test_raster_cells_become_records_and_the_window_is_cached(tmp_path, monkeypatch):
    rasterio = pytest.importorskip("rasterio")
    path = tmp_path / "h.tif"
    a = np.array([[120, -32767], [0, 35]], np.int16)
    t = rasterio.Affine(0.01, 0, 55.38, 0, -0.01, 25.37)
    with rasterio.open(path, "w", "GTiff", 2, 2, 1, "EPSG:4326", t, "int16", nodata=-32767) as d:
        d.write(a, 1)
    real = rasterio.open
    monkeypatch.setattr(rasterio, "open", lambda p, *a, **k: real(path))
    first = openheights.wsf3d(SHARJAH)
    path.unlink()
    assert [r.height for r in openheights.wsf3d(SHARJAH)] == [r.height for r in first]
    assert [round(r.height, 1) for r in first] == [12.0, 3.5]
    assert not first[0].per_building and first[0].meaning == openheights.CELL_MEAN
    assert first[0].footprint.bounds == pytest.approx((55.38, 25.36, 55.39, 25.37))


def test_tempo_tile_name():
    assert [u.rsplit("/", 1)[1] for u in openheights.tempo_tiles(SHARJAH)] == ["L15-1339E-1173N.tif"]


def pass_over_a_roof(roof=18.0, ground=-34.0, tower=None):
    """Photons every 0.7 m along a line of 700 m, with a roof in the middle, as OpenAltimetry returns them."""
    rng = np.random.default_rng(1)
    lat = 25.354 + np.arange(0, 700, 0.7) / 111_132
    z = np.full(len(lat), ground)
    on = abs(lat - 25.357) < 0.0002
    z[on] += roof
    if tower:
        z[on & (lat > 25.357)] = ground + tower
    z += rng.normal(0, 0.1, len(z))
    rows = [[float(a), 55.388, float(b)] for a, b in zip(lat, z, strict=True)]
    stray = [
        [float(a), 55.388, float(b)]
        for a, b in zip(lat[::40], rng.uniform(-90, 90, len(lat[::40])), strict=True)
    ]
    series = [
        {"name": "High", "data": rows},
        {"name": "Low", "data": stray},
        {"name": "Noise", "data": stray},
    ]
    return json.dumps([{"beam_name": "gt1l", "series": series}, {"beam_name": "gt1r", "series": []}]).encode()


@pytest.mark.parametrize(("tower", "expected"), [(None, 18.0), (60.0, 60.0)])
def test_laser_measures_the_roof_it_crosses(tower, expected):
    (beam,) = icesat.parse(pass_over_a_roof(tower=tower), 532, "2021-07-28")
    street = beam.lat < 25.3565
    assert np.nanmedian(beam.height[street]) == pytest.approx(0, abs=0.1)
    crossed = shapely.box(55.3878, 25.3568, 55.3882, 25.3572)
    aside = shapely.box(55.3890, 25.3568, 55.3894, 25.3572)
    found = icesat.roofs(icesat.Photons([beam]), [aside, crossed])
    assert list(found) == [1]
    assert found[1].height == pytest.approx(expected, abs=0.2)
    assert found[1].year == 2021 and found[1].provenance.source_id == "532/2021-07-28/gt1l"


def test_photons_survives_a_timeout_and_prefers_tracks_that_hit(monkeypatch):
    asked = []

    def answer(url, params=None, **_):
        if url.endswith("getTracks"):
            return b'{"output": {"track": [265, 532]}}'
        if url.endswith("dates"):
            return json.dumps({"dates": [f"202{i}-01-01" for i in range(1, 6)]}).encode()
        asked.append(params["trackId"])
        if len(asked) == 3:
            raise AgentMapError("504")
        return pass_over_a_roof() if params["trackId"] == 532 else b"[]"

    monkeypatch.setattr(icesat.http, "get", answer)
    got = icesat.photons(SHARJAH, max_requests=5)
    assert asked == [265, 532, 532, 532, 532] and len(got.failed) == 1 and len(got.beams) == 3


def test_photons_raises_when_the_service_is_down(monkeypatch):
    def answer(url, params=None, **_):
        if url.endswith("getTracks"):
            return b'{"output": {"track": [532]}}'
        if url.endswith("dates"):
            return b'{"dates": ["2021-01-01"]}'
        raise AgentMapError("504")

    monkeypatch.setattr(icesat.http, "get", answer)
    with pytest.raises(AgentMapError, match="none of 1"):
        icesat.photons(SHARJAH)


@pytest.mark.live
@pytest.mark.parametrize("source", ["wsf3d", "tempo"])
def test_live_rasters_cover_sharjah(source):
    records = openheights.height_claims(SHARJAH, [source])
    assert len(records) > 100 and max(r.height for r in records) > 8


@pytest.mark.live
def test_live_tracks():
    assert 532 in icesat.tracks(SHARJAH)
