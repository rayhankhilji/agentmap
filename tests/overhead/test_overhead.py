import io
import struct
import zlib

import numpy as np
import pytest
from PIL import Image

from agentmap.core import Frame, LatLon
from agentmap.overhead import cog, dates, proj, readers, sources
from agentmap.overhead.api import cost, editions, locate


@pytest.mark.parametrize(
    "epsg, lat, lon, x, y",
    [  # from PROJ
        (3857, 48.86, 2.34, 260487.6085, 6251139.6235),
        (32640, 25.3575, 55.388, 337793.7400, 2805511.5605),
        (2193, -41.2, 174.8, 1750927.5671, 5437478.7808),
        (2180, 52.2, 21.0, 636640.4670, 483432.2008),
    ],
)
def test_projections_return(epsg, lat, lon, x, y):
    a, b = proj.project(epsg, np.array([lat]), np.array([lon]))
    assert abs(a[0] - x) < 0.01 and abs(b[0] - y) < 0.01
    back = proj.unproject(epsg, a, b)
    assert abs(back[0][0] - lat) < 1e-9 and abs(back[1][0] - lon) < 1e-9


def test_local_metres_agree_with_the_core_frame():
    at = LatLon(lat=60.17, lon=24.94)
    lat, lon = proj.from_local(at, np.array([400.0]), np.array([-300.0]))
    x, y, _ = Frame(origin=at).to_local(LatLon(lat=float(lat[0]), lon=float(lon[0])))
    assert abs(x - 400) < 0.01 and abs(y + 300) < 0.01


def test_catalogue_is_valid_and_covers_its_own_tests():
    found = sources.catalog()
    assert len({s.id for s in found}) == len(found)
    for s in found:
        for lat, lon in s.tests:
            assert sources.covers(s.area, LatLon(lat=lat, lon=lon)), (s.id, lat, lon)
        assert s.terms.quote and s.terms.url.startswith("http")
        assert s.license.derivatives is not False


def test_newer_or_sharper_wins():
    s = sources.catalog()[0]
    old = s.model_copy(update={"captured": "1950"})
    blurred = s.model_copy(update={"gsd_m": s.gsd_m * 8})
    assert cost(s, 0) < cost(old, 0) and cost(s, 0) < cost(blurred, 0)
    assert cost(s, 50) == cost(blurred, 50)  # nobody sees the difference from up there


def test_editions_replace_only_what_differs():
    s = next(s for s in sources.catalog() if s.editions)
    year = editions(s)[1]
    assert year.id.startswith(s.id + "@") and year.access.kind == s.access.kind


def test_empty_paper_is_not_a_picture():
    rgb = np.full((200, 200, 3), 255, np.uint8)
    rgb[:, 100:] = np.random.default_rng(1).integers(0, 200, (200, 100, 3))
    mask = readers.blank(rgb)
    assert mask[:, :90].all() and not mask[:, 105:].any()
    rgb[:] = 100
    rgb[80:120, 80:120] = 255  # a white roof
    assert not readers.blank(rgb).any()


@pytest.mark.parametrize(
    "text, day",
    [
        ("2024-08-27Z", "2024-08-27"),
        ("20230601", "2023-06-01"),
        (1685577600000, "2023-06-01"),
        ("01.06.2023", "2023-06-01"),
        ("2019", "2019"),
        (None, None),
        ("unknown", None),
    ],
)
def test_dates_as_publishers_write_them(text, day):
    assert dates._day(text) == day


def test_view_ids_are_places():
    at = locate("above:-33.860000_151.210000_120_0_-90_60:some-source")
    assert (at.lat, at.lon) == (-33.86, 151.21)


def _tiff(pixels: np.ndarray, how: int) -> bytes:
    """A one-tile GeoTIFF in EPSG:32631 written by hand."""
    h, w, n = pixels.shape
    if how == 8:
        diff = pixels.copy()
        diff[:, 1:] -= pixels[:, :-1]
        body, predictor = zlib.compress(diff.tobytes()), 2
    else:
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, "TIFF", compression="tiff_lzw")
        im = Image.open(buffer)
        at, size = im.tag_v2[273], im.tag_v2[279]
        assert len(at) == 1
        body, predictor = buffer.getvalue()[at[0] : at[0] + size[0]], im.tag_v2.get(317, 1)
    tags = [
        (256, "H", [w]), (257, "H", [h]), (258, "H", [8] * n), (259, "H", [how]), (262, "H", [2]),
        (277, "H", [n]), (317, "H", [predictor]), (322, "H", [w]), (323, "H", [h]), (324, "I", [0]), (325, "I", [len(body)]),
        (33550, "d", [0.5, 0.5, 0]), (33922, "d", [0, 0, 0, 450000, 5412000, 0]),
        (34735, "H", [1, 1, 0, 2, 1024, 0, 1, 1, 3072, 0, 1, 32631]),
    ]  # fmt: skip
    data_at = 8 + 2 + len(tags) * 12 + 4
    extra, entries = b"", b""
    kinds = {"H": 3, "I": 4, "d": 12}
    fixed = data_at + sum(len(v) * struct.calcsize(t) for _, t, v in tags if len(v) * struct.calcsize(t) > 4)
    for id, t, v in tags:
        if id == 324:
            v = [fixed]
        raw = struct.pack(f"<{len(v)}{t}", *v)
        if len(raw) > 4:
            entries += struct.pack("<HHII", id, kinds[t], len(v), data_at + len(extra))
            extra += raw
        else:
            entries += struct.pack("<HHI", id, kinds[t], len(v)) + raw.ljust(4, b"\0")
    return b"II*\0" + struct.pack("<IH", 8, len(tags)) + entries + b"\0\0\0\0" + extra + body


@pytest.mark.parametrize("how", [8, 5])
def test_cog_window(monkeypatch, how):
    pixels = np.random.default_rng(2).integers(0, 255, (64, 64, 3), np.uint8)
    pixels[:20] = 7  # long runs, so that LZW codes grow
    data = _tiff(pixels, how)
    monkeypatch.setattr(cog, "ranged", lambda url, start, size: data[start : start + size])
    f = cog.Cog("https://example.org/a.tif")
    assert f.epsg == 32631 and f.bounds == (450000, 5411968, 450032, 5412000)
    got, valid, left, top, sx, _ = f.window(450005, 5411980, 450015, 5411990, 0.5)
    assert (left, top, sx) == (450005, 5411990, 0.5) and valid.all()
    assert (got == pixels[20:40, 10:30]).all()


def test_earthview_index_knows_sharjah():
    from agentmap.overhead import dynamic

    zone, epsg = dynamic._zone(LatLon(lat=25.3575, lon=55.388))
    x, y = (float(v) for v in proj.project(epsg, 25.3575, 55.388))
    assert zone == "40N" and dynamic._tiles_in(zone, x, y, x, y)
    assert not dynamic._tiles_in(zone, 0, 0, 1, 1)


def test_a_wall_is_upright_and_the_ground_flat():
    pytest.importorskip("numba")
    from agentmap.overhead import march, solids
    from agentmap.overhead.stage import camera_rays

    n, step, half = 160, 0.5, 40.0
    inside = np.zeros((n, n), bool)
    inside[60:100, 60:100] = True  # 20 m wide, from -10 to +10 m
    side = solids.signed_distance(inside, step)
    roof, ground = np.full((n, n), 12.0, np.float32), np.zeros((n, n), np.float32)
    top = march.blocks(side, roof, ground)
    far = np.zeros((40, 40), np.float32)

    def shoot(origin, ray):
        ray = np.array([ray], np.float32) / np.linalg.norm(ray)
        t = march.hit(origin, ray, side, roof, ground, top, half, step, far, 500.0, 25.0, 0.0, 700.0)
        p = np.array(origin) + t[0] * ray[0]
        kind, gx, gy = march.describe(*(np.float32([v]) for v in p), side, roof, ground, half, step)
        return p, int(kind[0]), (float(gx[0]), float(gy[0]))

    p, kind, into = shoot((0.0, -35.0, 6.0), (0, 1, 0))  # level, from the south
    assert abs(p[1] + 10) < 0.3 and kind == 1 and into[1] > 0.95
    p, kind, _ = shoot((1.0, 2.0, 80.0), (0, 0, -1))
    assert abs(p[2] - 12) < 0.05 and kind == 2
    p, kind, _ = shoot((-20.0, 0.0, 80.0), (0, 0, -1))
    assert abs(p[2]) < 0.05 and kind == 0
    ahead = camera_rays(90, 0, 60, 3, 3)[1, 1]
    assert np.allclose(ahead, (1, 0, 0), atol=1e-6)
