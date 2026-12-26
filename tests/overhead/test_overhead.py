import io
import struct
import zlib

import numpy as np
import pytest
from PIL import Image

from agentmap.core import Frame, LatLon
from agentmap.overhead import cities, cog, dates, gltf, prisms, proj, readers, sight, sources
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
        ("8/27/2024", "2024-08-27"),
        ("2020131231", None),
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


def _tileset(folder, at):
    """A red box 10 m wide and 20 m high on the place, and a finer green one to replace it."""
    import json

    import trimesh

    from agentmap.overhead import cities

    turn = Frame(origin=at)._rotation().T
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = turn, cities.ecef(at.lat, at.lon, 100.0)
    for name, colour in (("coarse", (255, 0, 0, 255)), ("fine", (0, 255, 0, 255))):
        box = trimesh.creation.box((10, 20, 10))  # y up, as glTF has it
        box.apply_translation((0, 10, 0))
        look = trimesh.visual.material.PBRMaterial(baseColorFactor=colour)
        box.visual = trimesh.visual.TextureVisuals(uv=np.zeros((len(box.vertices), 2)), material=look)
        (folder / f"{name}.glb").write_bytes(box.export(file_type="glb"))
    volume = {"box": [0, 0, 10, 5, 0, 0, 0, 5, 0, 0, 0, 10]}
    fine = {"boundingVolume": volume, "geometricError": 0, "content": {"uri": "fine.glb"}}
    root = {
        "boundingVolume": volume, "geometricError": 16, "refine": "REPLACE", "transform": m.T.ravel().tolist(),
        "content": {"uri": "coarse.glb"}, "children": [fine],
    }  # fmt: skip
    (folder / "tileset.json").write_text(json.dumps({"asset": {"version": "1.0"}, "root": root}))


@pytest.mark.parametrize("detail, colour", [(2.0, (255, 0, 0)), (0.1, (0, 255, 0))])
def test_a_3d_city_comes_in_metres_and_as_fine_as_asked(tmp_path, monkeypatch, detail, colour):
    from urllib.parse import urlparse

    from agentmap.overhead import cities

    at = LatLon(lat=35.0, lon=139.0)
    _tileset(tmp_path, at)
    fetch = lambda url, **_: (tmp_path / urlparse(url).path.lstrip("/")).read_bytes()  # noqa: E731
    monkeypatch.setitem(
        cities._TREES, "3dtiles", lambda c, p: cities._tileset("http://x/tileset.json", p, np.eye(4), fetch)
    )
    city = next(c for c in cities.catalog() if c.id == "nl-3dbag-lod22")
    got = cities._block(city, cities._Place(at, 50, detail, 50), 100)
    xyz = np.concatenate([p.xyz for p in got.parts])
    assert got.parts[0].color == colour
    assert np.allclose(xyz.min(0), (-5, -5, 0), atol=0.01) and np.allclose(xyz.max(0), (5, 5, 20), atol=0.01)
    assert abs(got.frame.origin.alt - 100) < 0.01
    assert got.glb()[:4] == b"glTF"
    # Seen from the south, 10 m of box at 95 m fill a tenth of a picture 90 degrees wide, on both sides of the middle.
    from agentmap.overhead.stage import _model

    depth, rgb, _ = _model(got, (0, -100, 10), 0, 0, 90, 380, 380)
    seen = np.isfinite(depth.reshape(380, 380))
    assert seen[190].sum() == 20 and seen[:, 190].sum() == 40 and seen[190, 180] and seen[190, 199]
    assert abs(depth.min() - 95) < 0.01 and tuple(rgb.max(0)) == colour


def test_3d_cities_cover_their_own_tests():
    from agentmap.overhead import cities

    for c in cities.catalog():
        assert c.terms.quote and c.license.url
        for lat, lon in c.tests:
            assert sources.covers(c.area, LatLon(lat=lat, lon=lon)), c.id


def test_only_triangles_that_hang_apart_are_dropped():
    def ground(z):
        xyz = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float) + (0, 0, z)
        return gltf.Part(xyz, np.array([[0, 1, 2]]), None, None, (9, 9, 9))

    town = [ground(z % 40) for z in range(2000)]
    assert len(cities._without_strays([*town, ground(-140)], 0.0)) == 2000
    cliff = [ground(-z) for z in range(0, 140, 10)]
    assert len(cities._without_strays([*town, *cliff], 0.0)) == 2014


def test_a_tower_with_holes_in_its_laser_roof_stands_as_clean_prisms():
    from shapely.geometry import box

    bare = np.zeros((200, 200), np.float32)  # half a metre a cell, 100 m across
    top = bare.copy()
    top[60:140, 60:140] = 60
    top[80:120, 80:120] = 150
    top[95:98, 95:98] = np.nan  # glass
    top[70:73, 70:73] = 1
    found, stands = prisms.from_laser([box(-20, -20, 20, 20)], top, bare, 50, 0.5)
    assert [(round(p.high), round(p.outline.area, -2)) for p in found] == [(60, 1600), (150, 400)]
    assert stands[100, 100] and not stands[10, 10]
    roofs, walls, _ = prisms.triangles(found)
    assert np.isfinite(roofs).all() and walls[..., 2].min() < 0
    cut = prisms.in_front(np.array([[[-1.0, 0, 0], [3, 1, 0], [3, -1, 0]]]), 0.5)
    assert len(cut) == 2 and cut[..., 0].min() == 0.5


def test_files_come_out_of_a_zip_on_a_server_one_by_one(monkeypatch):
    import zipfile

    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w") as z:
        z.writestr("a/packed.txt", b"x" * 5000, zipfile.ZIP_DEFLATED)
        z.writestr("a/stored.txt", b"as it is")
    data = b"before" + raw.getvalue()
    monkeypatch.setattr(cities, "ranged", lambda url, start, size: data[start : start + size])
    read = cities._reader(cities._Far("http://zip", 6, len(data) - 6))
    assert read("a/packed.txt") == b"x" * 5000 and read("a/stored.txt") == b"as it is"
    with pytest.raises(cities.AgentMapError):
        read("a/none.txt")


def test_a_camera_asks_only_for_what_it_sees():
    eye = sight.Eye.make(0, -300, 200, 0, -35, 60, 1400)
    assert eye.need(0, 0, 10) and eye.need(0, -900, 10) is None and eye.need(-400, -250, 10) is None
    assert eye.need(0, 600, 10) > 1.5 * eye.need(0, 0, 10)
    west, south, east, north = sight.seen([eye], 1000)
    assert south > -310 and north > 500 and abs(west + east) < 1
    down = sight.Eye.make(0, 0, 200, 0, -90, 60, 1400)
    assert down.half == np.pi and down.need(0, -50, 5)


def test_medians_agree_with_the_textbook():
    from scipy.ndimage import median_filter

    from agentmap.overhead.march import median

    z = np.random.default_rng(1).normal(size=(40, 50)).astype(np.float32)
    assert np.array_equal(median(z, 5), median_filter(z, 5, mode="nearest"))


def test_new_zealand_sheets_by_place():
    from agentmap.overhead import proj, stac

    for lat, lon, sheet in (
        (-36.8485, 174.7633, "BA32"),
        (-41.2866, 174.7756, "BQ31"),
        (-43.5321, 172.6362, "BX24"),
    ):
        x, y = proj.project(2193, np.array(lat), np.array(lon))
        assert stac.name(float(x), float(y), 50000) == sheet
    assert stac.name(988000 + 32 * 24000 + 1, 6234000 - 1, 1000) == "AS32_1000_0101"
    assert stac.name(988000 + 33 * 24000 - 1, 6234000 - 36000 + 1, 500) == "AS32_500_100100"


def test_webp_tiles_get_the_channels_the_file_promises():
    from PIL import Image

    from agentmap.overhead.cog import Cog, Level

    data = io.BytesIO()
    Image.new("RGB", (16, 16), (200, 10, 10)).save(data, "WEBP")
    level = Level(16, 16, 16, 16, {259: (50001,), 277: (4,), 324: (0,)})
    tile = Cog.__new__(Cog)._decode(level, data.getvalue(), 0)
    assert tile.shape == (16, 16, 4) and (tile[..., 3] == 255).all()


def test_a_forecast_of_walls():
    from agentmap.overhead import forecast

    def share(heights, height, pitch):
        back = height / np.tan(np.radians(-pitch))
        return forecast.walls(heights, 600, sight.Eye.make(0, -back, height, 0, pitch, 60, 1400), pitch, 60)

    town = np.zeros((600, 600), np.float32)
    assert share(town, 300, -35) == 0
    blocks = np.arange(600) % 40 < 30
    town[np.ix_(blocks, blocks)] = 80  # 60 m wide, 20 m apart
    slanting, steep = share(town, 300, -35), share(town, 300, -80)
    assert 0 < steep < slanting < 1
    limit = (steep + slanting) / 2
    height, pitch = forecast.better(town, 600, 300, 0, -35, 60, limit)
    assert (pitch < -35 or height > 300) and share(town, height, pitch) <= limit


def test_no_model_names_the_nearest():
    with pytest.raises(cities.AgentMapError, match="the nearest: fr-cergy-pontoise-mesh-2019"):
        cities.block(LatLon(lat=48.8584, lon=2.2945), 50)


def test_a_shift_is_measured_and_taken_out(monkeypatch):
    from scipy.ndimage import gaussian_filter

    from agentmap.overhead import readers, register

    noise = gaussian_filter(np.random.default_rng(3).normal(size=(400, 400)), 3)
    noise = noise / np.abs(noise).max()
    moved = np.roll(noise, (-14, -4), (0, 1))  # 14 rows up is north, 4 columns left is west
    east, north = register.shift(register._window(moved), register._window(noise), 1.0, clear=1.25)
    assert (round(east), round(north)) == (-4, 14)
    unrelated = gaussian_filter(np.random.default_rng(4).normal(size=(400, 400)), 3)
    assert register.shift(register._window(unrelated), register._window(noise), 1.0, clear=1.25) is None

    s = next(s for s in sources.catalog() if s.access.kind == "wms").model_copy(
        update={"shift_m": (-4.0, 14.0)}
    )
    asked = []

    def reader(a, w):
        asked.append(w.center)
        raise readers.AgentMapError("enough")

    monkeypatch.setitem(readers.READERS, "wms", reader)
    at = LatLon(lat=25.0, lon=55.0)
    with pytest.raises(readers.AgentMapError):
        readers.read(s, readers.Window(at, 100, 100, 1))
    x, y = proj.to_local(at, asked[0].lat, asked[0].lon)
    assert abs(float(x) + 4) < 0.01 and abs(float(y) - 14) < 0.01


def test_which_judge_is_believed():
    from agentmap.overhead.register import decide

    assert decide((-5, 11), (-4, 14)) == {"shift_m": (-4, 14), "position_error_m": 3.0}
    assert decide((-2, -3), (25, -18))["shift_m"] == (-2, -3)
    assert decide(None, None) == {}


def test_whose_pictures_count():
    from agentmap.overhead.dynamic import credible

    assert credible("uav", "somebody", 0.05, "DJI Mavic 3")
    assert credible("satellite", "Maxar", 0.35, "WV03") and credible("aircraft", "Parks Canada", 0.15)
    assert not credible("satellite", "somebody", 0.15)  # no satellite sees this
    assert not credible("aircraft", "somebody", 0.15) and not credible("uav", "somebody", 0.5)
    assert not credible("uav", "somebody", 0.05, "", "Google Satellite export")


def test_a_square_fits_the_picture():
    from agentmap.overhead.tools import _height

    assert round(2 * _height(400, -90) * np.tan(np.radians(30)) * 0.75) == 400
    slanting = _height(130, -35) / np.sin(np.radians(35))
    assert 130 < 2 * slanting * np.tan(np.radians(30)) < 150


def test_textures_shrink_while_they_are_read():
    from PIL import Image

    from agentmap.overhead import gltf

    a = np.zeros((512, 1024, 3), np.uint8)
    a[:, 512:] = 200
    for kind in ("WEBP", "JPEG", "PNG"):
        data = io.BytesIO()
        Image.fromarray(a).save(data, kind)
        packed = gltf.Packed(data.getvalue())
        assert packed.size == (1024, 512) and packed.pixels().shape == a.shape
        for k in (4, 5, 60):
            small = packed.pixels(k)
            assert abs(small.shape[1] - 1024 / k) < 0.5 * 1024 / k
            assert small[0, 0].max() < 10 and small[-1, -1].min() > 190


def test_strips_do_not_show():
    from agentmap.overhead import readers

    at = LatLon(lat=48.0, lon=7.0)
    x, y = (float(v) for v in proj.project(3857, np.array(48.0), np.array(7.0)))
    ramp = np.tile(np.linspace(0, 250, 900)[:, None, None], (1, 900, 3)).astype(np.uint8)
    raster = readers.Raster(ramp, np.ones((900, 900), bool), 3857, x - 900, y + 900, 2, 2)
    rgb, ok = readers.warp(raster, readers.Window(at, 600, 600, 1))
    assert ok.all() and np.abs(np.diff(rgb[:, 300, 0].astype(int))).max() <= 1


def test_a_town_published_twice_is_loaded_once():
    from agentmap.overhead.cities import _finest

    sets = [("13103", None, "3", "a"), ("13103", None, "2", "b"), ("14100", "14103", "2", "c")]
    named = [dict(zip(("city_code", "ward_code", "lod", "url"), s, strict=True)) for s in sets]
    assert sorted(_finest(named)) == ["a", "c"]


def test_a_picture_is_cut_to_what_is_used():
    from agentmap.overhead import cities, gltf

    image = np.arange(100 * 200 * 3, dtype=np.uint32).reshape(100, 200, 3)
    uv = np.array([[0.5, 0.25], [0.6, 0.25], [0.5, 0.5]])
    part = gltf.Part(np.zeros((3, 3)), np.array([[0, 1, 2]]), uv.copy(), image)
    cities._trim(part)
    h, w = part.image.shape[:2]
    assert h < 35 and w < 30
    for old, new in zip(uv, part.uv, strict=True):
        a = image[round(old[1] * 100), round(old[0] * 200)]
        assert (a == part.image[round(new[1] * h), round(new[0] * w)]).all()


def test_a_look_does_not_wait_for_a_slow_forecast(monkeypatch):
    import time

    from agentmap.overhead import forecast

    at = LatLon(lat=1, lon=1)
    monkeypatch.setattr(forecast, "raised", lambda at, half: time.sleep(1))
    start = time.monotonic()
    assert forecast.soon(at, 100, wait_s=0.05) is None and time.monotonic() - start < 0.5
    monkeypatch.setattr(forecast, "raised", lambda at, half: "heights")
    assert forecast.soon(at, 100) == "heights"


def test_tiles_that_are_not_there_are_not_all_asked_for(monkeypatch):
    from agentmap.core import AgentMapError
    from agentmap.overhead import readers
    from agentmap.overhead.model import Access

    asked = []

    def missing(url, *a, **k):
        asked.append(url)
        raise AgentMapError("404")

    monkeypatch.setattr(readers, "get", missing)
    window = readers.Window(LatLon(lat=35, lon=139), 4000, 4000, 4.9)
    with pytest.raises(AgentMapError):
        readers._tiles(Access(kind="tiles", url="https://example.org/{z}/{x}/{y}.png"), window)
    assert len(asked) == 5


def test_pieces_of_a_far_file_are_asked_for_once(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    data = np.random.default_rng(1).integers(0, 256, 3_000_000, np.uint8).tobytes()
    asked, broken = [], [True]

    def ranged(url, start, size):
        asked.append((start, size))
        if broken[0]:
            raise cities.AgentMapError("busy")
        return data[start : start + size]

    monkeypatch.setattr(cities, "ranged", ranged)
    monkeypatch.setattr(cities, "tail", lambda url, size: (data[-size:], len(data)))
    far = cities._Far("http://zip")
    with pytest.raises(cities.AgentMapError):
        far.part(0, 10)
    broken[0] = False
    asked.clear()
    wanted = [(k * 40_000, 50_000) for k in range(74)] + [(len(data) - 100, 500)]
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(lambda w: far.part(*w), wanted))
    assert got == [data[a : a + n] for a, n in wanted]
    assert sum(n for _, n in asked) <= len(data) and len(set(asked)) == len(asked)


def test_a_glaring_roof_is_not_a_gap_where_gaps_are_not_painted(monkeypatch):
    from agentmap.overhead import readers, sources

    toronto = next(s for s in sources.catalog() if s.id == "ca-toronto-ortho")
    rgb = np.random.default_rng(0).integers(0, 200, (256, 256, 3), np.uint8)
    rgb[:, :128] = 255
    window = readers.Window(LatLon(lat=43.6426, lon=-79.3871), 256, 256, 1)
    x, y = (float(v) for v in proj.project(3857, np.array(43.6426), np.array(-79.3871)))
    raster = readers.Raster(
        np.repeat(np.repeat(rgb, 2, 0), 2, 1), np.ones((512, 512), bool), 3857, x - 256, y + 256, 1, 1
    )
    monkeypatch.setitem(readers.READERS, "tiles", lambda a, w: raster)
    assert readers.read(toronto, window)[1].all()
    paints = toronto.model_copy(update={"access": toronto.access.model_copy(update={"paints_gaps": True})})
    assert readers.read(paints, window)[1].mean() < 0.6


def test_a_map_drawn_around_a_picture_is_no_picture(monkeypatch):
    from agentmap.overhead import readers, sources

    city = next(s for s in sources.catalog() if s.id == "ar-buenos-aires-2017")
    rgb = np.random.default_rng(0).integers(0, 200, (512, 512, 3), np.uint8)
    lat, lon = -34.6165, -58.5307  # General Paz avenue, the city's western edge
    x, y = (float(v) for v in proj.project(3857, np.array(lat), np.array(lon)))
    raster = readers.Raster(rgb, np.ones((512, 512), bool), 3857, x - 1024, y + 1024, 4, 4)
    monkeypatch.setitem(readers.READERS, "tiles", lambda a, w: raster)
    seen = readers.read(city, readers.Window(LatLon(lat=lat, lon=lon), 1000, 1000, 4))[1]
    assert not seen[:, :60].any() and seen[125, 200:].all()


def test_sources_that_wait_are_not_offered():
    import json
    from importlib.resources import files

    waiting = json.loads((files("agentmap.overhead") / "catalog" / "waiting.json").read_text("utf-8"))
    assert waiting and all(s["waits_for"] for s in waiting)
    assert not {s["id"] for s in waiting} & {s.id for s in sources.catalog()}


def test_outlines_of_single_pictures_name_nobody():
    from agentmap.overhead import dynamic

    found = dynamic.outlines()
    assert len(found) > 10_000
    told = {"geometry", "gsd_m", "captured", "kind", "license", "commercial", "programme", "box"}
    assert all(set(f) == told for f in found)
    assert all(len(f["geometry"]["coordinates"][0]) >= 4 for f in found)


def test_a_tower_is_not_cut_off():
    from shapely import box

    from agentmap.overhead import forecast

    for pitch, height in ((-35, 87), (-20, 85), (-60, 150)):
        up = forecast.back_off(height, 125, pitch, 60)
        back = up / np.tan(np.radians(-pitch))
        above_axis = np.degrees(np.arctan2(125 - up, back)) - pitch
        assert up >= height and above_axis < np.degrees(np.arctan(0.75 * np.tan(np.radians(30))))
    assert forecast.back_off(87, 10, -35, 60) == 87  # a house changes nothing
    assert forecast.back_off(87, 800, -35, 60) == 3 * 87

    church, house = (box(-50, -20, 50, 20) - box(-25, -10, 25, 10), 125.0), (box(60, 0, 70, 10), 9.0)
    raised = forecast.Raised(300, [], 2, 0, 1, 50, [], [church, house])
    assert raised.top(0, 0, 5) == 125 and raised.top(66, 5) == 9 and raised.top(200, 200) == 0


def test_no_credit_is_a_placeholder(monkeypatch):
    import re

    from agentmap.overhead import api

    asked = LatLon(lat=48.86, lon=2.341)
    monkeypatch.setattr(api.dates, "lookup", lambda s, at: ("2024-08-27", 0.2) if s.dates else (None, None))
    every = [e for s in sources.catalog() for e in api.editions(s)] + list(cities.catalog())
    said = {s.id: (api.credited(s, asked) if hasattr(s, "dates") else s).license.attribution for s in every}
    # What terms write where a value belongs, in the languages of the catalogue.
    blank = (
        r"[{}<>]|\.\.\.|…|\b(date|datum|data de|fecha|année|jahr|jaar|year|yyyy|jjjj|aaaa|xxxx|nom d|name of"
        r"|insert|last update|mise à jour|demanded|required|todo|tbd)\b|\[(?!Daten bearbeitet\])"
    )
    assert not {k: v for k, v in said.items() if re.search(blank, v or "", re.I) or v != (v or "").strip()}
    assert said["fr-ign-bdortho"] == "IGN - BD ORTHO, 2024"
    assert said["fr-ign-bdortho@2016/2020"] == "IGN - BD ORTHO, 2016-2020"


def test_a_picture_that_shows_too_little_says_so_first():
    from agentmap.overhead import api
    from agentmap.overhead.model import Above

    at = LatLon(lat=53.8678, lon=10.685)
    assert next(iter(Above.model_fields)) == "gaps"
    assert "too coarse" in api._blur(10, 267, at)[0].what and not api._blur(0.2, 267, at)
    coarse = [s for s in sources.covering(at) if s.gsd_m >= 9]
    assert coarse and not api._others(coarse, set(), 267)
    assert api._others(coarse, set(), 5000)


def test_a_service_that_was_silent_is_not_a_place_without_pictures(monkeypatch):
    from agentmap.core.http import HttpError
    from agentmap.overhead import api

    at = LatLon(lat=51.0548, lon=3.7213)
    sharp = next(s for s in sources.covering(at) if s.id == "be-vlg-winter")
    coarse = next(s for s in sources.covering(at) if s.gsd_m == 10)
    window = api.Window(at, 100, 100, 1)

    def answers(error):
        def read(s, w):
            if s.id == sharp.id:
                raise error
            return np.full((100, 100, 3), 90, np.uint8), np.ones((100, 100), bool)

        monkeypatch.setattr(api, "read", read)
        monkeypatch.setattr(api.dynamic, "sentinel2", lambda *a: [])
        return [
            api.picture(window, candidates=c, floor=f) for c, f in (([sharp], False), ([sharp, coarse], True))
        ]

    for got in answers(HttpError("the host did not answer in time")):
        assert "did not answer" in got.missed and "0.15 m" in got.missed
        assert api._missed(got, at)
    for error in (
        HttpError("not found", 404),
        HttpError("forbidden", 403),
        api.AgentMapError("an empty one"),
    ):
        assert not any(got.missed for got in answers(error))
