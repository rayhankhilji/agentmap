"""The whole path from catalogue to file, against a made-up city served from memory."""

import io
import json
import re
from types import SimpleNamespace
from typing import get_args, get_type_hints

import httpx
import numpy as np
import pytest
from PIL import Image

from agentmap import street
from agentmap.core import AgentMapError, Frame, LatLon, View, Workspace, discover
from agentmap.street import api, facades, mvt, tools
from agentmap.street.car import Outline
from agentmap.street.net import Net
from agentmap.street.place import Place
from agentmap.street.sources import amsterdam, kartaview, mapillary
from agentmap.street.sources.base import license_for
from agentmap.street.sources.panoramax import Panoramax

HERE = LatLon(lat=48.86, lon=2.341)
N = 12


def _varint(n):
    out = b""
    while True:
        n, b = n >> 7, n & 127
        out += bytes([b | (128 if n else 0)])
        if not n:
            return out


def _field(number, payload):
    return _varint(number << 3 | 2) + _varint(len(payload)) + payload


def _tile(layer, features, extent=1 << 20):
    """Encode [(properties, kind, [ring of tile pixels])], the reverse of what `mvt` reads."""
    keys, values, body = [], [], b""
    for props, rings in features:
        tags = b""
        for k, v in props.items():
            raw = _field(1, v.encode()) if isinstance(v, str) else _varint(5 << 3) + _varint(int(v))
            keys.append(k)
            values.append(raw)
            tags += _varint(len(keys) - 1) + _varint(len(values) - 1)
        geometry, x, y = b"", 0, 0
        for ring in rings:
            for i, (px, py) in enumerate(ring):
                if i == 0:
                    geometry += _varint(1 << 3 | 1)
                elif i == 1:
                    geometry += _varint((len(ring) - 1) << 3 | 2)
                for d in (px - x, py - y):
                    geometry += _varint((d << 1) ^ (d >> 63))
                x, y = px, py
        body += _field(2, _field(2, tags) + _field(4, geometry))
    body = _field(1, layer.encode()) + body
    body += b"".join(_field(3, k.encode()) for k in keys) + b"".join(_field(4, v) for v in values)
    return _field(3, body + _varint(5 << 3) + _varint(extent))


def _pixel(lat, lon, z, x, y, extent=1 << 20):
    n = 2**z
    fx = (lon + 180) / 360 * n - x
    fy = (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * n - y
    return round(fx * extent), round(fy * extent)


def city(request: httpx.Request) -> httpx.Response:
    url = str(request.url)
    ids = [f"pic{i}" for i in range(N)]
    spots = {k: (HERE.lat + (i - N / 2) * 3 / 111_320, HERE.lon) for i, k in enumerate(ids)}
    if url.endswith("/planet"):
        return httpx.Response(200, json={"tiles": ["https://tiles.openfreemap.org/t/{z}/{x}/{y}.pbf"]})
    if "/t/14/" in url:
        x, y = mvt.tile_of(HERE.lat, HERE.lon, 14)
        if f"/{x}/{y}.pbf" not in url:
            return httpx.Response(204)
        east, north = 1 / 73_250, 1 / 111_320  # degrees per metre

        def ring(*metres):
            return [_pixel(HERE.lat + n * north, HERE.lon + e * east, 14, x, y) for e, n in metres]

        houses = ring((8, -30), (8, 30), (20, 30), (20, -30))  # clockwise, as tiles have it
        return httpx.Response(
            200,
            content=_tile("building", [({"render_height": 12}, [houses])])
            + _tile("transportation_name", [({"name": "Test Street"}, [ring((0, -15), (0, 15))])]),
        )
    if "api.kartaview.org" in url:
        return httpx.Response(200, json={"result": {"data": []}})
    if "/map/15/" in url:
        x, y = mvt.tile_of(HERE.lat, HERE.lon, 15)
        if f"/{x}/{y}.mvt" not in url:
            return httpx.Response(404)
        props = {
            "ts": "2025-05-08 09:00:00+00",
            "heading": 0,
            "type": "equirectangular",
            "h_pixel_density": 6,
        }
        pictures = [({"id": k, "first_sequence": "s", **props}, [[_pixel(*spots[k], 15, x, y)]]) for k in ids]
        return httpx.Response(200, content=_tile("pictures", pictures))
    if "/search" in url:
        wanted = request.url.params["ids"].split(",")
        items = []
        for k in wanted:
            links = {q: {"href": f"https://files.example.org/{k}-{q}.jpg"} for q in ("thumb", "sd", "hd")}
            items.append(
                {
                    "id": k,
                    "geometry": {"coordinates": [spots[k][1], spots[k][0]]},
                    "assets": links,
                    "collection": "s",
                    "providers": [{"name": "City survey", "roles": ["producer"]}],
                    "properties": {
                        "datetime": "2025-05-08T09:00:00+00:00",
                        "license": "etalab-2.0",
                        "view:azimuth": 0,
                        "exif": {"Exif.GPSInfo.GPSImgDirection": "25/100"},
                        "pers:interior_orientation": {
                            "field_of_view": 360,
                            "sensor_array_dimensions": [2160, 1080],
                        },
                    },
                }
            )
        return httpx.Response(200, content=json.dumps({"features": items}))
    if "files.example.org" in url:
        noise = np.random.default_rng(1).integers(0, 255, (1080, 2160, 3), np.uint8)
        out = io.BytesIO()
        Image.fromarray(noise).save(out, "JPEG")
        return httpx.Response(200, content=out.getvalue())
    return httpx.Response(404)


@pytest.fixture
def ws(tmp_path, monkeypatch):
    monkeypatch.setattr("agentmap.street.seen.available", lambda: False)  # its model would be fetched
    monkeypatch.setattr(api, "net", lambda: Net(tmp_path / "cache", httpx.MockTransport(city)))
    return Workspace(tmp_path / "ws")


def test_walk_makes_files_with_licence_and_exact_pose(ws):
    r = street.walk(HERE, street="test street", length_m=30, every_m=6, ws=ws)
    assert r.count == 12 and r.licenses == {"etalab-2.0": 12}
    v = r.views[1]
    assert v.extra["side"] == "right" and v.camera.heading == pytest.approx(90, abs=0.5)
    assert v.extra["wall_m"] == pytest.approx(8, abs=0.2)
    assert v.provenance.license.attribution == "City survey, via Panoramax"
    with Image.open(ws.path(v.path)) as im:
        assert im.size == (1600, 1200)
        assert "City survey, via Panoramax, etalab-2.0" == im.getexif()[0x8298]
    assert all(ws.path(p).exists() for p in r.preview)


def test_where_pictures_only_look_along_the_street_those_are_given(ws, monkeypatch):
    real = api.plan.walk_shots
    none_aside = lambda vp, place, line, every, look: (  # noqa: E731
        ([], [("left and right", 0.0, 30.0)]) if "left" in look else real(vp, place, line, every, look)
    )
    monkeypatch.setattr(api.plan, "walk_shots", none_aside)
    r = street.walk(HERE, street="Test Street", length_m=30, every_m=10, ws=ws)
    assert r.count == 8 and {v.extra["side"] for v in r.views} == {"ahead", "back"}
    assert any("looks along the street" in g.why for g in r.gaps)


def test_the_same_walk_again_makes_nothing_new(ws, monkeypatch):
    street.walk(HERE, street="Test Street", length_m=30, every_m=10, ws=ws)
    monkeypatch.setattr("agentmap.street.shots._take", lambda *_: pytest.fail("made again"))
    assert street.walk(HERE, street="Test Street", length_m=30, every_m=10, ws=ws).count == 8


def test_all_angles_on_a_facade(ws):
    r = street.angles(LatLon(lat=HERE.lat, lon=HERE.lon + 10 / 73_250), limit=5, rectified=1, ws=ws)
    assert r.facade_width_m == pytest.approx(60, abs=0.5)
    assert r.count == 5 and r.seen_by == N
    assert all(45 < v.camera.heading < 135 for v in r.views)
    flat = r.rectified[0]
    # As wide as the facade plus its margins, at the stated scale.
    assert flat.width * flat.extra["metres_per_pixel"] == pytest.approx(60 * 1.08, rel=0.01)


def test_every_side_of_a_building_is_shown_or_named_as_missing(ws):
    r = street.around(LatLon(lat=HERE.lat, lon=HERE.lon + 14 / 73_250), limit=8, ws=ws)
    sides = [v for v in r.views if v.extra.get("side") != "whole"]
    assert len(r.views) - len(sides) == (
        0 if any(g.what.startswith("a view of the building") for g in r.gaps) else 1
    )
    facing = {round(v.extra["side_facing"] / 90) % 4 for v in sides}
    missing = [g.what for g in r.gaps if g.what.startswith("the side")]
    # The wall is 8 m from the cameras, whichever point of the house was named.
    assert min(v.extra["distance_m"] for v in sides) == pytest.approx(8, abs=0.5)
    assert 1 in facing and len(facing) + len(missing) == 4
    assert any("facing 270" in m and "60 m wide" in m for m in missing)  # the back
    for v in sides:
        if v.extra.get("rectified"):
            assert v.camera.heading == pytest.approx(v.extra["side_facing"], abs=1) and v.camera.pitch == 0


def test_a_picture_full_of_lorry_ranks_below_a_clear_one():
    def view(**shows):
        extra = {"quality": {"brightness": 0.5, "sharpness": 0.5, "foliage": 0}, "px_per_m": 40}
        return SimpleNamespace(extra=extra | {"shows": {"vehicle": 0, "tree": 0, "wall": 0} | shows})

    clear, half, full = view(wall=0.7), view(wall=0.6, vehicle=0.4), view(wall=0.2, vehicle=0.8)
    assert api.usefulness(clear) > 2 * api.usefulness(half) > 4 * api.usefulness(full)


def test_fetch_leads_from_a_cut_view_back_to_the_whole_panorama(ws):
    r = street.walk(HERE, street="Test Street", length_m=10, every_m=5, ws=ws)
    (whole,) = [v for v in street.fetch(r.views[:1], ws=ws)]
    assert whole.id == r.views[0].provenance.parents[0]
    assert Image.open(ws.path(whole.path)).size == (2160, 1080)


def test_an_empty_place_is_answered_with_gaps_not_errors(ws):
    nowhere = LatLon(lat=10, lon=10)
    assert street.coverage(nowhere).pictures == 0
    r = street.walk(nowhere, to=LatLon(lat=10.001, lon=10), ws=ws)
    assert r.count == 0 and r.gaps
    assert street.angles(nowhere, ws=ws).gaps


def test_look_stands_on_the_street_and_knows_the_ways_on(ws):
    r = street.look("48.86,2.341", ws=ws)
    assert r.asked_distance_m < 2 and r.street == "Test Street"
    assert sorted(round(w.heading / 180) % 2 for w in r.ways) == [0, 1]
    assert min(abs(r.heading), abs(r.heading - 180), abs(r.heading - 360)) < 1  # along the street
    with Image.open(ws.path(r.preview)) as im:
        assert im.size == (1400, 1050)


def test_look_goes_on_from_a_view_until_pictures_end(ws):
    first = street.look("48.86,2.341", heading=0, ws=ws)
    then = street.look(first.id, move_m=8, ws=ws)
    assert 6 <= then.moved_m <= 12 and then.lat > first.lat
    end = street.look(first.id, move_m=200, ws=ws)
    assert end.moved_m < 25 and any("no picture further on" in g.why for g in end.gaps)


def test_look_faces_a_place(ws, monkeypatch):
    monkeypatch.setattr(api, "_hidden", lambda *_: (True, None, 0.0))
    house = LatLon(lat=HERE.lat, lon=HERE.lon + 14 / 73_250)
    r = street.look(house, ws=ws)  # from where all of it fits, so not from the nearest spot
    toward = np.degrees(np.arctan2((house.lon - r.lon) * 73_250, (house.lat - r.lat) * 111_320))
    assert r.target_visible and r.heading == pytest.approx(toward, abs=r.hfov / 2)
    assert street.look("48.86,2.341", toward=house, ws=ws).heading == pytest.approx(90, abs=15)


def test_a_picture_faces_the_way_that_was_asked_even_after_a_move(ws):
    r = street.look("48.86,2.341", heading=30, move_m=12, ws=ws)
    assert r.heading == 30 and r.moved_heading in (0, 360)
    assert any("straight on at heading 30" in g.what for g in r.gaps)
    onward = street.look("48.86,2.341", move_m=12, ws=ws)
    assert onward.heading == pytest.approx(onward.moved_heading, abs=1)


def test_look_says_when_the_place_to_face_is_behind_a_building(ws, monkeypatch):
    monkeypatch.setattr(api, "_hidden", lambda *_: (True, None, 0.0))
    front = LatLon(lat=HERE.lat, lon=HERE.lon + 8 / 73_250)
    behind = LatLon(lat=HERE.lat, lon=HERE.lon + 40 / 73_250)
    assert street.look("48.86,2.341", toward=front, ws=ws).target_visible
    r = street.look("48.86,2.341", toward=behind, ws=ws)
    assert r.target_visible is False and any("stands between" in g.why for g in r.gaps)


def test_look_takes_the_next_picture_when_a_file_is_gone(ws, monkeypatch):
    best = street.look("48.86,2.341", heading=0, ws=ws)
    gone = best.id.split(":")[2]
    detail = Panoramax.detail

    def some(self, views):
        return detail(self, [v for v in views if v.provenance.source_id != gone])

    monkeypatch.setattr(Panoramax, "detail", some)
    r = street.look("48.86,2.341", heading=0, ws=ws)
    assert r.preview and r.id != best.id and r.asked_distance_m < 5
    monkeypatch.setattr(Panoramax, "detail", lambda self, views: [])
    r = street.look("48.86,2.341", heading=0, ws=ws)
    assert r.id is None and "no longer has the files" in r.gaps[0].why


def test_the_view_is_tilted_past_the_camera_car_unless_a_pitch_is_asked(ws, monkeypatch):
    roof = Outline(bottom=[0.62] * 48, top=[0] * 48)  # begins 21.6 degrees below the horizon
    monkeypatch.setattr("agentmap.street.car.of_drive", lambda *_: roof)
    r = street.look("48.86,2.341", heading=0, ws=ws)
    # Along a street the view stays level, and the answer says how much of the car is left.
    assert r.pitch == 0 and r.hfov == 75 and "in the lowest 17 %" in r.camera_car
    r = street.walk(HERE, street="Test Street", length_m=20, every_m=10, ws=ws)
    assert all("tilted up" in v.extra["camera_car"] for v in r.views if v.extra["side"] == "left")
    r = street.look("48.86,2.341", heading=0, pitch=0, ws=ws)
    assert r.pitch == 0 and r.camera_car is None


def test_only_pictures_without_share_alike(ws, monkeypatch):
    tile = Panoramax._from_tile

    def licensed(id):
        def make(self, p, at):
            view = tile(self, p, at)
            licence = license_for(id, "someone")
            return view.model_copy(
                update={"provenance": view.provenance.model_copy(update={"license": licence})}
            )

        return make

    monkeypatch.setattr(Panoramax, "_from_tile", licensed("etalab-2.0"))
    r = street.look("48.86,2.341", no_share_alike=True, ws=ws)
    assert r.preview and r.license == "etalab-2.0"
    for refused in ("CC-BY-SA-4.0", "something else"):
        monkeypatch.setattr(Panoramax, "_from_tile", licensed(refused))
        r = street.look("48.86,2.341", no_share_alike=True, ws=ws)
        assert r.id is None and any(f"{N} from panoramax" in g.what for g in r.gaps)
        c = street.coverage(HERE, no_share_alike=True)
        assert c.pictures == 0 and any("left out" in g.what for g in c.gaps)
        assert street.look("48.86,2.341", ws=ws).preview  # any licence is the default


def test_which_sources_are_share_alike():
    assert kartaview.LICENSE.share_alike and mapillary._license("x").share_alike
    assert not amsterdam.LICENSE.share_alike
    assert license_for("CC-BY-SA-4.0", None).share_alike and not license_for("etalab-2.0", None).share_alike


def test_a_street_by_name_says_which_one_was_meant(ws):
    r = street.walk(HERE, street="test-st.", length_m=30, every_m=10, ws=ws)
    assert r.street == "Test Street" and r.count and len(r.route) > 1


def test_every_front_of_a_street_in_one_call(ws, monkeypatch):
    # The pictures here are noise, which looks like leaves.
    assert any(
        facades.GREEN in g.why for g in street.fronts(HERE, street="Test Street", length_m=40, ws=ws).gaps
    )
    monkeypatch.setattr(facades, "leafy", lambda *_: 0.0)
    doubtful = street.fronts(HERE, street="Test Street", length_m=40, ws=ws)
    assert doubtful.count == 0 and any(
        "confirm" in g.why for g in doubtful.gaps
    )  # the drawn walls have no ledges
    # Sixty metres of wall eight metres away fit into no picture, and a piece of it is not offered as the front.
    assert not any(f.oblique for f in doubtful.fronts if f.width_m > 50)
    monkeypatch.setattr(facades, "WORST", 3.0)
    r = street.fronts(HERE, street="Test Street", length_m=40, ws=ws)
    assert r.fronts and r.count == sum(f.preview is not None for f in r.fronts) > 0
    f = next(f for f in r.fronts if f.preview)
    with Image.open(ws.path(f.preview)) as im:  # every metre has the same size
        assert im.width * f.metres_per_pixel == pytest.approx(f.width_m * (1 + 0.08 / f.pieces), rel=0.03)
    assert f.license and f.captured and ws.path(r.preview[0]).exists()
    assert r.count == len(r.fronts) or r.gaps  # nothing is missing without a word


def test_a_coach_in_front_makes_it_stand_elsewhere_or_say_so(ws, monkeypatch):
    place = "48.86,2.3412"
    assert api._around(Net(), HERE, 340, None, None)[1].building_at(np.array([14.6, 0.0])) is not None
    monkeypatch.setattr(api, "_hidden", lambda *_: (True, None, 0.0))
    free = street.look(place, ws=ws)
    assert free.target_visible and not any("clear view" in g.what for g in free.gaps)
    monkeypatch.setattr(api, "_vehicles", lambda *_: 0.7)
    r = street.look(place, ws=ws)
    assert r.preview and any("vehicles fill" in g.why for g in r.gaps)


def test_two_pictures_seen_the_same_way_are_two_files(ws):
    first = street.look("panoramax:pic3", heading=1, pitch=0, ws=ws)
    second = street.look("panoramax:pic8", heading=1, pitch=0, ws=ws)
    assert first.preview != second.preview
    again = street.look("panoramax:pic3", heading=1, pitch=0, ws=ws)
    assert (again.preview, again.id, again.lat) == (first.preview, first.id, first.lat)
    # A record of the version in which they shared one file is not trusted.
    view = next(v for v in ws.all("views", View) if v.id == first.id)
    shared = "files/street/look/look_2025-05_h001_43d0.jpg"
    ws.path(shared).write_bytes(ws.path(second.preview).read_bytes())
    ws.put("views", view.model_copy(update={"path": shared}))
    assert street.look("panoramax:pic3", heading=1, pitch=0, ws=ws).preview == first.preview


def test_a_picture_from_above_is_a_place(ws):
    assert api.locate("above:48.8605_2.3424_150_0") == (LatLon(lat=48.8605, lon=2.3424), None)


def test_two_walks_on_one_street_do_not_share_a_folder(ws):
    first = street.walk(HERE, street="Test Street", length_m=30, every_m=10, ws=ws)
    second = street.walk(HERE, street="Test Street", length_m=30, every_m=6, ws=ws)
    assert first.folder != second.folder and not set(first.preview) & set(second.preview)


def test_look_where_nobody_took_a_picture(ws):
    r = street.look("10,10", ws=ws)
    assert r.id is None and "1 km" in r.gaps[0].why


def test_a_picture_without_a_direction_is_shown_as_it_is(ws, monkeypatch):
    full = Panoramax._from_item

    def without(self, item):
        view = full(self, item)
        return view.model_copy(update={"camera": view.camera.model_copy(update={"heading": None})})

    monkeypatch.setattr(Panoramax, "_from_item", without)
    tile = Panoramax._from_tile
    monkeypatch.setattr(Panoramax, "_from_tile", lambda self, p, at: tile(self, {**p, "heading": None}, at))
    r = street.look("48.86,2.341", ws=ws)
    assert r.preview and r.heading is None and "recorded none" in r.gaps[-1].why
    everything = street.nearby(HERE, 100, ws=ws)
    assert everything.count == N and everything.views[0].extra["distance_m"] < 2


def test_a_place_that_is_neither_id_nor_coordinates(ws, monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "agentmap.finds.places", None)
    with pytest.raises(AgentMapError, match="lat,lon"):
        street.look("somewhere nice", ws=ws)


def test_tools_are_registered():
    assert {"look", "collect", "street_coverage"} <= {t.name for t in discover()}


FACE = f"{HERE.lat},{HERE.lon + 10 / 73_250}"  # on the wall of the only house
SPOT = f"{HERE.lat},{HERE.lon}"


@pytest.mark.parametrize(
    ("what", "place", "more", "sides"),
    [
        ("sides", SPOT, {"length_m": 30, "every_m": 10}, {"left", "right"}),
        ("ahead", SPOT, {"length_m": 30, "every_m": 10}, {"ahead"}),
        ("fronts", SPOT, {"length_m": 40}, None),
        ("streets", SPOT, {"reach_m": 40, "limit": 12}, None),
        ("facade", FACE, {"limit": 5}, None),
        ("building", FACE, {"limit": 5}, None),
        ("nearby", SPOT, {"reach_m": 20, "limit": 5}, None),
    ],
)
def test_collect_does_each_thing_it_offers(ws, monkeypatch, what, place, more, sides):
    monkeypatch.setenv("AGENTMAP_HOME", str(ws.root))
    monkeypatch.setattr(facades, "WORST", 3.0)  # the pictures here are noise
    r = tools.collect(place, what, **more)
    assert r.count == len(r.views) > 0 or (what == "fronts" and r.count > 0)
    assert r.preview and all(ws.path(p).exists() for p in r.preview)
    assert all(ws.path(v.path).exists() and v.provenance.license.id == "etalab-2.0" for v in r.views)
    assert all(v.camera.position and v.camera.heading is not None for v in r.views)
    if sides:
        assert {v.extra["side"] for v in r.views} == sides
    if what == "fronts":
        assert {f.side for f in r.fronts} == {"right"} and any(f.width_m > 50 for f in r.fronts)
    if what in ("streets", "facade", "building"):  # the house stands east of the cameras
        assert any(45 < v.camera.heading < 135 for v in r.views)


def test_every_offer_of_collect_is_tried():
    offered = get_args(get_args(get_type_hints(tools.collect, include_extras=True)["what"])[0])
    tried = {p[0] for m in test_collect_does_each_thing_it_offers.pytestmark for p in m.args[1]}
    assert set(offered) == tried


def test_many_pictures_lost_for_one_reason_are_one_sentence():
    gap = api._failed(["panoramax:a: no answer", "panoramax:b: no answer", "kartaview:c: gone"], HERE)[0]
    assert (gap.what, gap.why) == ("3 pictures", "no answer (2 of them); gone")


def test_a_picture_named_by_id_is_the_one_shown(ws, monkeypatch):
    # The lists leave it out, as KartaView's do where others have enough.
    real = api.index

    def without(*a, **k):
        found = real(*a, **k)
        for f in found:
            f.views = [v for v in f.views if v.id != "panoramax:pic3"]
        return found

    monkeypatch.setattr(api, "index", without)
    assert street.look("panoramax:pic3", heading=1, ws=ws).id.startswith("street:panoramax:pic3:")


def test_kartaview_is_asked_only_where_others_have_next_to_nothing(monkeypatch):
    asked = []

    class Source:
        def __init__(self, name, n):
            self.name, self.n = name, n

        def index(self, area, **_):
            asked.append(self.name)
            return api.Found(source=self.name, views=[api._bare(self.name, str(i)) for i in range(self.n)])

    def run(n, quick):
        asked.clear()
        monkeypatch.setattr(api, "all_sources", lambda c: [Source("panoramax", n), Source("kartaview", 5)])
        return api.index(HERE, 100, quick=quick, client=Net())

    assert "KartaView was not asked" in run(30, False)[-1].problem and "kartaview" not in asked
    assert run(30, True) and "kartaview" not in asked
    assert run(3, True) and "kartaview" in asked
    # Many pictures further off are no picture here.
    monkeypatch.setattr(api, "_by_distance", lambda views, *_: [])
    assert run(30, True) and "kartaview" not in asked
    asked.clear()
    assert api.index(HERE, 340, quick=True, near_m=60, client=Net()) and "kartaview" in asked


def test_kartaview_pictures_are_covered_or_say_that_they_are_not(ws, monkeypatch):
    from types import SimpleNamespace

    from agentmap.finds import blur
    from agentmap.street import shots

    monkeypatch.setattr(shots, "COVER", ("panoramax",))
    done = SimpleNamespace(faces=2, plates=1, version="test 1")
    monkeypatch.setattr(blur, "blur", lambda im, panorama: SimpleNamespace(picture=im, **vars(done)))
    look = street.look("panoramax:pic3", heading=1, ws=ws)
    view = next(v for v in ws.all("views", View) if v.id == look.id)
    assert view.extra["privacy"] == {"faces_covered": 2, "plates_covered": 1, "by": "test 1"}
    assert "covered where detected" in view.extra["changed"]

    def fails(*a, **k):
        raise AgentMapError("no model")

    monkeypatch.setattr(blur, "blur", fails)
    bare = street.look("panoramax:pic4", heading=1, ws=ws)
    assert any("covering of faces" in g.what and g.why == "no model" for g in bare.gaps)


def test_a_doubtful_place_is_said_to_be_one(ws, monkeypatch):
    from types import SimpleNamespace

    from agentmap.finds import places

    assert api.doubt("48.86,2.341") is None and api.doubt("panoramax:pic3") is None
    meant = SimpleNamespace(doubt="it is 90 km from the town named", position=HERE)
    monkeypatch.setattr(places, "resolve", lambda _: meant)
    seen = tools._doubted(street.look("48.86,2.341", ws=ws), "The Fort, Sometown")
    assert seen.gaps[0].why == meant.doubt and "The Fort" in seen.gaps[0].what


def test_a_walk_goes_to_its_end_with_level_views_and_an_index(ws):
    r = street.walk(HERE, street="Test Street", length_m=26, every_m=10, look=("ahead",), ws=ws)
    assert r.length_m == pytest.approx(26, abs=1.1)
    assert r.views[-1].extra["at_m"] == pytest.approx(r.length_m, abs=0.1)
    assert all(v.camera.pitch == 0 for v in r.views) and {v.extra["side"] for v in r.views} == {"ahead"}
    table = ws.path(r.index).read_text().splitlines()
    assert len(table) == r.count + 4
    assert "City survey, via Panoramax" in table[4] and table[4].startswith("| 0 | [000_ahead")
    file = table[4].split("](")[1].split(")")[0]
    assert (ws.path(r.index).parent / file).exists()


def test_the_number_on_a_sheet_is_the_number_of_the_file(ws, monkeypatch):
    house = LatLon(lat=HERE.lat, lon=HERE.lon + 10 / 73_250)
    # As if judging the pictures turned their order round.
    order = iter(range(1000))
    monkeypatch.setattr(api, "usefulness", lambda _: next(order))
    asked = [
        lambda: street.angles(house, limit=5, ws=ws),
        lambda: street.around(LatLon(lat=HERE.lat, lon=HERE.lon + 14 / 73_250), limit=8, ws=ws),
        lambda: street.walk(HERE, street="Test Street", length_m=30, every_m=10, ws=ws),
        lambda: street.nearby(HERE, radius_m=30, limit=4, ws=ws),
        lambda: street.nearby(HERE, radius_m=30, limit=6, ws=ws),
    ]
    drawn = []
    real = api.contact_sheet
    monkeypatch.setattr(
        api, "contact_sheet", lambda ws, items, *a, **k: drawn.append(items) or real(ws, items, *a, **k)
    )
    for ask in asked:
        drawn.clear()
        r = ask()
        labelled = {path: label for items in drawn for path, label in items}
        assert labelled and {v.path for v in r.views} - set(labelled) <= {
            r.preview[0]
        }  # the one of the whole
        for path, label in labelled.items():
            number = re.match(r"(?:rectified[ -])?(\d+)", label)[1]
            file = ws.path(path)
            assert int(re.match(r"(?:rectified-)?(\d+)", file.name)[1]) == int(number)
            flat = file.name.startswith("rectified-")
            same = [f for f in file.parent.glob(f"rectified-{number}_*" if flat else f"{int(number):03d}*")]
            assert same == [file]  # nothing else has this number


def test_trees_before_a_building_are_not_called_a_clear_view(ws):
    place = Place(frame=Frame(origin=HERE))
    view = street.look("48.86,2.341", heading=90, ws=ws)
    view = next(v for v in ws.all("views", View) if v.id == view.id)
    for colour, expected in (((60, 110, 40), False), ((150, 140, 130), True)):
        Image.new("RGB", (1400, 1050), colour).save(ws.path(view.path))
        visible, why, _ = api._hidden(ws, view, place, np.zeros(2), None, np.array([20.0, 0.0]))
        if expected:  # without the model nobody can tell a lorry from a wall
            assert visible is not False and (visible or "not" in why)
        else:
            assert visible is False and "trees" in why


def test_the_asked_width_is_kept_when_the_camera_car_is_in_it(ws, monkeypatch):
    monkeypatch.setattr(api.car, "of_drive", lambda *_: SimpleNamespace(highest=lambda *_: 0.6))
    assert street.look("48.86,2.341", heading=90, hfov=100, ws=ws).hfov == 100
    assert street.look("48.86,2.341", heading=90, ws=ws).hfov == 75
