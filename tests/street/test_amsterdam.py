import json
from datetime import date
from pathlib import Path

import httpx
import pytest

from agentmap.core import LatLon, Projection
from agentmap.street.net import Net
from agentmap.street.sources.amsterdam import MAX_REQUESTS, Amsterdam
from agentmap.street.sources.base import Area

ITEMS = json.loads((Path(__file__).parent / "fixtures/amsterdam.json").read_text())["panoramas"]
DAM = Area(center=LatLon(lat=52.3702, lon=4.8952), radius_m=30)


def at(item, lon, lat):
    """The fixtures come from all over the city; this puts one into the area asked for."""
    return item | {
        "geometry": {"type": "Point", "coordinates": [lon, lat, item["geometry"]["coordinates"][2]]}
    }


HERE = [at(p, 4.8952, 52.3702) for p in ITEMS]


def answer(items, count=None):
    count = len(items) if count is None else count
    return httpx.Response(200, json={"count": count, "_embedded": {"panoramas": items}})


def source(tmp_path, handler):
    return Amsterdam(Net(root=tmp_path, transport=httpx.MockTransport(handler)))


@pytest.fixture
def views(tmp_path):
    found = source(tmp_path, lambda r: answer(HERE)).index(DAM)
    assert found.complete
    return {v.provenance.source_id: v for v in found.views}


def test_elsewhere_nothing_is_asked(tmp_path):
    def handler(request):
        raise AssertionError("asked")

    found = source(tmp_path, handler).index(Area(center=LatLon(lat=48.86, lon=2.341), radius_m=500))
    assert found.views == [] and found.complete and found.problem is None


def test_request_puts_longitude_first(tmp_path):
    seen = []

    def handler(request):
        seen.append(request.url.params)
        return answer(HERE)

    source(tmp_path, handler).index(DAM)
    assert len(seen) == 1
    assert seen[0]["near"] == "4.8952000,52.3702000" and float(seen[0]["radius"]) == 30


def test_the_picture_is_level_and_faces_north_whatever_the_vehicle_did(views):
    v = views["TMX7316010203-001672_pano_0000_000482"]
    assert (v.camera.heading, v.camera.pitch, v.camera.roll) == (0, 0, 0)
    assert v.camera.projection == Projection.EQUIRECTANGULAR and v.camera.hfov == 360
    assert v.extra["vehicle_heading"] == pytest.approx(272.2, abs=0.01)
    assert v.extra["vehicle_roll"] == pytest.approx(8.02, abs=0.01)
    assert (v.extra["sequence"], v.extra["index"]) == ("TMX7316010203-001672_pano_0000", 482)
    assert v.camera.position.alt == pytest.approx(47.15, abs=0.01)
    assert [r["width"] for r in v.extra["renditions"]] == [2000, 4000, 8000]
    assert v.provenance.license.id == "CC-BY-4.0"
    assert v.provenance.captured_at.utcoffset().total_seconds() == 0


def test_newer_series_leave_things_out(views):
    kempkes = views["b_20250108_1349_Track16_Sphere_00072"]
    assert kempkes.camera.position.alt is None
    assert 0 <= kempkes.extra["vehicle_heading"] < 360
    recording = views["recording_2025-06-30_05-16-46_01389"]
    assert recording.extra["vehicle_heading"] is None and recording.camera.heading == 0


def test_too_many_pictures_become_the_newest_ones(tmp_path):
    asked = []

    def handler(request):
        asked.append(request.url.params)
        return answer(HERE, count=len(HERE) if "newest_in_range" in request.url.params else 700_000)

    found = source(tmp_path, handler).index(Area(center=DAM.center, radius_m=400))
    assert all(float(p["radius"]) <= 250 for p in asked[1:]) and 5 < len(asked) < 20
    assert len(found.views) == len(HERE)
    assert not found.complete and "700000" in found.problem and "near the centre" not in found.problem


def test_requests_are_bounded(tmp_path):
    asked = []

    def handler(request):
        asked.append(request)
        return answer(HERE, count=700_000)

    found = source(tmp_path, handler).index(Area(center=DAM.center, radius_m=2000))
    assert len(asked) == MAX_REQUESTS + 1 and "near the centre" in found.problem


def test_all_pages_are_read(tmp_path):
    def handler(request):
        return answer([HERE[int(request.url.params["page"]) - 1]], count=2500)

    found = source(tmp_path, handler).index(DAM)
    assert found.complete and len(found.views) == 3


def test_detail_drops_pictures_without_files(tmp_path, views):
    lost, kept = list(views.values())[:2]

    def handler(request):
        gone = str(request.url) == lost.extra["preview"]
        return httpx.Response(404) if gone else httpx.Response(200, content=b"jpeg")

    assert source(tmp_path / "files", handler).detail([lost, kept]) == [kept]


@pytest.mark.live
def test_live(tmp_path):
    amsterdam = Amsterdam(Net(root=tmp_path))
    found = amsterdam.index(DAM)
    assert found.complete and len(found.views) > 100
    some = found.views[:6]
    assert 0 < len(amsterdam.detail(some)) <= len(some)


def test_an_id_alone_is_looked_up(tmp_path):
    from agentmap.street.api import _bare

    def handler(request):
        if "/panoramas/" in request.url.path:
            return httpx.Response(200, json=ITEMS[0])
        return httpx.Response(200, content=b"jpeg")

    (found,) = source(tmp_path, handler).detail([_bare("amsterdam", ITEMS[0]["pano_id"])])
    assert found.provenance.source_id == ITEMS[0]["pano_id"] and found.extra["renditions"]


def test_a_day_is_asked_for_and_not_searched_among_the_newest(tmp_path):
    seen = []

    def handler(request):
        seen.append(request.url.params)
        return answer(HERE)

    source(tmp_path, handler).index(DAM, since=date(2019, 1, 15), until=date(2019, 1, 15))
    assert seen[0]["timestamp_after"] == "2019-01-14" and seen[0]["timestamp_before"] == "2019-01-17"
