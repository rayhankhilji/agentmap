import json
import math
from pathlib import Path

import httpx
import pytest

from agentmap.core import LatLon, Projection
from agentmap.street import net as net_module
from agentmap.street.net import Net
from agentmap.street.sources.base import Area
from agentmap.street.sources.kartaview import MAX_REQUESTS, KartaView, discs

PHOTOS = json.loads((Path(__file__).parent / "fixtures/kartaview.json").read_text())["photos"]
PHOTO = next(p for p in PHOTOS if p["id"] == "3928582")
PARIS = Area(center=LatLon(lat=48.860, lon=2.341), radius_m=100)
REIMS = Area(center=LatLon(lat=49.2583, lon=4.0317), radius_m=340)


def answer(photos, more=False):
    return httpx.Response(200, json={"result": {"data": photos, "hasMoreData": more}})


def source(tmp_path, handler):
    return KartaView(Net(root=tmp_path, transport=httpx.MockTransport(handler)))


@pytest.fixture
def views(tmp_path):
    """Every fixture photo, by its id, whatever its place."""
    kv = source(tmp_path, lambda r: answer([]))
    return {p["id"]: kv._view(p) for p in PHOTOS}


def test_index_keeps_public_photos_inside_the_area(tmp_path):
    found = source(tmp_path, lambda r: answer(PHOTOS)).index(PARIS)
    assert found.complete and found.problem is None
    assert {v.provenance.source_id for v in found.views} == {"3928582", "20258448", "1693572953"}


def test_private_and_archived_photos_are_left_out(views):
    assert views["3892385"] is None
    assert views["2667080"] is None


def test_heading_is_the_recorded_one_never_the_direction_of_travel(views):
    assert views["1693572953"].camera.heading == 135.52
    assert views["1693572953"].extra["track_heading"] == 118.21
    assert views["2609042"].camera.heading == 340  # recorded as -20
    assert views["2"].camera.heading is None
    assert views["2"].extra["track_heading"] == 28.33
    assert views["1"].extra["track_heading"] is None  # 0: not calculated
    assert views["1015785102"].extra["track_heading"] is None  # 270: stood still


def test_flat_photo(views):
    v = views["2"]
    assert v.camera.projection == Projection.PERSPECTIVE
    assert v.camera.hfov is None and v.camera.position_error_m is None
    assert (v.width, v.height) == (3264, 1836)
    assert [r["width"] for r in v.extra["renditions"]] == [200, 1280, 3264]
    assert all(r["url"].startswith("https://cdn.kartaview.org/") for r in v.extra["renditions"])
    assert v.provenance.license.id == "CC-BY-SA-4.0" and v.provenance.license.share_alike
    assert v.provenance.captured_at.tzinfo is None


def test_panorama_offers_only_the_file_that_is_one(views):
    v = views["2481577465"]
    assert v.camera.projection == Projection.EQUIRECTANGULAR and v.camera.hfov == 360
    assert v.width is None and v.camera.heading is None
    assert v.extra["renditions"] == [{"width": None, "url": v.remote_url}]


def test_pages_are_followed(tmp_path):
    pages = {"1": answer(PHOTOS[:2], more=True), "2": answer(PHOTOS[2:4])}

    def handler(request):
        return answer([]) if "sequenceId" in request.url.params else pages[request.url.params["page"]]

    found = source(tmp_path, handler).index(PARIS)
    assert len(found.views) == 3 and found.complete


def drive(tmp_path, near, seed, pages=9, lost=False):
    """A drive of `pages` full pages of which those in `near` lie in Paris; the area query names photo `seed`."""
    asked = []

    def photo(i):
        lat = "48.860" if i // 150 + 1 in near else "48.960"
        return {
            **PHOTO,
            "id": f"p{i}",
            "sequenceId": "d",
            "sequenceIndex": str(i),
            "lat": lat,
            "lng": "2.341",
        }

    def handler(request):
        if request.url.host != "api.kartaview.org":
            return httpx.Response(500 if lost else 200, content=b"jpeg")
        if "sequenceId" not in request.url.params:
            return answer([photo(seed)])
        page = int(request.url.params["page"])
        asked.append(page)
        return answer([photo(i) for i in range((page - 1) * 150, page * 150)], more=page < pages)

    return source(tmp_path, handler).index(PARIS), asked


def test_the_area_query_names_one_photo_and_the_drive_gives_the_rest(tmp_path):
    found, asked = drive(tmp_path, near={4, 5}, seed=500)
    assert len(found.views) == 300 and found.complete
    assert sorted(asked) == [3, 4, 5, 6]  # outwards until the photos are elsewhere, not all nine


def test_a_drive_whose_files_are_lost_is_not_listed(tmp_path):
    found, _ = drive(tmp_path, near={4}, seed=500, lost=True)
    assert found.views == []


def test_a_drive_too_long_to_read_says_so(tmp_path):
    found, asked = drive(tmp_path, near=set(range(1, 10)), seed=0)
    assert len(asked) == 6 and not found.complete and "goes on" in found.problem


def test_discs_cover_a_large_area():
    area = Area(center=LatLon(lat=60, lon=10), radius_m=1500)
    parts = discs(area, 500)
    assert len(parts) <= MAX_REQUESTS
    w, s, e, n = area.bbox()
    for i in range(61):
        for j in range(61):
            lat, lon = s + (n - s) * i / 60, w + (e - w) * j / 60
            assert not area.contains(lat, lon) or any(d.contains(lat, lon) for d in parts)
    assert math.isclose(parts[0].center.lat, 60)


def test_an_endless_answer_stops_and_says_so(tmp_path):
    asked = []

    def handler(request):
        asked.append(request)
        return answer(PHOTOS, more=True)

    found = source(tmp_path, handler).index(PARIS)
    assert len(asked) == MAX_REQUESTS
    assert not found.complete and "smaller area" in found.problem and found.views


def test_a_refusal_midway_keeps_what_was_found(tmp_path):
    def handler(request):
        return answer(PHOTOS, more=True) if request.url.params["page"] == "1" else httpx.Response(403)

    found = source(tmp_path, handler).index(PARIS)
    assert len(found.views) == 3 and not found.complete and "403" in found.problem


def test_detail_drops_photos_whose_file_is_lost(tmp_path, monkeypatch, views):
    monkeypatch.setattr(net_module.time, "sleep", lambda s: None)
    lost, kept = views["20258448"], views["3928582"]

    def handler(request):
        gone = str(request.url) == lost.extra["thumbnail"]
        return (
            httpx.Response(500, text="azure download error") if gone else httpx.Response(200, content=b"jpeg")
        )

    assert source(tmp_path, handler).detail([lost, kept]) == [kept]


def test_an_id_alone_is_looked_up(tmp_path):
    from agentmap.street.api import _bare

    def handler(request):
        if request.url.path.endswith("/3928582"):
            return httpx.Response(200, json={"result": {"data": PHOTO}})
        return httpx.Response(200, content=b"jpeg")

    (found,) = source(tmp_path, handler).detail([_bare("kartaview", "3928582")])
    assert found.id == "kartaview:3928582" and found.provenance.license.id == "CC-BY-SA-4.0"


@pytest.mark.live
def test_live(tmp_path):
    kv = KartaView(Net(root=tmp_path))
    assert kv.index(REIMS).views
    views = kv.detail(kv.index(PARIS).views)
    assert views and all(v.provenance.license.id == "CC-BY-SA-4.0" for v in views)
