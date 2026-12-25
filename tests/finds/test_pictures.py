from datetime import UTC, datetime

import httpx
import numpy as np
import pytest
from PIL import Image, ImageDraw

from agentmap.core import AgentMapError, Camera, LatLon, License, Provenance, View, Workspace
from agentmap.finds import http as h
from agentmap.finds import look, pictures
from agentmap.finds.places import Place
from agentmap.finds.sources import commons

HERE = LatLon(lat=25.3586, lon=55.3864)
FORT = Place(
    id="wikidata:Q1", name="Sharjah Fort", names={"ar": ["حصن الشارقة"]}, position=HERE, distance_m=0
)


def view(id, title="", at=None, when=None, **extra):
    p = Provenance(source="t", license=License(id="CC0-1.0", derivatives=True), captured_at=when)
    return View(id=id, camera=Camera(position=at), provenance=p, extra={"title": title} | extra)


def test_what_a_picture_shows_is_graded_by_its_evidence():
    near = LatLon(lat=25.3587, lon=55.3865)
    filed = {FORT.id: {"a"}}
    assert pictures.shows(view("a"), [FORT], filed)[0]["certainty"] == "stated"
    assert pictures.shows(view("b", "برج حصن الشارقة"), [FORT], filed)[0]["certainty"] == "named"
    assert pictures.shows(view("c", "Street", at=near), [FORT], filed)[0]["certainty"] == "nearby"
    assert pictures.shows(view("d", "Sharjah Fortune Hotel"), [FORT], filed) == []


def test_years_are_read_from_vague_dates():
    assert pictures.year(view("a", when=datetime(1987, 1, 1, tzinfo=UTC))) == 1987
    assert pictures.year(view("a", captured="circa 1937")) == 1937
    assert pictures.year(view("a", captured="unknown")) is None


def test_the_order_prefers_something_new_over_more_of_the_same():
    vectors = np.array([[1, 0], [1, 0], [0, 1]], float)
    assert pictures._order([1.0, 0.95, 0.7], vectors, ["x", "x", "x"]) == [0, 2, 1]


def test_shot_vectors_match_the_descriptions():
    kinds, vectors = look._shots()
    assert kinds == [k for k, group in look.SHOTS.items() for _ in group]
    shares = look.classify(vectors)
    assert shares.sum(axis=1) == pytest.approx(1)
    assert [list(look.SHOTS)[i] for i in shares.argmax(axis=1)] == kinds


def page(id, title, **meta):
    fields = {"LicenseShortName": "CC BY-SA 4.0", "DateTimeOriginal": "2019-01-05 10:00:00"} | meta
    url = f"https://upload.wikimedia.org/{id}.png"
    info = {"url": url, "width": 1200, "height": 900, "mime": "image/png", "mediatype": "BITMAP"}
    info |= {"extmetadata": {k: {"value": v} for k, v in fields.items()}, "descriptionurl": "https://c.test"}
    return {"pageid": id, "title": f"File:{title}.png", "imageinfo": [info]}


def drawing(seed):
    im = Image.new("RGB", (1200, 900), "white")
    rng, draw = np.random.default_rng(seed), ImageDraw.Draw(im)
    for x, y, c in rng.integers(0, 900, (60, 3)):
        draw.rectangle((x, y, x + 90, y + 60), fill=(int(c) % 255, int(x) % 255, int(y) % 255))
    return im


@pytest.fixture(autouse=True)
def only_commons(monkeypatch):
    for source in (pictures.internet_archive, pictures.loc, pictures.openverse):
        monkeypatch.setattr(source, "search", lambda *a, **kw: [])


def test_a_search_keeps_open_distinct_pictures_and_reports_the_rest(tmp_path, monkeypatch):
    pages = [
        page(1, "Sharjah Fort gate"),
        page(2, "Sharjah Fort gate copy"),
        page(3, "Sharjah Fort tower"),
        page(4, "Sharjah Fort closed licence", LicenseShortName="Copyrighted"),
    ]

    def answer(request):
        if request.url.host == "upload.wikimedia.org":
            id = int(request.url.path.strip("/").split(".")[0])
            import io

            out = io.BytesIO()
            drawing(id).save(out, "PNG") if id != 2 else drawing(1).resize((800, 600)).save(out, "PNG")
            return httpx.Response(200, content=out.getvalue())
        q = request.url.params
        if q.get("list"):
            return httpx.Response(200, json={"query": {q["list"]: [{"pageid": p["pageid"]} for p in pages]}})
        return httpx.Response(200, json={"query": {"pages": pages}})

    monkeypatch.setenv("AGENTMAP_CACHE", str(tmp_path / "cache"))
    web = httpx.Client(transport=httpx.MockTransport(answer))
    monkeypatch.setattr(
        h.core,
        "download",
        lambda url, sink, *a: (
            sink.parent.mkdir(parents=True, exist_ok=True),
            sink.write_bytes(web.get(url).content),
        ),
    )
    monkeypatch.setattr(pictures, "landmarks", lambda *a: ([FORT], ["openstreetmap: no answer"]))
    monkeypatch.setattr(look, "available", lambda: False)
    http = h.Http(client=web)
    ws = Workspace(tmp_path / "ws")
    got = pictures.find_pictures(ws, HERE.lat, HERE.lon, http=http)

    assert got.found == 4
    assert {v.id for v in got.pictures} == {"commons:1", "commons:3"}
    assert got.left_out == {"licence does not clearly allow adaptation": 1, "duplicate": 1}
    assert {g.what for g in got.gaps} == {"landmarks", "picture contents"}
    first = next(v for v in ws.all("views", View) if v.id == "commons:1")
    assert first.extra["duplicates"] == ["commons:2"]
    assert ws.path(first.path).stat().st_size > 1000
    assert first.provenance.license.share_alike and first.extra["shows"][0]["name"] == "Sharjah Fort"


def test_commons_text_is_cleaned_and_positions_keep_their_meaning():
    raw = page(1, "Gate", ImageDescription="<p>The&nbsp;<b>gate</b></p>", Artist="<a href='x'>A</a>")
    raw["coordinates"] = [{"lat": 1, "lon": 2, "type": "object", "globe": "earth"}]
    v = commons.to_view(raw, "near")
    assert v.extra["description"] == "The gate"
    assert v.provenance.license.attribution == "A"
    assert v.camera.position is None and v.extra["subject_position"] == [1, 2]


def test_a_source_that_stops_answering_midway_leaves_what_it_gave_and_a_gap(tmp_path, monkeypatch):
    def details(http, matched):
        if 51 in matched:
            raise AgentMapError("no request sent: commons.wikimedia.org asked for a pause, 300 s left")
        return [commons.to_view(page(i, f"p{i}"), m) for i, m in matched.items()]

    monkeypatch.setattr(commons, "near", lambda *a: list(range(1, 81)))
    monkeypatch.setattr(commons, "text", lambda *a: [])
    monkeypatch.setattr(commons, "details", details)
    gaps = []
    views, _ = pictures.gather(h.Http(), HERE, 500, [FORT], [], gaps)
    assert len(views) == 50
    assert "30 of 80" in gaps[0].why


def test_renditions_come_in_standard_sizes_and_tiny_pictures_as_they_are():
    def sizes(full):
        thumb = "https://thumb.test/a.jpg/500px-a.jpg" if full > 500 else "https://upload.test/a.jpg"
        info = {"url": "https://upload.test/a.jpg", "width": full, "height": full // 2, "thumburl": thumb}
        return [commons._rendition(info, w) for w in (500, 1920)]

    assert sizes(4000) == [
        ("https://thumb.test/a.jpg/500px-a.jpg", 500, 250),
        ("https://thumb.test/a.jpg/1920px-a.jpg", 1920, 960),
    ]
    assert [w for _, w, _ in sizes(1200)] == [500, 960]
    assert sizes(400)[1] == ("https://upload.test/a.jpg", 400, 200)


def test_details_are_asked_once_per_picture(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTMAP_CACHE", str(tmp_path / "cache"))
    asked = []

    def answer(request):
        asked.append(request.url.params["pageids"])
        return httpx.Response(200, json={"query": {"pages": [page(int(i), i) for i in asked[-1].split("|")]}})

    http = h.Http(client=httpx.Client(transport=httpx.MockTransport(answer)))
    assert len(commons.details(http, {1: "near", 2: "near"})) == 2
    again = commons.details(http, {2: "category", 3: "text"})
    assert asked == ["1|2", "3"]
    assert [v.extra["matched"] for v in again] == ["category", "text"]


def test_a_numbered_series_does_not_crowd_out_other_pictures():
    many = [view(f"s{i}", f"Church - {i:03}.jpg") for i in range(30)]
    for v in [*many, other := view("other", "Church seen from the lane.jpg")]:
        v.extra["shows"] = [{"place": "church", "certainty": "named"}]
    assert other in pictures._in_turn([*many, other])[:2]


def test_a_quick_search_needs_three_requests_and_leaves_other_archives_alone(tmp_path, monkeypatch):
    asked = []

    def glance(http, lat, lon, radius_m, words=None, **which):
        asked.append(words)
        found = [page(1, "Sharjah Fort gate"), page(2, "Sharjah Fort tower")] if words else [page(1, "Gate")]
        return [commons.to_view(p, "text" if words else "near") for p in found]

    def refuse(*a, **kw):
        raise AssertionError("only the thorough search asks here")

    monkeypatch.setattr(commons, "glance", glance)
    monkeypatch.setattr(pictures, "landmarks", lambda *a, **kw: ([FORT], []))
    monkeypatch.setattr(pictures, "gather", refuse)
    places, views, _ = pictures.glance(h.Http(), HERE, 500, None, [])
    assert places == [FORT] and [v.id for v in views] == ["commons:1", "commons:2"]
    assert asked[:2] == [None, None] and len(asked) == 3 and '"Sharjah Fort"' in asked[2]
