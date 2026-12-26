import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from PIL import Image, ImageDraw

from agentmap.core import AgentMapError, Camera, LatLon, License, Provenance, View, Workspace
from agentmap.core.http import HttpError
from agentmap.finds import blur, look, pictures
from agentmap.finds import http as h
from agentmap.finds.errands import Errands
from agentmap.finds.places import Place
from agentmap.finds.sources import commons
from agentmap.street import api as street_api
from agentmap.street import place as street_place
from agentmap.street import shots as street_shots
from agentmap.street.sources.base import Found

TOWARDS = pictures._Search.towards  # the fixture below replaces it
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
    monkeypatch.setattr(pictures._Search, "from_street", lambda self, length_m: [])
    monkeypatch.setattr(pictures._Search, "towards", lambda self, sources, fine=False: [])


def test_a_search_keeps_open_distinct_pictures_and_reports_the_rest(tmp_path, monkeypatch):
    pages = [
        page(1, "Sharjah Fort gate"),
        page(2, "Sharjah Fort gate copy"),
        page(3, "Sharjah Fort tower"),
        page(4, "Sharjah Fort closed licence", LicenseShortName="Copyrighted"),
        page(5, "Sharjah Fort well"),
    ]
    pages[4]["coordinates"] = [{"lat": HERE.lat + 0.001, "lon": HERE.lon, "primary": True}]

    def answer(request):
        if request.url.host == "upload.wikimedia.org":
            id = int(request.url.path.strip("/").split(".")[0])
            if id == 5:
                raise AgentMapError("asks to wait 600 s")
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
    monkeypatch.setattr(pictures, "landmarks", lambda *a, **kw: ([FORT], ["openstreetmap: no answer"]))
    monkeypatch.setattr(look, "available", lambda: False)
    monkeypatch.setattr(pictures._Search, "covered", untouched)
    monkeypatch.setattr(blur, "prepare", lambda: None)
    http = h.Http(client=web)
    ws = Workspace(tmp_path / "ws")
    got = pictures.find_pictures(ws, HERE.lat, HERE.lon, http=http, limit=3)

    assert got.found == 5
    assert {v.id for v in got.pictures} == {"commons:1", "commons:3"}
    assert got.left_out == {"licence does not clearly allow adaptation": 1, "duplicate": 1}
    assert {g.what for g in got.gaps} == {"picture contents", "pictures found but not looked at", "landmarks"}
    (missed,) = got.not_fetched
    assert (missed.id, missed.distance_m, missed.page) == ("commons:5", 111, "https://c.test")
    assert "well" in missed.title and missed.captured.startswith("2019-01-05")
    assert "1 has a position within 500 m" in next(g.why for g in got.gaps if "not looked at" in g.what)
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


def test_faces_are_covered_and_the_download_is_not_kept(tmp_path, monkeypatch):
    def cover(source, target, width):
        Image.open(source).save(target)
        return blur.Blurred(picture=Image.new("RGB", (1, 1)), faces=2, plates=0, version="blur 1", seconds=0)

    real = pictures._Search.covered
    ask = search(tmp_path, monkeypatch, lambda *a, **k: [commons.to_view(page(1, "Sharjah Fort"), "near")])
    monkeypatch.setattr(pictures._Search, "covered", real)
    monkeypatch.setattr(blur, "blur_file", cover)
    (view,) = ask(2).pictures
    assert view.extra["privacy"] == {"faces_covered": 2, "plates_covered": 0, "by": "blur 1"}
    assert [p.name for p in (tmp_path / "cache" / "pictures").rglob("commons_1*.jpg")] == [
        "commons_1_covered.jpg"
    ]
    assert not list((tmp_path / "cache" / "pictures").rglob("commons_1"))


def untouched(self, view, sink):
    return self.files_http.download(view.remote_url, sink) or sink


def why(got, what):
    return next((g.why for g in got.gaps if g.what == what), "")


def search(tmp_path, monkeypatch, glance, **kw):
    monkeypatch.setenv("AGENTMAP_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(commons, "glance", glance)
    monkeypatch.setattr(pictures, "landmarks", lambda *a, **k: ([FORT], []))
    monkeypatch.setattr(look, "available", lambda: False)
    monkeypatch.setattr(pictures._Search, "covered", untouched)
    monkeypatch.setattr(blur, "prepare", lambda: None)
    monkeypatch.setattr(pictures, "_going", {})

    def download(self, url, sink, limit=0):
        sink.parent.mkdir(parents=True, exist_ok=True)
        drawing(int(url.split("/")[-1].split(".")[0])).save(sink, "PNG")

    monkeypatch.setattr(h.Http, "download", download)
    ws = Workspace(tmp_path / "ws")
    return lambda seconds, **more: pictures.find_pictures(
        ws, HERE.lat, HERE.lon, seconds=seconds, **kw, **more
    )


def test_a_refusal_is_told_in_time_and_the_same_call_goes_on(tmp_path, monkeypatch):
    allowed, looked = threading.Event(), threading.Event()
    page_ = globals()["page"]
    really = pictures._Search.all_paused

    def all_paused(self):
        answer = really(self)
        if allowed.is_set():
            looked.set()
        return answer

    def glance(http, lat, lon, radius_m, words=None, page=0):
        if not allowed.is_set():
            raise AgentMapError("no request sent: commons.wikimedia.org asked for a pause, 300 s left")
        # The second call has looked whether everything is still paused before this answer is there.
        assert looked.wait(60)
        return [commons.to_view(page_(1, "Sharjah Fort gate"), "near")] if not (words or page) else []

    monkeypatch.setattr(pictures._Search, "all_paused", all_paused)
    ask = search(tmp_path, monkeypatch, glance)
    first = ask(60)  # neither call uses up its time: they end when there is nothing left to wait for
    assert first.pictures == []
    assert first.gaps[0].what == "more with the same call" and "Wikimedia Commons" in first.gaps[0].why
    assert "it asks us to wait" in why(first, "Wikimedia Commons is still missing")
    assert 0 < first.again_in_s <= 306
    allowed.set()
    assert [v.id for v in ask(60).pictures] == ["commons:1"]


def test_a_slow_source_does_not_hold_back_the_others(tmp_path, monkeypatch):
    page_ = globals()["page"]

    def glance(http, lat, lon, radius_m, words=None, page=0):
        if words:
            time.sleep(20)
        return [commons.to_view(page_(1, "Sharjah Fort gate"), "near")] if not page else []

    ask, started = search(tmp_path, monkeypatch, glance), time.monotonic()
    got = ask(2)
    assert time.monotonic() - started < 3.5 and [v.id for v in got.pictures] == ["commons:1"]
    assert "no answer within 2 s" in why(got, "Wikimedia Commons is still missing")


def test_an_unexpected_error_in_a_source_is_told(tmp_path, monkeypatch):
    def glance(*a, **kw):
        raise KeyError("pages")

    got = search(tmp_path, monkeypatch, glance)(2)
    assert "KeyError" in why(got, "Wikimedia Commons is still missing")
    assert "Commons" not in why(got, "more with the same call")  # our error is no reason to come back


def test_what_was_asked_by_name_is_searched_first(tmp_path, monkeypatch):
    asked = []

    def glance(http, lat, lon, radius_m, words=None, page=0):
        asked.append(words)
        return []

    search(tmp_path, monkeypatch, glance, name="Rue Bailleul")(2)
    assert asked[:2] == ['"Rue Bailleul"', None]
    assert not any("Bailleul" in words for words in asked[2:])  # wider, not the same again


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


def test_a_picture_that_ends_in_grey_was_cut_off(tmp_path):
    whole = drawing(3).convert("RGB")
    whole.save(tmp_path / "whole.jpg")
    cut = whole.copy()
    cut.paste((128, 128, 128), (0, whole.height // 3, whole.width, whole.height))
    cut.save(tmp_path / "cut.jpg")
    assert pictures._cut_off(tmp_path / "cut.jpg") and not pictures._cut_off(tmp_path / "whole.jpg")


def test_street_pictures_right_in_front_of_a_wall_are_passed_over(tmp_path, monkeypatch):
    def pano(id, lat, lon):
        about = Provenance(source="panoramax", license=License(id="CC-BY-4.0", derivatives=True))
        at = LatLon(lat=lat, lon=lon)
        camera = Camera(position=at, heading=0, projection="equirectangular")
        return View(id=f"panoramax:{id}", camera=camera, provenance=about)

    south, north = pano("south", HERE.lat - 0.0008, HERE.lon), pano("north", HERE.lat + 0.0008, HERE.lon)
    walls = SimpleNamespace(
        xy=lambda at: at, wall_ahead=lambda at, h: (4.0, 1) if at.lat > HERE.lat else None
    )
    source = SimpleNamespace(name="panoramax", detail=lambda views: views)
    monkeypatch.setattr(street_api, "net", lambda: None)
    monkeypatch.setattr(
        street_api, "index", lambda *a, **kw: [Found(source="panoramax", views=[south, north])]
    )
    monkeypatch.setattr(street_api, "all_sources", lambda client: [source])
    monkeypatch.setattr(street_place, "load", lambda client, area: walls)
    shots = []
    monkeypatch.setattr(street_shots, "take", lambda client, ws, s, folder: (shots.extend(s) or [], []))
    wanted = {
        "ws": Workspace(tmp_path),
        "cover": False,
        "along": False,
        "about": None,
        "context": [],
        "years": None,
    }
    TOWARDS(pictures._Search(None, HERE, 300, 5, limit=8, **wanted), ["panoramax"])
    (shot,) = shots
    assert shot.source.id == "panoramax:south" and shot.heading == pytest.approx(0, abs=0.5)


def test_few_pictures_lead_to_a_wider_search_and_the_answer_says_so(tmp_path, monkeypatch):
    make = globals()["page"]
    gate = make(1, "A gate") | {"coordinates": [{"lat": HERE.lat, "lon": HERE.lon, "primary": True}]}

    def glance(http, lat, lon, radius_m, words=None, page=0):
        if words and "Sharjah Fort" in words:
            return [commons.to_view(make(2, "Sharjah Fort tower"), "text")]
        return [commons.to_view(gate, "near")] if not (words or page) else []

    def known(lat, lon, radius_m, http, sources):
        if sources is pictures.ALL:
            time.sleep(0.5)
            return [FORT], []
        return [], ["wikidata_query: did not answer in time"]

    ask = search(tmp_path, monkeypatch, glance)
    monkeypatch.setattr(pictures, "landmarks", known)
    first = ask(2)
    assert [v.id for v in first.pictures] == ["commons:1"] and first.again_in_s
    assert any("wider search" in g.what and "more may exist" in g.why for g in first.gaps)
    assert any(g.what == "landmarks" and "did not answer" in g.why for g in first.gaps)
    time.sleep(1.5)
    then = ask(2)
    assert {v.id for v in then.pictures} == {"commons:1", "commons:2"} and then.again_in_s is None
    assert not any("wider" in g.what or g.what == "landmarks" for g in then.gaps)


def test_shots_choose_only_among_pictures_that_were_looked_at(tmp_path, monkeypatch):
    make = globals()["page"]

    def glance(http, lat, lon, radius_m, words=None, page=0):
        return [commons.to_view(make(1, "Sharjah Fort gate"), "near")] if not (words or page) else []

    got = search(tmp_path, monkeypatch, glance, shots=["interior"], limit=1)(2)
    assert [v.id for v in got.pictures] == ["commons:1"] and not got.left_out
    assert any("`shots` chose nothing yet" in g.why for g in got.gaps)


def test_the_wait_lasts_until_the_longest_pause_is_over():
    e = Errands(5)
    e.pending, e.paused = {"commons", "archive"}, {"commons": time.monotonic() + 36}
    assert e.next_in() == pytest.approx(41, abs=1)
    e.pending, e.paused, e.failed = set(), {"commons": time.monotonic() + 600}, {"commons": "429"}
    assert e.next_in() == pytest.approx(605, abs=1)
    e.failed = {}
    assert e.next_in() is None


def test_a_source_that_failed_just_now_is_asked_again():
    class Slow(set):
        def discard(self, name):
            time.sleep(0.2)
            super().discard(name)

    def job():
        asked.append(1)
        raise AgentMapError("no request sent: 300 s left")

    asked, e = [], Errands(1)
    e.pending = Slow()
    e.begin("commons", job, print)
    while not e.failed:
        time.sleep(0.001)
    e.resume(1)
    until = time.monotonic() + 5
    while len(asked) < 2 and time.monotonic() < until:
        time.sleep(0.01)
    assert len(asked) == 2


def test_after_a_refusal_the_same_call_is_not_invited_every_five_seconds():
    e = Errands(1)
    e.jobs["commons"], e.failed["commons"] = (print, print), "429"
    e.paused["commons"] = time.monotonic() - 100  # over: it may be asked again, but not in a rush
    assert e.next_in() == 15
    e.paused["commons"] = 0  # failed for good
    assert e.next_in() is None


def test_what_does_not_show_the_place_asked_for_goes_last():
    about = Place(id="name:x", name="X", names={}, position=HERE, distance_m=0)

    def one(**extra):
        return SimpleNamespace(extra={"shows": [], **extra})

    assert not pictures._beside(one(shows=[{"place": "name:x"}]), about)
    assert not pictures._beside(one(matched="street", side="towards the place"), about)
    assert pictures._beside(one(matched="street", side="left"), about)
    assert pictures._beside(one(matched="text", title="A house"), about)


def test_two_names_of_a_building_are_one_search_that_knows_its_local_name(tmp_path, monkeypatch):
    from agentmap.finds import places, tools

    entry = places.Match(
        name="St. Marien zu Lübeck",
        position=HERE,
        kind="church, DE",
        id="geonames:1",
        names=["St. Marien zu Lübeck", "Marienkirche", "St. Mary's Church"],
        provenance=commons.to_view(page(1, "x"), "near").provenance,
    )
    monkeypatch.setattr(places, "resolve", lambda place: places.Resolved(**dict(entry)))
    monkeypatch.setattr("agentmap.street.api.locate", lambda place: (HERE, None))
    first, second = tools._where("Marienkirche, Lübeck"), tools._where("St. Marien zu Lübeck")
    assert first[1][0] == second[1][0] == "St. Marien zu Lübeck" and "Marienkirche" in second[1]
    assert "names" not in entry.model_dump()

    osm = Place(
        id="osm:way/1",
        name="St.-Marien-Kirche",
        names={"": ["St.-Marien-Kirche"], "en": ["St. Mary's Church"]},
        position=HERE,
        distance_m=35,
        kinds=["church"],
    )
    asked = []
    ask = search(tmp_path, monkeypatch, lambda h, a, o, r, words=None, page=0: asked.append(words) or [])
    monkeypatch.setattr(pictures, "from_street_map", lambda *a: [osm])
    monkeypatch.setattr(pictures, "FEW_REQUESTS", (pictures.from_street_map,))
    monkeypatch.setattr(pictures, "landmarks", lambda *a, sources, **k: (sources[0](), []))
    ask(4, name=first[1][0], names=first[1][1:])
    words = next(w for w in asked if w)
    assert all(f'"{n}"' in words for n in ("St. Marien zu Lübeck", "Marienkirche", "St.-Marien-Kirche"))
    ask(4, name=second[1][0], names=second[1][1:])
    assert sum(w is not None and "Marien" in w for w in asked) == 1


def test_a_busy_word_search_does_not_hold_back_the_surroundings_and_a_paused_file_server_is_told(
    tmp_path, monkeypatch
):
    page_ = globals()["page"]

    def glance(http, lat, lon, radius_m, words=None, page=0):
        if words:
            raise AgentMapError("the service answered with an error: cirrussearch-too-busy-error")
        return [commons.to_view(page_(1, "Sharjah Fort gate"), "near")] if not page else []

    ask = search(tmp_path, monkeypatch, glance, name="Sharjah Fort")

    def paused(*a, **k):
        raise HttpError("no request sent: upload.wikimedia.org asked for a pause, 590 s left", 429, now + 590)

    monkeypatch.setattr(pictures, "from_street_map", lambda *a: [])  # so that the name is asked for at once
    monkeypatch.setattr(pictures, "FEW_REQUESTS", (pictures.from_street_map,))
    monkeypatch.setattr(pictures, "landmarks", lambda *a, sources, **k: (sources[0](), []))
    for archive in (pictures.internet_archive, pictures.loc):  # nothing else is on its way
        monkeypatch.setattr(archive, "search", lambda *a, **k: [])
    now = time.time()
    monkeypatch.setattr(pictures._Search, "covered", paused)
    really = pictures._Search.fetch
    monkeypatch.setattr(pictures._Search, "fetch", lambda self, until: (time.sleep(0.5), really(self, until)))
    got = ask(12)
    assert got.found == 1 and 500 < got.again_in_s <= 596


def test_a_picture_from_the_tower_is_not_one_of_the_tower():
    church = Place(
        id="a", name="St. Marien", names={"": ["Marienkirche", "Aya Sofya"]}, position=HERE, distance_m=0
    )
    gate = Place(id="b", name="Holstentor", position=HERE, distance_m=0)

    def says(title, **extra):
        return pictures.role(view("x", title, **extra), church, [church, gate])[0]

    assert says("Lübeck, Marienkirche 0478.jpg") == "subject"
    assert says("Marienkirche from the market.jpg") == "subject"
    assert says("Blue Mosque from Aya Sofya 2009.jpg") == "seen from it"
    assert says("Blick vom Turm der Marienkirche.jpg") == "seen from it"
    assert says("Lübeck, Blick vom Dach der Marienkirche nach Norden.jpg") == "seen from it"
    assert says("IMG 1.jpg", categories=["Views from St. Marien"]) == "seen from it"
    assert says("Holstentor, Marienkirche.jpg") == says("Marienkirche und Holstentor.jpg") == "one of several"
    assert says("IMG 1.jpg") == "only mentioned" and says("Holstentor.jpg") == "beside another"


def test_a_description_moves_pictures_down_but_drops_none(tmp_path, monkeypatch):
    def glance(http, lat, lon, radius_m, words=None, page=0):
        titles = ["Sharjah Fort gate", "Sharjah Fort wall", "Sharjah Fort tower"]
        return [] if page else [commons.to_view(make(n, t), "near") for n, t in enumerate(titles, 1)]

    make = globals()["page"]
    ask = search(tmp_path, monkeypatch, glance, name="Sharjah Fort")
    monkeypatch.setattr(look, "available", lambda: True)
    fits = iter([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]])
    monkeypatch.setattr(
        look, "embed", lambda images: np.array([next(fits)] if isinstance(images[0], Path) else [[0.0, 0.0]])
    )
    monkeypatch.setattr(look, "encode", lambda *a: np.array([[1.0, 0.0]]))
    monkeypatch.setattr(look, "classify", lambda v: np.eye(len(look.SHOTS))[np.zeros(len(v), int)])
    got = ask(6, looking_for="the gate")
    assert len(got.pictures) == 3 and got.pictures[0].extra["fits_description"] == 1.0
    assert all(v.extra["role"] == "subject" for v in got.pictures)


def refusing(tmp_path, monkeypatch, until, first=()):
    """A search whose Commons refuses `until` times, and an agent that comes back whenever a time is named."""
    make, asked = globals()["page"], []

    def glance(http, lat, lon, radius_m, words=None, page=0):
        asked.append(words)
        if len(asked) == 1 and first:
            return [commons.to_view(make(n, f"Sharjah Fort {n}"), "near") for n in first]
        if len(asked) <= until + bool(first):
            raise HttpError("commons asks to wait 40 s", 429, time.time() + 40)
        return [commons.to_view(make(9, "Sharjah Fort gate"), "near")]

    ask = search(tmp_path, monkeypatch, glance)
    monkeypatch.setattr(pictures, "landmarks", lambda *a, **k: ([], []))
    answers = [ask(6, only_new=True)]
    while answers[-1].again_in_s and len(answers) < 12:
        answers.append(ask(6, only_new=True))
    return answers


def test_who_comes_back_in_vain_is_not_sent_round_again(tmp_path, monkeypatch):
    answers = refusing(tmp_path, monkeypatch, until=99)
    assert len(answers) == 2 and answers[0].again_in_s >= 40
    last = why(answers[-1], "Wikimedia Commons is still missing")
    assert "gives nothing for now" in last and "complete without it" in last
    assert "the same call again" not in " ".join(g.why for g in answers[-1].gaps)


def test_a_repeated_call_has_only_what_is_new(tmp_path, monkeypatch):
    ask = search(tmp_path, monkeypatch, lambda *a, page=0, **k: [] if page else [gate])
    gate = commons.to_view(globals()["page"](1, "Sharjah Fort gate"), "near")
    assert [v.id for v in ask(6, only_new=True).pictures] == ["commons:1"]
    then = ask(6, only_new=True)
    assert then.pictures == [] and "1 pictures were in earlier answers" in why(then, "nothing new")
    assert [v.id for v in ask(6, only_new=True, looking_for="the gate").pictures] == ["commons:1"]
    assert [v.id for v in ask(6).pictures] == ["commons:1"]


def test_with_plenty_at_hand_nobody_waits_for_the_rest(tmp_path, monkeypatch):
    monkeypatch.setattr(pictures, "PLENTY", 2)
    make = globals()["page"]

    def glance(http, lat, lon, radius_m, words=None, page=0):
        if words:
            raise HttpError("commons asks to wait 40 s", 429, time.time() + 40)
        return [] if page else [commons.to_view(make(n, f"Sharjah Fort {n}"), "near") for n in (1, 3, 4)]

    ask = search(tmp_path, monkeypatch, glance)
    got = ask(6)
    assert len(got.pictures) >= 2 and got.again_in_s is None
    assert got.gaps[0].what != "Wikimedia Commons is still missing"


def test_the_place_asked_for_comes_before_its_neighbours_and_nobody_waits_for_those(tmp_path, monkeypatch):
    make = globals()["page"]
    beside = Place(id="b", name="Old Souk", names={"": ["Old Souk"]}, position=HERE, distance_m=50)
    titles = [*(f"Old Souk {n}" for n in range(6)), "Sharjah Fort door", "Sharjah Fort from the south"]

    def glance(http, lat, lon, radius_m, words=None, page=0):
        return [] if page else [commons.to_view(make(n + 1, t), "near") for n, t in enumerate(titles)]

    ask = search(tmp_path, monkeypatch, glance)
    monkeypatch.setattr(pictures, "landmarks", lambda *a, **k: ([beside], []))
    ask(6, name="Sharjah Fort", looking_for="seen from the south")
    going = next(iter(pictures._going.values()))
    order = [v.extra["title"] for v in going.sort_out()[0]]
    assert "from the south" in order[0] and "door" in order[1] and "Souk" in order[2]
    good = going.sort_out()[0]
    going.pending.clear(), going.failed.clear(), going.lost.clear()
    assert going.worth_waiting(good, {v.id for v in good[:2]}, False, False)[0] is None
    going.known = None  # as at a first answer
    assert "1 pictures" in going.worth_waiting(good, {good[0].id}, False, False)[1]
