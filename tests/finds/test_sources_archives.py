"""Archives, tested offline on answers they gave, cut down to the fields that are read.

Openverse was never asked: its fixture follows the published schema.
"""

import json

import httpx
import pytest

from agentmap.core import AgentMapError
from agentmap.core import http as web
from agentmap.finds import licenses
from agentmap.finds.sources import Query, _fields, internet_archive, ksamsok, loc, openverse


class Answers:
    """Stands in for the client: gives each answer in turn and remembers what was asked."""

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def bytes(self, url, params=None, **kw):
        self.asked.append((url, params or {}, kw))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, bytes) else json.dumps(answer).encode()

    def json(self, url, params=None, **kw):
        return json.loads(self.bytes(url, params, **kw))


class Live:
    json, bytes = staticmethod(web.get_json), staticmethod(web.get)


def test_only_a_whole_day_is_a_capture_date():
    assert _fields.when("1964-08-02").day == 2
    for vague in ("1937", "circa 1900", "1975-01-01", "1922-02-01 - 1922-12-31", "1922-13-40", None):
        assert _fields.when(vague) is None


def test_years_compare_with_dates_as_written():
    assert _fields.in_years("[between 1920 and 1960]", (1950, 1955))
    assert _fields.in_years("1960s", (1968, 1972))
    assert _fields.in_years(None, (1968, 1972))
    assert not _fields.in_years("c1908.", (1968, 1972))


FILM = {
    "metadata": {
        "identifier": "AirOutpost",
        "mediatype": "movies",
        "title": "Air Outpost",
        "creator": "Paul Rotha",
        "description": "<p>24 hours at Sharjah Airport.</p><p>Released in 1937.</p>",
        "subject": ["Imperial Airways; Sharjah", "UAE"],
        "licenseurl": "http://creativecommons.org/publicdomain/mark/1.0/",
    },
    "files": [
        {"name": "Air Outpost.mp4", "format": "MPEG4", "size": "142401384", "length": "902.47", "height": "480",
         "width": "640"},
        {"name": "Air Outpost.ogv", "format": "Ogg Video", "original": "Air Outpost.mp4", "size": "65763381",
         "length": "15:02", "height": "300", "width": "400"},
        {"name": "__ia_thumb.jpg", "format": "Item Tile", "size": "4370"},
    ],
}  # fmt: skip


def album(title, *names, **meta):
    files = [{"name": n, "format": "JPEG", "size": "9"} for n in names]
    meta = {"identifier": "album", "mediatype": "image", "title": title} | meta
    return {"metadata": meta, "files": files}


def test_a_film_comes_once_in_its_best_version_with_the_licence_as_a_claim():
    [film] = internet_archive.to_views(FILM, ["Sharjah"])
    assert film.remote_url == "https://archive.org/download/AirOutpost/Air%20Outpost.mp4"
    assert (film.width, film.height, film.extra["duration_s"]) == (640, 480, 902.47)
    assert film.provenance.license.id == "PDM-1.0"
    assert "uploader" in film.extra["license_basis"]
    assert film.extra["description"] == "24 hours at Sharjah Airport. Released in 1937."
    assert film.extra["media"] == "video" and "altered" not in film.extra


def test_an_album_gives_the_pictures_named_after_the_place_or_a_few():
    cc0 = {"licenseurl": "https://creativecommons.org/publicdomain/zero/1.0/"}
    many = [f"Alkmaar {i}.jpg" for i in range(20)]
    named = internet_archive.to_views(album("Holland", *many, "Delft Markt.jpg", **cc0), ["Delft"])
    assert [v.extra["title"] for v in named] == ["Holland: Delft Markt.jpg"]
    assert named[0].remote_url == (
        "https://iiif.archive.org/image/iiif/3/album%2FDelft%20Markt.jpg/full/!1920,1920/0/default.jpg"
    )
    others = internet_archive.to_views(album("Holland", *many, **cc0), ["Delft"])
    assert len({v.id for v in others}) == 4


def test_what_has_no_licence_is_a_link_and_nothing_to_fetch():
    [v] = internet_archive.to_views(album("Sharjah 1971", "a.jpg"), ["Sharjah"])
    assert v.provenance.license.id == "unknown" and v.provenance.url.endswith("/details/album")
    assert v.remote_url is None and not {"original_url", "small_url", "license_basis"} & v.extra.keys()


def test_the_day_of_the_upload_is_not_taken_for_the_day_of_the_picture():
    def dated(date):
        item = album("Delft", "a.jpg", date=date, addeddate="2022-09-09 12:31:02")
        return internet_archive.to_views(item, ["Delft"])[0]

    assert dated("2022-09-09").provenance.captured_at is None and "captured" not in dated("2022-09-09").extra
    assert dated("1942-10-29").provenance.captured_at.year == 1942


def test_machine_coloured_film_is_marked():
    [v] = internet_archive.to_views(album("Delft in the 1920s [AI enhanced & colorized]", "a.jpg"), ["Delft"])
    assert v.extra["altered"]


def test_restricted_items_and_missing_ones_give_nothing():
    assert internet_archive.to_views({}, ["x"]) == []
    assert internet_archive.to_views(album("x", "a.jpg", **{"access-restricted-item": "true"}), ["x"]) == []


def test_titles_about_the_place_come_first_and_a_late_failure_keeps_what_was_found():
    docs = [
        {"identifier": "passing", "title": "Rosary", "description": "seen at the Louvre"},
        {"identifier": "AirOutpost", "title": "Louvre"},
    ]
    http = Answers({"response": {"docs": docs}}, FILM, AgentMapError("busy"))
    query = Query(names=["Louvre", 'a "quoted" name'], context=["Paris"], years=(1965, 1975))
    assert len(internet_archive.search(http, query, media="video")) == 1
    assert [u.rsplit("/", 1)[-1] for u, _, _ in http.asked[1:]] == ["AirOutpost", "passing"]
    asked = http.asked[0][1]["q"]
    assert 'title:("Louvre" OR "a  quoted  name")' in asked and "mediatype:(movies)" in asked
    assert "date:[1965-01-01 TO 1975-12-31]" in asked and "NOT licenseurl:(*-nd*)" in asked


def test_a_failure_with_nothing_found_is_raised():
    with pytest.raises(AgentMapError):
        internet_archive.search(
            Answers({"response": {"docs": [{"identifier": "a"}]}}, AgentMapError("busy")), Query(names=["x"])
        )
    with pytest.raises(AgentMapError):
        internet_archive.search(Answers({"errors": ["syntax"]}), Query(names=["x"]))


TILE = "https://tile.loc.gov"
PRINT = {
    "id": "http://www.loc.gov/item/2017660009/",
    "title": "Paris. Le Louvre",
    "date": "1890-01-01",
    "original_format": ["photo, print, drawing"],
    "access_restricted": False,
    "latlong": [48.8430555556, 2.32138888889],
    "image_url": [
        f"{TILE}/storage-services/service/pnp/ppmsca/52500/52500_150px.jpg#h=112&w=150",
        f"{TILE}/storage-services/service/pnp/ppmsca/52500/52500r.jpg#h=480&w=640",
        f"{TILE}/storage-services/service/pnp/ppmsca/52500/52500v.jpg#h=767&w=1024",
    ],
    "resources": [{"files": 1}],
    "item": {"date": "[ca. 1890-1906]", "rights_advisory": "No known restrictions on publication."},
}


def test_a_print_has_the_date_as_written_and_no_position():
    v = loc.to_view(PRINT)
    assert (v.width, v.height) == (1024, 767) and v.remote_url.endswith("52500v.jpg")
    assert v.extra["original_url"] == f"{TILE}/storage-services/master/pnp/ppmsca/52500/52500u.tif"
    assert v.extra["small_url"].endswith("52500r.jpg")
    assert v.extra["captured"] == "[ca. 1890-1906]" and v.provenance.captured_at is None
    # The Library places all of Paris on one point.
    assert v.camera.position is None and "subject_position" not in v.extra


def test_a_large_scan_is_asked_for_at_a_practical_size():
    base = f"{TILE}/image-services/iiif/service:pnp:highsm:13000:13036"
    v = loc.to_view(PRINT | {"image_url": [f"{base}/full/pct:25/0/default.jpg#h=1473&w=1888"]})
    assert v.remote_url == f"{base}/full/!1920,1920/0/default.jpg"
    assert v.extra["original_size"] == [7552, 5892] and (v.width, v.height) == (1920, 1498)


@pytest.mark.parametrize(
    "statement, usable",
    [
        ("No known restrictions on publication.", True),
        ("No known restriction on publication. For information see \"Visual Materials from I.M. Pei\"", True),
        ("No known restrictions on publication in the U.S. Use elsewhere may be restricted.", False),
        ("No known restrictions on images made by the U.S. Government; images copied from other "
         "sources may be restricted.", False),
        ("Publication may be restricted.", False),
        ("Rights status not evaluated.", False),
        (None, False),
    ],
)  # fmt: skip
def test_a_statement_of_the_library_is_not_a_licence(statement, usable):
    found = loc.rights(statement)
    assert licenses.is_open(found) is usable
    assert found.id == ("LoC-no-known-restrictions" if usable else "unknown")


def test_films_are_downloadable_and_what_is_not_offered_is_left_out():
    film = {"video": f"{TILE}/a.mp4", "duration": 110, "width": 1440, "height": 1080}
    item = {"date": "1900", "contributors": ["White, James H., production"]}
    record = {"id": "http://www.loc.gov/item/00694266/", "title": "Panorama of Eiffel Tower", "item": item}
    v = loc.to_view(record | {"resources": [film]})
    assert (v.remote_url, v.extra["media"], v.extra["duration_s"]) == (f"{TILE}/a.mp4", "video", 110)
    assert v.provenance.license.id == "unknown"
    assert loc.to_view(record | {"resources": [film | {"download_restricted": True}]}) is None
    assert loc.to_view(PRINT | {"access_restricted": True}) is None
    assert loc.to_view(PRINT | {"original_format": ["photo, print, drawing", "book"]}) is None


def test_the_library_is_asked_in_latin_script_with_the_city_once():
    http = Answers({"results": [PRINT]}, {"results": [PRINT]}, {"results": []})
    names = ["حصن الشارقة", "Louvre", "Musée du Louvre, Paris"]
    found = loc.search(http, Query(names=names, context=["Paris"], years=(1880, 1910)))
    assert [v.id for v in found] == ["loc:2017660009"]
    assert [p["q"] for _, p, _ in http.asked] == ["Louvre Paris", "Musée du Louvre, Paris", "Louvre Paris"]
    assert http.asked[0][1]["dates"] == "1880/1910"


def swedish(license, highres, label="Louvren i Paris 1886.", where="", time="1886 - 1886"):
    return f"""<pres:item xmlns:pres="http://kulturarvsdata.se/presentation#">
<pres:entityUri>http://kulturarvsdata.se/S-TEK/photo/TEKA0156121</pres:entityUri>
<pres:itemLabel>{label}</pres:itemLabel><pres:organization>Tekniska museet</pres:organization>{where}
<pres:context><pres:timeLabel>{time}</pres:timeLabel></pres:context>
<pres:image><pres:src type="lowres">https://ems.dimu.org/image/02?dimension=600x600</pres:src>
<pres:src type="highres">{highres}</pres:src>{license}</pres:image></pres:item>"""


def answer(*items):
    return f"<result><totalHits>{len(items)}</totalHits>{''.join(items)}</result>".encode()


LARGE = "https://ems.dimu.org/image/02?dimension=1200x1200"


@pytest.mark.parametrize(
    "written, id",
    [
        ("<pres:mediaLicenseUrl>http://creativecommons.org/licenses/mark/1.0/</pres:mediaLicenseUrl>", "PDM-1.0"),
        ("<pres:mediaLicense>http://kulturarvsdata.se/resurser/license#pdmark</pres:mediaLicense>", "PDM-1.0"),
        ("<pres:mediaLicense>http://kulturarvsdata.se/resurser/License#by-nc-nd</pres:mediaLicense>",
         "CC-BY-NC-ND"),
        ("<pres:mediaLicense>http://kulturarvsdata.se/resurser/License#by</pres:mediaLicense>"
         "<pres:mediaLicenseUrl>https://creativecommons.org/licenses/by/4.0/</pres:mediaLicenseUrl>", "CC-BY-4.0"),
        ("<pres:mediaLicense>http://kulturarvsdata.se/resurser/License#InC</pres:mediaLicense>", "InC"),
        ("", "unknown"),
    ],
)  # fmt: skip
def test_swedish_licences_in_all_their_spellings(written, id):
    [v] = ksamsok.search(Answers(answer(swedish(written, LARGE))), Query(names=["Louvren"]))
    assert v.provenance.license.id == id
    assert licenses.is_open(v.provenance.license) is (id in ("PDM-1.0", "CC-BY-4.0"))


def test_a_swedish_photograph_carries_its_record():
    where = (
        '<g:Point xmlns:g="http://www.opengis.net/gml"><g:coordinates>18.29, 57.64</g:coordinates></g:Point>'
    )
    http = Answers(answer(swedish("", LARGE, where=where)), answer(swedish("", "https://x.se/a.tif")))
    [v] = ksamsok.search(http, Query(names=["Visby ringmur"], context=["Gotland"], lat=57.64, lon=18.29))
    assert v.id == "ksamsok:S-TEK/photo/TEKA0156121" and v.extra["captured"] == "1886 - 1886"
    assert v.remote_url == LARGE and v.extra["original_url"].endswith("dimension=max")
    assert v.extra["subject_position"] == [57.64, 18.29] and v.camera.position is None
    named, near = (p["query"] for _, p, _ in http.asked)
    assert named.startswith('((text="Visby" and text="ringmur")) and (text="Gotland") and itemType="foto"')
    assert near.startswith('boundingBox=/WGS84 "18.28')


def test_a_scan_no_viewer_opens_is_offered_beside_the_smaller_picture():
    [v] = ksamsok.search(Answers(answer(swedish("", "https://x.se/a.tif"))), Query(names=["a"]))
    assert v.remote_url.endswith("600x600") and v.extra["original_url"] == "https://x.se/a.tif"


def test_other_years_are_left_out_and_errors_are_not_empty_results():
    old = answer(swedish("", LARGE))
    assert ksamsok.search(Answers(old), Query(names=["a"], years=(1960, 1970))) == []
    for broken in (b"<html>", b"<result><error>bad query</error></result>"):
        with pytest.raises(AgentMapError):
            ksamsok.search(Answers(broken), Query(names=["a"]))


FLICKR = {
    "id": "4bc43a04",
    "title": "Sharjah Fort",
    "url": "https://live.staticflickr.com/1/2_b.jpg",
    "foreign_landing_url": "https://www.flickr.com/photos/1/2",
    "creator": "someone",
    "license": "by-sa",
    "license_version": "2.0",
    "license_url": "https://creativecommons.org/licenses/by-sa/2.0/",
    "source": "flickr",
    "tags": [{"name": "fort", "accuracy": None}, {"name": "castle", "accuracy": 0.9}],
    "width": 1024,
    "height": 683,
    "thumbnail": "https://api.openverse.org/v1/images/4bc43a04/thumb/",
}


@pytest.fixture
def registration(monkeypatch):
    monkeypatch.setattr(openverse, "_tokens", {})
    monkeypatch.delenv("OPENVERSE_CLIENT_ID", raising=False)
    monkeypatch.delenv("OPENVERSE_CLIENT_SECRET", raising=False)
    return monkeypatch


def test_openverse_is_asked_once_and_only_for_what_may_be_adapted(registration):
    http = Answers({"results": [FLICKR, FLICKR | {"url": None}]})
    [v] = openverse.search(http, Query(names=["Sharjah Fort", "حصن الشارقة"], context=["Sharjah"]))
    assert v.provenance.license.id == "CC-BY-SA-2.0" and v.provenance.license.attribution == "someone"
    assert v.extra["categories"] == ["fort"] and v.provenance.url.startswith("https://www.flickr.com/")
    [(_, params, extra)] = http.asked
    assert params["q"] == '("Sharjah Fort" | "حصن الشارقة") Sharjah'
    assert (params["license_type"], params["page_size"], extra) == ("modification", 20, {})


def test_openverse_marks_and_long_names(registration):
    for code, id in (("cc0", "CC0-1.0"), ("pdm", "public-domain"), ("by", "CC-BY-2.0")):
        assert openverse.to_view(FLICKR | {"license": code, "license_url": None}).provenance.license.id == id
    assert len(openverse._words(Query(names=[f"name {i}" * 5 for i in range(20)], context=["Paris"]))) <= 200


def test_a_registration_is_used_and_its_token_kept_in_memory(registration):
    posts = []

    class Web:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def post(self, url, data):
            posts.append(data["client_id"])
            return openverse_reply

    openverse_reply = httpx.Response(200, json={"access_token": "t", "expires_in": 36000})
    registration.setattr(openverse, "client", Web)
    registration.setenv("OPENVERSE_CLIENT_ID", "me")
    registration.setenv("OPENVERSE_CLIENT_SECRET", "s")
    http = Answers({"results": []}, {"results": []})
    for _ in range(2):
        openverse.search(http, Query(names=["a"]))
    assert posts == ["me"] and http.asked[1][2] == {"headers": {"Authorization": "Bearer t"}}
    openverse._tokens.clear()
    openverse_reply = httpx.Response(401, json={"detail": "no"})
    with pytest.raises(AgentMapError, match="OPENVERSE_CLIENT_ID"):
        openverse.search(http, Query(names=["a"]))


@pytest.mark.live
def test_live_the_film_of_sharjah_airfield():
    found = internet_archive.search(Live(), Query(names=["Sharjah Airport"], limit=5), media="video")
    assert "internet_archive:AirOutpost" in [v.id for v in found]


@pytest.mark.live
def test_live_a_square_in_utrecht_around_1970():
    found = internet_archive.search(
        Live(), Query(names=["Domplein"], context=["Utrecht"], years=(1965, 1975), limit=5), media="photo"
    )
    assert len(found) == 5 and all(licenses.is_open(v.provenance.license) for v in found)
    assert web.get(found[0].extra["small_url"])[:2] == b"\xff\xd8"


@pytest.mark.live
def test_live_the_louvre_in_washington_and_stockholm():
    query = Query(names=["Louvre", "Louvren"], context=["Paris"], limit=20)
    for source in (loc, ksamsok):
        found = source.search(Live(), query)
        assert sum(licenses.is_open(v.provenance.license) for v in found) >= 10
        assert web.get(found[0].extra["small_url"])


@pytest.mark.live
def test_live_an_early_film_of_paris():
    films = [v for v in loc.search(Live(), Query(names=["Eiffel Tower"])) if v.extra["media"] == "video"]
    assert films and films[0].remote_url.endswith(".mp4") and films[0].extra["duration_s"] > 10
