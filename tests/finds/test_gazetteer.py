import zipfile
from types import SimpleNamespace

import pytest

from agentmap.core import AgentMapError, LatLon
from agentmap.finds import gazetteer, places
from agentmap.finds.places import resolve


def row(id, name, names, lat, lon, kind, country, people=0):
    cells = [id, name, name, names, lat, lon, kind[0], kind, country, *[""] * 5, people, "", "", "", ""]
    return "\t".join(map(str, cells))


FAMOUS = gazetteer._famous


@pytest.fixture(autouse=True)
def files(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTMAP_CACHE", str(tmp_path))
    monkeypatch.setattr(gazetteer, "_famous", dict)
    content = {
        "cities15000": [
            row(1, "Köln", "Cologne,Kolonia", 50.93, 6.95, "PPLA2", "DE", 963395),
            row(2, "Paris", "", 48.85, 2.35, "PPLC", "FR", 2138551),
            row(3, "Paris", "", 33.66, -95.55, "PPLA2", "US", 24782),
        ],
        "DE": [
            row(10, "Kölner Dom", "Cologne Cathedral,Domkirche", 50.9412, 6.9582, "CH", "DE"),
            row(11, "Kölner Dom Hotel", "", 50.941, 6.957, "HTL", "DE"),
            row(12, "Kölner Dom", "", 53.5, 10.0, "CH", "DE"),
        ],
        "FR": [
            row(20, "Louvre", "", 48.8592, 2.3417, "PPL", "FR"),
            row(21, "Musée du Louvre", "Louvre", 48.861, 2.3359, "MUS", "FR"),
            row(22, "Louvres", "", 49.04, 2.5, "PPL", "FR"),
        ],
    }
    (tmp_path / "geonames").mkdir()
    for name, rows in content.items():
        with zipfile.ZipFile(tmp_path / "geonames" / f"{name}.zip", "w") as z:
            z.writestr(f"{name}.txt", "\n".join(rows))
    gazetteer._cities.cache_clear()
    yield
    gazetteer._cities.cache_clear()


@pytest.mark.parametrize("asked", ["Kölner Dom, Köln", "kolner dom koln", "Cologne Cathedral"])
def test_a_landmark_is_found_near_its_city_under_any_name(asked):
    best = gazetteer.search(asked)[0]
    assert best[0] > 0.95 and best[1].id == "10"


def test_the_museum_comes_before_the_district_of_the_same_name():
    assert [e.id for _, e in gazetteer.search("Louvre, Paris")] == ["21", "20"]


def test_a_city_alone_is_the_largest_of_its_name():
    assert [e.id for _, e in gazetteer.search("Paris")] == ["2", "3"]


def test_resolve_needs_no_other_source_when_the_name_is_known():
    class Closed:
        def json(self, url, params=None, **kw):
            assert "wiki" not in url
            raise AgentMapError("closed")

    got = resolve("Louvre, Paris", Closed())
    assert (got.id, got.kind) == ("geonames:21", "museum, FR")
    assert got.alternatives[0].id == "geonames:20"
    assert got.provenance.license.attribution == "GeoNames"


def test_what_stands_near_a_point_without_hotels_and_districts():
    city, seen = gazetteer.near(LatLon(lat=50.9410, lon=6.9580), 300)
    assert city.name == "Köln" and [e.id for e in seen] == ["10"]
    assert [e.id for e in gazetteer.near(LatLon(lat=48.8600, lon=2.3380), 500)[1]] == ["21"]
    assert gazetteer.near(LatLon(lat=-40, lon=100), 300) == (None, [])


def test_a_country_is_split_once_and_then_read_in_parts(tmp_path):
    first = gazetteer.search("Kölner Dom, Köln")
    folder = tmp_path / "geonames" / "DE"
    assert {f.name for f in folder.iterdir()} == {"50_6.gz", "53_10.gz"}
    assert not (tmp_path / "geonames" / "DE.zip").exists()
    assert [e.id for _, e in gazetteer.search("Kölner Dom, Köln")] == [e.id for _, e in first]


def test_the_best_known_landmarks_come_with_the_package(monkeypatch):
    monkeypatch.setattr(gazetteer, "_famous", FAMOUS)
    for name, lat in (("Brandenburg Gate", 52.516), ("Taj Mahal", 27.175), ("エッフェル塔", 48.858)):
        (score, entry), *_ = gazetteer.search(name)
        assert score > 0.95 and entry.at.lat == pytest.approx(lat, abs=0.01)


def test_with_a_city_after_the_comma_no_other_word_is_taken_for_one(monkeypatch):
    paris, of = SimpleNamespace(name="Paris", people=2_000_000), SimpleNamespace(name="Of", people=20_000)
    with monkeypatch.context() as patch:
        patch.setattr(gazetteer, "_cities", lambda: {"paris": [paris], "of": [of]})
        assert gazetteer._split("church of X, Paris") == [("church of X", paris)]
        assert {c.name for _, c in gazetteer._split("church of X Paris")} == {"Paris", "Of"}


def test_a_saint_in_a_city_is_the_church_and_what_else_is_called_so_is_named(monkeypatch):
    def entry(id, name, kind, lat, people=0):
        return gazetteer.Entry(id, name, (name,), LatLon(lat=lat, lon=2.0), kind, "FR", people)

    city, suburb = entry("1", "Paris", "PPLC", 48.85, 2_000_000), entry("2", "Saint-Denis", "PPL", 48.93, 1e5)
    church, quarter = entry("3", "Basilique Saint-X", "CH", 48.86), entry("4", "Saint-X", "PPLX", 48.863)
    known = {"paris": [city], "saint denis": [suburb]}
    with monkeypatch.context() as patch:
        patch.setattr(gazetteer, "_cities", lambda: known)
        patch.setattr(gazetteer, "_famous", lambda: {"basilique saint x": [church]})
        patch.setattr(gazetteer, "search", lambda asked: [(1.0, quarter)])
        got = places._church_first("Saint-X, Paris", None)
        assert (
            got.name == "Basilique Saint-X" and "Saint-X (place or district) at 48.8630,2.0000" in got.doubt
        )
        assert places._as_church("Saint-Denis, Paris") is None  # a town of its own
        for other in (
            "Rue Saint-X, Paris",
            "St X Park, Paris",
            "Saint-X, Atlantis",
            "Louvre, Paris",
            "Saint-X",
        ):
            assert places._as_church(other) is None
        known["saint x"] = [quarter]
        patch.setattr(gazetteer, "_famous", dict)
        assert places._church_first("Saint-X, Paris", None) is None  # a quarter of its own, like St. Pauli


def test_a_city_with_its_state_is_no_landmark_of_that_name(monkeypatch):
    city = SimpleNamespace(name="San Francisco", people=800_000)
    with monkeypatch.context() as patch:
        patch.setattr(gazetteer, "_cities", lambda: {"san francisco": [city]})
        assert gazetteer._split("San Francisco, California") == []


def test_towns_of_one_name_are_told_apart_by_state_and_country():
    line = "\t".join(["1", "Springfield", "Springfield", "", "42.1", "-72.5", "P", "PPLA2", "US", "", "MA"])
    entry = gazetteer._entry(line + "\t\t\t\t155000")
    assert places._from_gazetteer(1.0, entry)[1].kind == "place or district, MA, US"
