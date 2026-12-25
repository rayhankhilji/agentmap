import zipfile

import pytest

from agentmap.core import AgentMapError, LatLon
from agentmap.finds import gazetteer
from agentmap.finds.places import resolve


def row(id, name, names, lat, lon, kind, country, people=0):
    cells = [id, name, name, names, lat, lon, kind[0], kind, country, *[""] * 5, people, "", "", "", ""]
    return "\t".join(map(str, cells))


@pytest.fixture(autouse=True)
def files(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTMAP_CACHE", str(tmp_path))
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
    gazetteer._text.cache_clear()
    gazetteer._cities.cache_clear()
    yield
    gazetteer._text.cache_clear()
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
