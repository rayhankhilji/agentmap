from types import SimpleNamespace

import pytest

from agentmap.core import AgentMapError, LatLon, License, Provenance
from agentmap.finds import gazetteer, places
from agentmap.finds.names import agree, fold
from agentmap.finds.places import Match, Place, merge, resolve


def place(id, name, lat=25.3586, lon=55.3864, **kw):
    return Place(id=id, name=name, position=LatLon(lat=lat, lon=lon), distance_m=0, **kw)


def test_names_compare_across_marks_and_punctuation():
    assert fold("Bayt al-Nabūda") == fold("bayt al nabuda")
    assert fold("حِصْن الشارقة") == fold("حصن الشارقة")


def test_the_same_thing_from_two_sources_becomes_one_with_every_name():
    a = place("wikidata:Q1", "Sharjah Fort", names={"ar": ["حصن الشارقة"]}, facts={"start": "1820"})
    b = place("osm:way/1", "Al Hisn", names={"": ["حصن الشارقة"], "en": ["Al Hisn"]}, facts={"floors": "2"})
    (one,) = merge([a, b])
    assert one.id == "wikidata:Q1"
    assert one.facts == {"start": "1820", "floors": "2"}
    assert set(one.all_names()) == {"Sharjah Fort", "حصن الشارقة", "Al Hisn"}


def test_like_named_things_stay_apart_when_far_away_or_known_to_differ():
    a = place("wikidata:Q1", "Sharjah Fort")
    assert len(merge([a, place("osm:way/1", "Sharjah Fort", lat=25.37)])) == 2
    assert len(merge([a, place("wikidata:Q2", "Sharjah Fort")])) == 2


@pytest.fixture(autouse=True)
def no_gazetteer(monkeypatch):
    monkeypatch.setattr(gazetteer, "search", lambda asked: [])
    monkeypatch.setattr(gazetteer, "cities", lambda asked: [])


class Fake:
    """Answers by a piece of the host name; anything else is unreachable."""

    def __init__(self, **answers):
        self.answers, self.asked = answers, []

    def json(self, url, params=None, **kw):
        self.asked.append(url)
        for piece, answer in self.answers.items():
            if piece in url:
                return answer
        raise AgentMapError("no answer")


def item(index, qid, label, description, lat, lon, alias=()):
    terms = {"label": [label], "description": [description], "alias": list(alias)}
    return {"index": index, "title": qid, "coordinates": [{"lat": lat, "lon": lon}], "entityterms": terms}


LOUVRE = {
    "query": {
        "pages": [
            item(3, "Q3", "place du Louvre", "square in Paris, France", 48.86, 2.3405),
            item(1, "Q1", "Louvre", "museum in Paris, France", 48.8611, 2.3358),
            item(2, "Q9", "Louvre Hotel", "hotel in Tokyo", 35.0, 139.0),
        ]
    }
}


def test_coordinates_need_no_network():
    got = resolve(" 48.8606, 2.3376 ", Fake())
    assert (got.position.lat, got.position.lon) == (48.8606, 2.3376)
    with pytest.raises(AgentMapError, match="latitude comes first"):
        resolve("120.5, 48.1", Fake())


def test_a_landmark_wins_over_things_named_after_it_and_lists_them():
    fake = Fake(wikidata=LOUVRE)
    got = resolve("Louvre, Paris", fake)
    assert got.id == "wikidata:Q1"
    assert [a.name for a in got.alternatives] == ["place du Louvre"]
    assert sum("wiki" in url for url in fake.asked) == 1


def test_a_nickname_is_found_in_the_article_text():
    article = {
        "index": 1,
        "title": "Central Souq",
        "description": "Market in Sharjah",
        "extract": "The Central Souq, also known as the Blue Souk, is in Sharjah.",
        "coordinates": [{"lat": 25.35, "lon": 55.38}],
        "pageprops": {"wikibase_item": "Q5"},
    }
    got = resolve("blue souk, Sharjah", Fake(wikidata={}, wikipedia={"query": {"pages": [article]}}))
    assert (got.name, got.id) == ("Central Souq", "wikidata:Q5")
    article |= {"title": "Bus station", "extract": "The bus station in Sharjah is next to the Blue Souk."}
    with pytest.raises(AgentMapError, match="nearest misses were 'Bus station'"):
        resolve(
            "blue souk, Sharjah", Fake(wikidata={}, wikipedia={"query": {"pages": [article]}}, commons={})
        )


def test_photos_locate_a_name_only_when_most_of_them_agree():
    def photos(*spots):
        pages = [{"coordinates": [{"lat": lat, "lon": 55.38}]} for lat in spots]
        return Fake(wikidata={}, wikipedia={}, commons={"query": {"pages": pages}})

    got = resolve("Blue Souk, Sharjah", photos(25.350, 25.3504, 25.3508, 48.0))
    assert got.position.lat == 25.3504 and "3 photos" in got.kind
    for spots in ([25.35], [25.35, 48.0], [25.35, 25.3501, 48.0, 48.0001]):
        with pytest.raises(AgentMapError):
            resolve("Blue Souk, Sharjah", photos(*spots))


def test_extra_words_count_on_both_sides():
    assert agree("Louvre", "Musée du Louvre") == pytest.approx(2 / 3)
    assert agree("Rolla Square", "Al Rolla Square") == 1
    assert agree("the of", "The Of") == 1


def test_an_address_must_agree_in_its_words():
    def answer(label):
        feature = {"properties": {"label": label}, "geometry": {"coordinates": [2.33, 48.86]}}
        return Fake(geopf={"features": [feature]}, wikidata={}, wikipedia={})

    assert resolve("99 Rue de Rivoli, Paris", answer("99 Rue de Rivoli 75001 Paris")).position.lat == 48.86
    with pytest.raises(AgentMapError, match="nearest misses.*Rue de Rivoli"):
        resolve("99 Rue de Rivoli, Paris", answer("Rue de Rivoli 75001 Paris"))  # the street, not the house
    with pytest.raises(AgentMapError, match="nearest misses.*AGENTMAP_GEOCODER"):
        resolve("12 Al Arouba Street, Sharjah", answer("12 Rue Sharjah 31000 Toulouse"))


def test_silence_is_not_reported_as_absence():
    with pytest.raises(AgentMapError, match="not every source answered"):
        resolve("Louvre", Fake())


def test_the_place_in_the_named_city_wins_over_a_better_name_elsewhere(monkeypatch):
    def found(title, lat, lon):
        about = Provenance(source="wikidata", license=License(id="CC0-1.0"))
        return Match(name=title, position=LatLon(lat=lat, lon=lon), provenance=about)

    city = SimpleNamespace(name="Sharjah", at=LatLon(lat=25.337, lon=55.412))
    monkeypatch.setattr(places, "_cities_named", lambda asked, silent: [city])
    elsewhere, here = found("Al Hisn Fort", 25.6189, 56.2733), found("Sharjah Fort", 25.3586, 55.3864)
    monkeypatch.setattr(places, "_by_landmark", lambda http, asked: [(1.0, elsewhere), (0.8, here)])
    got = resolve("Al Hisn Fort, Sharjah", Fake())
    assert (got.name, got.doubt) == ("Sharjah Fort", None)

    monkeypatch.setattr(places, "_by_landmark", lambda http, asked: [(1.0, elsewhere)])
    with pytest.raises(AgentMapError, match="is 9. km from Sharjah.*not every source answered"):
        resolve("Al Hisn Fort, Sharjah", Fake())
    monkeypatch.setattr(places, "_by_article", lambda http, asked: [])
    for quiet in ("_by_gazetteer", "_by_french_address", "_by_photos"):
        monkeypatch.setattr(places, quiet, lambda http, asked: [])
    assert "km from Sharjah" in resolve("Al Hisn Fort, Sharjah", Fake()).doubt


def test_streets_of_one_name_in_a_city_are_told_apart():
    long = [(28.97 + 0.002 * i, 41.03) for i in range(8)]
    short = [(28.90, 41.04), (28.901, 41.04)]
    first, second = places._apart(short + long, LatLon(lat=41.01, lon=28.95))
    assert first.lon == pytest.approx(28.977, abs=0.002) and second.lon == pytest.approx(28.9, abs=0.002)


def test_a_street_named_after_what_was_asked_for_is_not_it(monkeypatch):
    def match(name, kind):
        about = Provenance(source="t", license=License(id="CC0-1.0"))
        return Match(name=name, kind=kind, position=LatLon(lat=48.86, lon=2.34), provenance=about)

    street, church = match("Rue Saint-Germain", "street"), match("Église Saint-Germain", "church, FR")
    scores = lambda asked: [s for s, _ in places._judged(asked, [(1.0, street), (0.9, church)])]  # noqa: E731
    assert scores("church of Saint-Germain, Paris") == [0.65, 0.9]
    assert scores("Saint-Germain, Paris") == [0.85, 0.9]
    assert scores("Rue Saint-Germain, Paris") == scores("5 Saint-Germain, Paris") == [1.0, 0.9]
    stop, mosque = match("Jama Masjid", "subway, on the street map"), match("Jama Masjid", "mosque, IN")
    assert [s for s, _ in places._judged("Jama Masjid mosque", [(1.0, stop), (0.9, mosque)])] == [0.65, 0.9]
    assert places._judged("Jama Masjid station", [(1.0, stop)])[0][0] == 1.0
    named_so = match("Church Road", "street")
    assert places._judged("Church, York", [(1.0, named_so)])[0][0] == 0.85
    assert places._without_kind("church of Saint-Germain, Paris") == "Saint-Germain, Paris"
    assert places._without_kind("Louvre, Paris") is None and places._without_kind("Museum, Paris") is None

    for quiet in ("_by_gazetteer", "_by_french_address", "_by_landmark", "_by_article", "_by_photos"):
        monkeypatch.setattr(places, quiet, lambda http, asked: [])
    monkeypatch.setattr(places, "_by_street_map", lambda http, asked: [(1.0, street)])
    monkeypatch.setattr(places, "_cities_named", lambda asked, silent: [])
    assert "a church was asked for and this is a street" in resolve("church of Saint-Germain", Fake()).doubt


def test_the_street_map_names_what_is_worth_seeing(monkeypatch, tmp_path):
    from agentmap.street import mvt, net

    def thing(id, name, kind, rank, lon=2.0):
        said = {"name": name, "class": kind, "subclass": kind, "rank": rank}
        return mvt.Feature(layer="poi", id=id, properties=said, lines=[[(lon, 48.0)]])

    found = [
        thing(11818628402, "Museo", "museum", 27),
        thing(31, "Gare", "railway", 2),
        thing(41, "Kiosk", "shop", 1),
        thing(51, None, "museum", 1),
        thing(61, "Far", "museum", 1, lon=2.01),
    ]
    (tmp_path / "t").write_bytes(b"")
    monkeypatch.setattr(net.Net, "json", lambda self, url: {"tiles": ["{z}/{x}/{y}"]})
    monkeypatch.setattr(net.Net, "files", lambda self, urls, **kw: [tmp_path / "t" for _ in urls])
    monkeypatch.setattr(mvt, "decode", lambda *a: found)
    got = places.from_street_map(None, 48.0, 2.0, 300)
    assert [(p.id, p.name) for p in got] == [("osm:node/3", "Gare"), ("osm:way/1181862840", "Museo")]


def test_a_sight_is_found_around_the_part_of_its_name_that_is_known(monkeypatch):
    from agentmap.finds import gazetteer

    louvre = SimpleNamespace(at=LatLon(lat=48.861, lon=2.336))
    monkeypatch.setattr(gazetteer, "cities", lambda asked: [])
    monkeypatch.setattr(gazetteer, "search", lambda w: [(1.0, louvre)] if w == "louvre" else [])
    sights = [place("osm:way/1", "Pyramide du Louvre"), place("osm:way/2", "École du Louvre")]
    for p in sights:
        p.kinds = ["attraction"]
        p.provenance = [Provenance(source="t", license=License(id="ODbL-1.0"))]
    monkeypatch.setattr(places, "from_street_map", lambda *a, **kw: sights)
    assert [m.name for _, m in places._by_sights(None, "Louvre Pyramid")] == ["Pyramide du Louvre"]
    assert [m.name for _, m in places._by_sights(None, "Louvre school of art")] == []
    assert places._by_sights(None, "Grand Pyramid") == []


def test_what_else_has_the_name_is_told_with_its_position(monkeypatch):
    about = Provenance(source="t", license=License(id="CC0-1.0"))
    church = Match(name="Église X", kind="church, FR", position=LatLon(lat=48.86, lon=2.34), provenance=about)
    street = Match(name="Rue X", kind="street", position=LatLon(lat=48.863, lon=2.34), provenance=about)
    for quiet in ("_by_french_address", "_by_street_map", "_by_sights"):
        monkeypatch.setattr(places, quiet, lambda http, asked: [])
    monkeypatch.setattr(places, "_by_gazetteer", lambda http, asked: [(1.0, street), (0.95, church)])
    monkeypatch.setattr(places, "_cities_named", lambda asked, silent: [])
    got = resolve("X", Fake())
    assert got.name == "Église X"
    assert got.doubt == "took Église X (church); also named so: Rue X (street) at 48.8630,2.3400"


@pytest.mark.parametrize(
    ("asked", "number", "turned"),
    [
        ("rue Oberkampf 100, Paris", "100", "100 rue Oberkampf, Paris"),
        ("12 bis rue X, Paris", "12 bis", "12 bis rue X, Paris"),
        ("Hauptstraße 5a, Freiburg", "5a", "5a Hauptstraße, Freiburg"),
        ("Pier 39, San Francisco", None, "Pier 39, San Francisco"),
        ("42nd Street, New York", None, "42nd Street, New York"),
        ("Louvre, Paris", None, "Louvre, Paris"),
    ],
)
def test_a_house_number_is_read_in_either_order(asked, number, turned):
    assert places._house_number(asked) == number and places._number_first(asked) == turned


def test_a_house_number_that_is_not_known_is_told(monkeypatch):
    about = Provenance(source="t", license=License(id="CC0-1.0"))
    at = LatLon(lat=52.52, lon=13.38)
    street = Match(name="X-Straße", kind="street", position=at, provenance=about)
    station = Match(name="Bahnhof X-Straße", kind="railway station, DE", position=at, provenance=about)
    for quiet in ("_by_french_address", "_by_us_address", "_by_sights", "_by_gazetteer"):
        monkeypatch.setattr(places, quiet, lambda http, asked: [])
    monkeypatch.setattr(places, "_by_street_map", lambda http, asked: [(1.0, station), (0.7, street)])
    monkeypatch.setattr(places, "_cities_named", lambda asked, silent: [])
    got = resolve("X-Straße 100, Berlin", Fake())
    assert got.name == "X-Straße" and "house number 100 is not known" in got.doubt


def test_a_number_may_be_the_name_of_a_street_and_the_exact_name_beats_a_similar_one(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from agentmap.finds import gazetteer
    from agentmap.street import mvt, net

    town = LatLon(lat=6.25, lon=-75.57)
    near = {
        "Carrera 71": 0.001,
        "Queen's Road East": 0.001,
    }  # km from the centre: the first look finds only these
    far = {"Carrera 70": 0.04, "Queen's Road West": 0.04, "улица Воровского": 0.04}
    calls = []

    def decode(data, z, x, y, layers, bbox=None):
        if (x, y) != calls[-1][0]:
            return []
        streets = near if len(calls) == 1 else far
        latin = {"улица Воровского": "ulitsa Vorovskogo"}
        return [
            SimpleNamespace(
                properties={"name": n, "name:latin": latin.get(n, n)}, lines=[[(town.lon + d, town.lat)]]
            )
            for n, d in streets.items()
        ]

    class Net:
        def json(self, url):
            return {"tiles": ["{z}/{x}/{y}"]}

        def files(self, urls, **k):
            calls.append([tuple(map(int, u.split("/")[1:])) for u in urls])
            (tmp_path / "tile").write_bytes(b"")
            return [tmp_path / "tile"] * len(urls)

    monkeypatch.setattr(mvt, "decode", decode)
    monkeypatch.setattr(net, "Net", Net)
    entry = SimpleNamespace(at=town, people=500_000)
    monkeypatch.setattr(gazetteer, "cities", lambda asked: [entry])

    def found(asked):
        calls.clear()
        return [(m.name, m.kind, s) for s, m in places._by_street_map(None, asked)]

    assert found("Carrera 70, Medellín") == [("Carrera 70", "street", 0.95)]
    assert found("Cra. 70, Medellín") == found("Carrera 70, Medellín")
    assert found("Queen's Road West, Hong Kong")[0][0] == "Queen's Road West"
    assert found("Ulitsa Vorovskogo, Orenburg")[0][0] == "ulitsa Vorovskogo"
    assert found("Queen's Road Wesst, Hong Kong")[0][2] < 0.75  # a guess, which `resolve` says
    assert found("Queen's Road North, Hong Kong") == []


def test_words_after_a_landmark_and_its_city_are_named_and_not_an_error(monkeypatch):
    given = Provenance(source="t", license=License(id="CC0-1.0", commercial=True, derivatives=True))
    gate = Match(name="Holstentor", position=LatLon(lat=53.866, lon=10.68), kind="gate, DE", provenance=given)
    city = SimpleNamespace(name="Lübeck", people=200_000, at=gate.position)
    monkeypatch.setattr(gazetteer, "_split", lambda q: [("holstentor", city)] if "Lübeck" in q else [])
    monkeypatch.setattr(gazetteer, "cities", lambda q: [city] if q.endswith("Hamburg") else [])
    known = {"holstentor, Lübeck": [(1.0, gate)]}
    monkeypatch.setattr(places, "_by_gazetteer", lambda http, q: known.get(q, []))
    ((score, found),) = places._by_first_words(None, "Holstentor Lübeck Feldseite")
    assert score >= 0.7 and (found.name, found.unused) == ("Holstentor", "Feldseite")
    assert places._by_first_words(None, "Holstentor Lübeck Hamburg") == []  # the rest names another city
    assert places._by_first_words(None, "Feldseite Holstentor Lübeck") == []
