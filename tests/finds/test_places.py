import pytest

from agentmap.core import AgentMapError, LatLon
from agentmap.finds import gazetteer
from agentmap.finds.names import agree, fold
from agentmap.finds.places import Place, merge, resolve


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
