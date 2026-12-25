from agentmap.core import LatLon
from agentmap.finds.places import Place, fold, merge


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
