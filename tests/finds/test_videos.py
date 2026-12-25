import threading

import pytest

from agentmap.core import AgentMapError, Camera, License, Provenance, View, Workspace
from agentmap.finds import videos
from agentmap.finds.sources import commons, internet_archive


def film(id, title, license="CC-BY-4.0", **extra):
    terms = License(id=license, commercial=True, derivatives=license.startswith("CC-BY-4"))
    return View(
        id=id,
        camera=Camera(),
        remote_url=f"https://example.org/{id}.webm",
        provenance=Provenance(source="commons", license=terms),
        extra={"title": title, "media": "video", **({"matched": "text"} | extra)},
    )


@pytest.fixture
def ask(tmp_path, monkeypatch):
    monkeypatch.setattr(videos, "_going", {})
    monkeypatch.setattr(internet_archive, "search", lambda *a, **kw: [])
    where = {"names": ["Louvre"], "cities": ["Paris"]}
    return lambda seconds=2: videos.find_videos(Workspace(tmp_path), 48.861, 2.336, seconds=seconds, **where)


def test_films_whose_title_names_the_place_come_first_and_then_the_longest(ask, monkeypatch):
    asked = []

    def glance(http, lat, lon, radius_m, words=None, page=0):
        asked.append(words)
        if "nearcoord" in words:
            return [film("near", "A walk", duration_s=900, matched="near")]
        talk = film("talk", "Rosary", description="with a painting from the Louvre, Paris", duration_s=2000)
        tagged = film("tagged", "An interview", categories=["politics", "Louvre", "Paris"], duration_s=900)
        closed = film("closed", "Louvre, Paris", license="CC-BY-ND-4.0")
        return [
            film("short", "Louvre, Paris", duration_s=20),
            film("long", "Louvre, Paris, in rain", duration_s=300),
            closed,
            talk,
            tagged,
        ]

    monkeypatch.setattr(commons, "glance", glance)
    got = ask()
    assert [v.id for v in got.videos] == ["long", "short", "tagged", "near"]
    assert got.left_out == {
        "licence does not clearly allow adaptation": 1,
        "mentions the place only in its description": 1,
    }
    assert "nearcoord" in asked[-1] and all(w.startswith("filetype:video") for w in asked)
    assert got.gaps == [] and got.again_in_s is None and any("youtube" in link.url for link in got.links)


def test_a_late_source_is_named_and_the_same_call_has_its_films(ask, monkeypatch):
    there = threading.Event()

    def glance(http, lat, lon, radius_m, words=None, page=0):
        there.wait(10)
        return [film("one", "Louvre, Paris")]

    monkeypatch.setattr(commons, "glance", glance)
    first = ask(0.3)
    assert first.videos == [] and "more may exist" in first.gaps[0].why and first.again_in_s
    there.set()
    assert [v.id for v in ask().videos] == ["one"]


def test_a_refusal_is_not_reported_as_absence(ask, monkeypatch):
    def glance(*a, **kw):
        raise AgentMapError("commons.wikimedia.org answered 403 Forbidden")

    monkeypatch.setattr(commons, "glance", glance)
    (gap,) = ask().gaps
    assert "403" in gap.why and "not searched yet" in gap.why
