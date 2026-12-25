"""Videos of a place: files we may use, and links to where more can be watched."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from urllib.parse import quote_plus

from pydantic import BaseModel, Field

from agentmap.core import AgentMapError, Gap, LatLon, View, Workspace

from . import licenses
from .http import Http
from .pictures import _CERTAINTY, _ask, _namesake, _phrases, shows
from .places import Place, fold, landmarks
from .sources import Query, commons, internet_archive


class Link(BaseModel):
    """A search a person can open. What it leads to was not checked and is not downloaded."""

    what: str
    url: str


class VideoSearch(BaseModel):
    videos: list[View] = Field(default_factory=list, description="Openly licensed files, most certain first")
    links: list[Link] = Field(default_factory=list)
    left_out: dict[str, int] = Field(default_factory=dict)
    gaps: list[Gap] = Field(default_factory=list)


def _links(places: list[Place], cities: list[str]) -> list[Link]:
    """YouTube searches in the languages of the place. `sp` is the site's own filter for Creative Commons."""
    out = []
    for place in places[:4]:
        local = [n for code, names in place.names.items() if code not in ("en", "mul") for n in names[:1]]
        for name in [place.name, *local[:1]]:
            words = (
                name
                if any(fold(c) in fold(name) for c in cities)
                else f"{name} {cities[0] if cities else ''}"
            )
            url = f"https://www.youtube.com/results?search_query={quote_plus(words.strip())}"
            out.append(Link(what=f"YouTube: {words.strip()}", url=url))
    for city in cities[:1]:
        url = f"https://www.youtube.com/results?search_query={quote_plus(city + ' walking tour 4k')}"
        out.append(Link(what=f"YouTube: walks in {city}", url=url))
        out.append(
            Link(what=f"YouTube: walks in {city}, Creative Commons only", url=url + "&sp=EgIwAQ%253D%253D")
        )
    return out


def find_videos(
    ws: Workspace,
    lat: float,
    lon: float,
    radius_m: float = 1000,
    *,
    names: list[str] | None = None,
    limit: int = 30,
    http: Http | None = None,
    progress: Callable[[float, float, str], None] = lambda *a: None,
) -> VideoSearch:
    http = http or Http(patience=120)
    here, gaps, out = LatLon(lat=lat, lon=lon), [], Counter()
    progress(0, 1, "landmarks")
    places, silent = landmarks(lat, lon, radius_m, http)
    gaps += [Gap(what="landmarks", why=s, where=here, tried=[s.split(":")[0]]) for s in silent]
    if names:
        wanted = [fold(n) for n in names]
        known = [p for p in places if any(w in fold(n) for w in wanted for n in p.all_names())]
        places = known or [
            Place(id=f"name:{names[0]}", name=names[0], names={"": names}, position=here, distance_m=0)
        ]
    asked = places[:12]
    cities = list(dict.fromkeys(a for p in asked for a in p.within))
    progress(0.3, 1, "archives")

    phrases = [
        *_phrases(asked),
        *_phrases([Place(id="", name=c, position=here, distance_m=0) for c in cities[:3]]),
    ]
    jobs = {"commons: videos by location": lambda: commons.near(http, lat, lon, radius_m)}
    for n, words in enumerate(phrases, 1):
        # Commons joins words with AND before OR, so each name needs its own filter.
        words = " OR ".join(f"filetype:video {p}" for p in words.split(" OR "))
        jobs[f"commons: videos by name, part {n}"] = lambda words=words: commons.text(http, words, 50)
    query = Query(names=[n for p in asked for n in p.all_names()[:3]], context=cities, lat=lat, lon=lon)
    jobs["internet archive: videos"] = lambda: internet_archive.search(http.hurried(30), query, media="video")
    answers = _ask(jobs, gaps, here)
    near = answers.pop("commons: videos by location", [])
    found = answers.pop("internet archive: videos", [])
    ids = dict.fromkeys(near, "near")
    for hits in answers.values():
        ids |= {i: "text" for i in hits if i not in ids}
    try:
        found += commons.details(http, ids)
    except AgentMapError as e:
        gaps.append(Gap(what="commons: details of videos", why=str(e), where=here, tried=["commons"]))
    around, videos = {fold(c) for c in cities}, []
    for v in found:
        if v.extra.get("media") != "video":
            continue
        v.extra["shows"] = shows(v, asked, {})
        if not licenses.is_open(v.provenance.license) or not v.remote_url:
            out["licence does not clearly allow adaptation"] += 1
        elif _namesake(v, around):
            out["may show a namesake elsewhere"] += 1
        else:
            videos.append(v)
    # A named landmark first, then the city, then whatever was filmed nearby; longer films hold more views.
    videos.sort(
        key=lambda v: (
            -max((_CERTAINTY[s["certainty"]] for s in v.extra["shows"]), default=0.4),
            -min(v.extra.get("duration_s") or 0, 1200),
        )
    )
    if not videos:
        why = "no openly licensed video names a landmark here or was filmed here"
        gaps.append(Gap(what="videos", why=why, where=here, tried=["commons", "internet archive"]))
    ws.put("views", *videos[:limit])
    return VideoSearch(videos=videos[:limit], links=_links(asked, cities), left_out=dict(out), gaps=gaps)


def fetch(ws: Workspace, id: str, http: Http | None = None) -> View:
    """Download the file of a video found before, so that `footage.import_footage` can take its frames."""
    view = ws.get("views", View, id)
    if view.path and ws.path(view.path).exists():
        return view
    if view.extra.get("media") != "video" or not view.remote_url:
        raise AgentMapError(f"{id} is not a video with a file to download")
    if not licenses.is_open(view.provenance.license):
        raise AgentMapError(
            f"{id} has the licence {view.provenance.license.id!r}, which does not allow taking frames"
        )
    suffix = Path(view.remote_url.split("?")[0]).suffix.lower() or ".webm"
    view.path = f"files/finds/videos/{re.sub(r'[^A-Za-z0-9]+', '-', id)}{suffix}"
    (http or Http(patience=120)).download(view.remote_url, ws.path(view.path), limit=2_000_000_000)
    ws.put("views", view)
    return view
