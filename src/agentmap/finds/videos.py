"""Videos of a place: files we may use, and links to where more can be watched."""

from __future__ import annotations

import re
import threading
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from urllib.parse import quote_plus

from pydantic import BaseModel, Field

from agentmap.core import AgentMapError, Gap, LatLon, View, Workspace

from . import licenses
from .errands import Errands
from .http import Http
from .pictures import _CERTAINTY, _namesake, _phrases, shows
from .places import ALL, FEW_REQUESTS, Place, fold, landmarks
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
    again_in_s: int | None = None


def _links(places: list[Place], cities: list[str]) -> list[Link]:
    """YouTube searches in the languages of the place. `sp` is the site's own filter for Creative Commons."""
    out = []
    for place in places[:4]:
        local = [n for code, names in place.names.items() if code not in ("en", "mul") for n in names[:1]]
        for name in dict.fromkeys([place.name, *local[:1]]):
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


class _Films(Errands):
    """The searches for one place, one Commons request after another and the Internet Archive beside them."""

    def __init__(
        self, http: Http, here: LatLon, radius_m: float, names: list[str], cities: list[str], seconds
    ):
        super().__init__(seconds)
        self.http, self.here, self.radius_m = http, here, radius_m
        self.names, self.cities = names, cities
        self.places = [_called(names, here)] if names else []
        self.offered: dict[str, View] = {}
        self.told: set[str] | None = None  # what the last answer knew

    def start(self) -> None:
        if not self.names:
            self.begin("landmarks", self.known, self.search)
        else:
            self.search(self.places)

    def known(self) -> list[Place]:
        for sources in (FEW_REQUESTS, ALL):
            found, silent = landmarks(self.here.lat, self.here.lon, self.radius_m, self.http, sources=sources)
            if found or not silent:
                return found[:12]
        raise AgentMapError(f"no landmark to search by: {'; '.join(silent)}")

    def search(self, places: object) -> None:
        self.places = list(places)
        self.cities = list(dict.fromkeys([*self.cities, *(a for p in self.places for a in p.within)]))
        h, r = self.here, self.radius_m
        asked = [f"filetype:video nearcoord:{max(10, r):.0f}m,{h.lat},{h.lon}"]
        for words in _phrases(self.places)[:1] + _phrases([_called([c], h) for c in self.cities[:1]]):
            # Commons joins words with AND before OR, so each name needs its own filter.
            asked.insert(-1, " OR ".join(f"filetype:video {p}" for p in words.split(" OR ")))
        self.commons(asked)
        names = [n for p in self.places for n in p.all_names()[:3]]
        query = Query(names=names, context=self.cities, lat=h.lat, lon=h.lon)
        self.begin(
            "internet archive: videos",
            lambda: internet_archive.search(self.http.hurried(30), query, media="video", each=self.take),
            self.take,
        )

    def commons(self, asked: list[str]) -> None:
        """Strangers get ten requests a minute, so the next one waits for the last."""
        if asked:
            words, *rest = asked
            h, where = (
                self.here,
                "by location" if "nearcoord" in asked[0] else words.replace("filetype:video ", ""),
            )

            def done(views: object) -> None:
                self.take(views)
                self.commons(rest)

            job = lambda: commons.glance(self.http, h.lat, h.lon, self.radius_m, words)  # noqa: E731
            self.begin(f"commons: videos {where[:60]}", job, done)

    def take(self, views: object) -> None:
        with self.lock:
            for v in views:
                self.offered.setdefault(v.id, v)


def _about(film: View, places: list[Place], cities: list[str]) -> bool:
    """Whether title or subjects name the place or its city; descriptions mention far more than a film shows."""
    said = " ".join([film.extra.get("title") or "", *film.extra.get("categories", [])])
    return _says(said, [*cities, *(n for p in places for n in p.all_names())])


def _says(text: str, names: list[str]) -> bool:
    return any(f" {fold(n)} " in f" {fold(text)} " for n in names)


def _in_title(film: View, places: list[Place], cities: list[str]) -> int:
    """2 when the title names the place, 1 when only its city. A keyword is often there to be found, not to describe."""
    title = film.extra.get("title") or ""
    return 2 if _says(title, [n for p in places for n in p.all_names()]) else int(_says(title, cities))


def _called(names: list[str], here: LatLon) -> Place:
    return Place(id=f"name:{names[0]}", name=names[0], names={"": names}, position=here, distance_m=0)


_going: dict[tuple, _Films] = {}
_guard = threading.Lock()


def find_videos(
    ws: Workspace,
    lat: float,
    lon: float,
    radius_m: float = 1000,
    *,
    names: list[str] | None = None,
    cities: list[str] | None = None,
    limit: int = 30,
    seconds: float = 15,
    http: Http | None = None,
    progress: Callable[[float, float | None, str], None] = lambda *a: None,
) -> VideoSearch:
    """Answers after `seconds` with what there is; the same call again goes on from there."""
    here, gaps, out = LatLon(lat=lat, lon=lon), [], Counter()
    key = (round(lat, 5), round(lon, 5), radius_m, tuple(names or ()), tuple(cities or ()))
    with _guard:
        for k in [k for k, old in _going.items() if old.left() < -600]:
            del _going[k]
        search = _going.get(key)
        if search:
            search.resume(seconds)
        else:
            search = _Films(http or Http(patience=20), here, radius_m, names or [], cities or [], seconds)
            search.start()
            _going[key] = search
    said = 0.0
    while search.pending and search.left() > 0 and not search.all_paused():
        time.sleep(0.05)
        if time.monotonic() - said > 1:
            said = time.monotonic()
            progress(len(search.offered), None, f"waiting for {', '.join(sorted(search.pending))}"[:200])
    with search.lock:
        found = [v.model_copy(deep=True) for v in search.offered.values()]
        failed, pending = dict(search.failed), sorted(search.pending)
        # Who came back in vain is not sent round again.
        again_in_s = None if search.told == search.offered.keys() else search.next_in()
        search.told = set(search.offered)
        asked, cities = list(search.places), list(search.cities)
    around, videos = {fold(c) for c in cities}, []
    for v in found:
        if v.extra.get("media") != "video":
            continue
        v.extra["shows"] = shows(v, asked, {})
        if not licenses.is_open(v.provenance.license) or not v.remote_url:
            out["licence does not clearly allow adaptation"] += 1
        elif v.extra.get("matched") == "text" and not _about(v, asked, cities):
            out["mentions the place only in its description"] += 1
        elif _namesake(v, around):
            out["may show a namesake elsewhere"] += 1
        else:
            videos.append(v)
    # Titles naming the place first, then its city, then the rest; longer films hold more views.
    videos.sort(
        key=lambda v: (
            -_in_title(v, asked, cities),
            -max((_CERTAINTY[s["certainty"]] for s in v.extra["shows"]), default=0.4),
            -min(v.extra.get("duration_s") or 0, 1200),
        )
    )
    again = "; the same call again goes on from here" if again_in_s else ""
    for what, why in failed.items():
        why = f"not searched yet, so more may exist: {why}{again}"
        gaps.append(Gap(what=what, why=why, where=here, tried=[what]))
    if late := [p for p in pending if p not in failed]:
        why = f"no answer within {seconds:.0f} s, so more may exist{again}"
        gaps.append(Gap(what=", ".join(late), why=why, where=here))
    if not videos and not failed and not pending:
        why = "no openly licensed video names a landmark here or was filmed here"
        gaps.append(Gap(what="videos", why=why, where=here, tried=["commons", "internet archive"]))
    ws.put("views", *videos[:limit])
    return VideoSearch(
        videos=videos[:limit],
        links=_links(asked, cities),
        left_out=dict(out),
        gaps=gaps,
        again_in_s=again_in_s,
    )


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
