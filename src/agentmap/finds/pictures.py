"""The best open pictures of a place: gathered from archives, looked at, deduplicated and ranked."""

from __future__ import annotations

import json
import math
import re
import shutil
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from functools import lru_cache
from itertools import zip_longest
from pathlib import Path

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from agentmap.core import AgentMapError, Gap, LatLon, Projection, View, Workspace, distance
from agentmap.core.http import cache_dir

from . import licenses, look, match, quality
from .errands import Errands
from .http import Http
from .places import ALL, FEW_REQUESTS, Place, Unfetched, fold, from_street_map, landmarks, merge, same
from .rides import among
from .sources import Query, commons, internet_archive, ksamsok, loc, openverse

# How much a kind of shot helps someone who wants to rebuild a place.
_WORTH = {
    "exterior": 1.0,
    "street": 1.0,
    "aerial": 0.85,
    "courtyard": 0.85,
    "plan": 0.7,
    "detail": 0.6,
    "interior": 0.45,
    "nature": 0.1,
    "graphic": 0.1,
    "people": 0.05,
    "object": 0.05,
}
_PARTS = ("interior", "detail", "plan", "graphic", "object")
_CERTAINTY = {"stated": 1.0, "named": 0.9, "matched": 0.8, "nearby": 0.6}


class PictureSearch(BaseModel):
    """`pictures` come best first, chosen so that the first ones differ from each other."""

    found: int = Field(description="Distinct pictures the archives offered")
    kept: int = Field(description="Of those, how many passed licence, date and content")
    left_out: dict[str, int] = Field(default_factory=dict, description="Why the others were not kept")
    again_in_s: int | None = Field(
        default=None,
        description="Seconds after which the same call can bring something new; None: nothing to wait for",
    )
    places: list[Place] = Field(default_factory=list)
    pictures: list[View] = Field(default_factory=list)
    gaps: list[Gap] = Field(default_factory=list)
    not_fetched: list[Unfetched] = Field(default_factory=list, description="Nearest first, at most 40")


def shows(view: View, places: Iterable[Place], filed: dict[str, set[str]]) -> list[dict[str, str]]:
    """Which places a picture shows according to its archive, and on what grounds.

    "stated": filed under the place or tagged as depicting it. "named": the title or description uses its name.
    "matched", added later: it shares details with pictures of the place, checked by geometry.
    "nearby": only the camera position suggests it, which says nothing about the direction it looked in.
    """
    extra = view.extra
    words = " ".join([extra.get("title", ""), extra.get("description") or "", *extra.get("categories", [])])
    text = f" {fold(words)} "
    out = []
    for place in places:
        if view.id in filed.get(place.id, ()):
            grounds, why = "stated", "filed under this place"
        elif name := next(
            (n for n in place.all_names() if len(fold(n)) > 3 and f" {fold(n)} " in text), None
        ):
            grounds, why = "named", f"its text says {name!r}"
        elif view.camera.position and distance(view.camera.position, place.position) < 60:
            grounds, why = "nearby", "taken within 60 m"
        else:
            continue
        out.append({"place": place.id, "name": place.name, "certainty": grounds, "because": why})
    return sorted(out, key=lambda s: -_CERTAINTY[s["certainty"]])


_SEEN_FROM = (
    r"\b(?:(?:seen |views? )?from|vom|(?:blick|aussicht) (?:von|aus)|depuis|desde|vist[ao] d[ae]l*|dalla?)"
    r"(?: (?:the|der|dem|le|la|el|los|top|roof|dach|toit|tetto|techo|tower|turm|tour|torre|of|de|du|del|des)){0,4} "
)

_FLOWN = re.compile(r"\b(aerial|air|drone|luftbild\w*|luftaufnahme\w*|aerien\w*|aere[ao]s?)\b")


def role(view: View, place: Place, others: Iterable[Place]) -> tuple[str, float]:
    """What the place named in a picture's text is to the picture, and how much that counts: its subject, one of
    several, only mentioned, or where the photographer stood. "Blue Mosque from Hagia Sophia" shows the mosque."""
    title = fold(str(view.extra.get("title") or ""))
    own = [n for n in map(fold, place.all_names()) if len(n) > 3]
    filed = [fold(c) for c in view.extra.get("categories", [])]
    for text in [
        title,
        *(c for c in filed if re.match(r"(views?|blick|aussicht|vues?|vistas?|panoram\w*) ", c)),
    ]:
        for name in own:
            if re.search(rf"{_SEEN_FROM}{re.escape(name)}\b", text) and not text.startswith(name):
                return "seen from it", 0.35
    first = min((m.start() for n in own if (m := re.search(rf"\b{re.escape(n)}\b", title))), default=None)
    names = {n for p in others if p.id != place.id for n in map(fold, p.all_names()[:4]) if len(n) > 4}
    names = {n for n in names if not any(n in o or o in n for o in own)}
    also = [m.start() for n in names if (m := re.search(rf"\b{re.escape(n)}\b", title))]
    if first is None:
        return ("beside another", 0.6) if also else ("only mentioned", 0.8)
    if also:
        return "one of several", 0.8 if first < min(also) else 0.6
    return "subject", 1.0


def year(view: View) -> int | None:
    """The year a picture was taken, also when the archive only gives something like 'circa 1937'."""
    if view.provenance.captured_at:
        return view.provenance.captured_at.year
    m = re.search(r"\b(1[89]\d\d|20\d\d)\b", str(view.extra.get("captured") or ""))
    return int(m.group(1)) if m else None


def _duplicates(views: list[View], small: dict[str, Path], vectors: np.ndarray | None) -> dict[str, str]:
    """Maps a repeated picture to the one it repeats. `views` come best first, so the best one stays."""
    prints = [_measured(small[v.id])[1] for v in views]
    luma: dict[int, np.ndarray] = {}

    def gray(i: int) -> np.ndarray:
        if i not in luma:
            luma[i] = quality.gray(small[views[i].id], quality.TRACK_SIZE)
        return luma[i]

    repeats: dict[str, str] = {}
    for i, view in enumerate(views):
        for j in range(i):
            if views[j].id in repeats:
                continue
            alike = quality.hamming(prints[i], prints[j]) <= 12
            if vectors is not None:
                alike = alike or float(vectors[i] @ vectors[j]) > 0.93
            if alike and quality.near_duplicate(gray(i), gray(j)):
                repeats[view.id] = views[j].id
                break
    return repeats


def _order(
    scores: list[float], vectors: np.ndarray | None, groups: list[str], variety: float = 0.6
) -> list[int]:
    """Best first, but each pick is worth less the more it resembles, or shares a place with, earlier ones."""
    crowd = 0.85 if variety >= 0.6 else 1.0
    left, picked, seen = set(range(len(scores))), [], Counter()
    closest = np.zeros(len(scores))
    while left:
        i = max(left, key=lambda k: scores[k] * (1 - variety * closest[k]) * crowd ** seen[groups[k]])
        left.remove(i)
        picked.append(i)
        seen[groups[i]] += 1
        if vectors is not None:
            closest = np.maximum(closest, np.clip((vectors @ vectors[i] - 0.6) / 0.35, 0, 1))
    return picked


def _phrases(places: list[Place], longest: int = 280) -> list[str]:
    """Every name of every place, packed into as few queries as the 300 characters Commons accepts allow."""
    queries: list[str] = []
    for name in dict.fromkeys(n for p in places for n in p.all_names()[:4] if len(fold(n)) > 4):
        phrase = '"' + name.replace('"', " ") + '"'
        if queries and len(queries[-1]) + len(phrase) + 4 <= longest:
            queries[-1] += f" OR {phrase}"
        else:
            queries.append(phrase)
    return queries


def _namesake(view: View, context: set[str]) -> bool:
    """Found by name alone, with nothing in its text that ties it to this city. There are many Clock Towers."""
    if not context or view.camera.position or view.extra.get("matched") != "text":
        return False
    extra = view.extra
    words = " ".join([extra.get("title", ""), extra.get("description") or "", *extra.get("categories", [])])
    text = f" {fold(words)} "
    return not any(f" {c} " in text for c in context)


_UNLIKELY = re.compile(
    r"\b(statues?|sculptures?|busts?|paintings?|portraits?|interiors?|exhibits?|exhibitions?|collections?|coins?|"
    r"manuscripts?|tombs?|plaques?|signs?|details?|reliefs?|fragments?|maps?|logos?|weapons?|inside|galler(y|ies))\b"
)
_LIKELY = re.compile(
    r"\b(streets?|roads?|rue|stra(ss|ß)e|calle|via|avenue|boulevard|squares?|places?|platz|plaza|piazza|facades?|"
    r"fassaden?|fachadas?|exteriors?|buildings?|houses?|bridges?|markets?|views?|gates?|towers?)\b"
)


class _Search(Errands):
    """Sources, downloads and the model at work side by side, so that the slowest never decides.

    Threads are daemons. Whoever is late is left behind but goes on for a while, also waiting out a pause that a
    service asked for; the same search again joins in with what there is by then.
    """

    def __init__(self, http: Http, here: LatLon, radius_m: float, seconds: float | None, **wanted) -> None:
        super().__init__(seconds)
        self.http, self.here, self.radius_m = http, here, radius_m
        self.files_http = Http(patience=30)
        self.ws: Workspace = wanted["ws"]
        self.cover: bool = wanted["cover"]
        self.uncovered: str | None = None  # why faces were not covered
        self.about: Place | None = wanted["about"]
        self.along: bool = wanted["along"]  # a street or address: its both sides are what was asked for
        self.context: list[str] = wanted["context"]
        self.years: tuple[int, int] | None = wanted["years"]
        self.most: float = float("inf") if seconds else max(200, 4 * wanted["limit"])
        self.ahead = 2 * wanted["limit"]  # how many to have fetched, if need be after the answer
        self.wanted: set[str] = set()  # the words of the description asked for now
        self.silent: list[str] = []
        self.map_known = threading.Event()
        self.given: dict[tuple, set[str]] = {}  # what earlier answers held, by how they were asked
        self.known: set[str] | None = None  # all that could be shown at the last answer
        self.heard: set[str] = set()  # what Commons had offered by then
        self.refusals = 0  # answers in a row for which it gave nothing new
        self.files_from = 0.0  # when a server of files that asked for a pause may be asked again
        self.wide = False
        self.large_one = (
            threading.Lock()
        )  # one at a time: panoramas are large, and so is the model that reads
        self.offered: dict[str, View] = {}
        self.filed: dict[str, set[str]] = {}
        self.places: list[Place] = [self.about] if self.about else []
        self.pages, self.last_page = 0, False
        self.queries: list[str] = []  # to ask once the first page is here
        self.taken: set[str] = set()
        self.files: dict[str, Path] = {}
        self.lost: dict[str, str] = {}
        self.fresh: list[str] = []  # downloaded, not yet seen by the model

    def resume(self, seconds: float) -> None:
        with self.lock:
            self.fresh = list(self.files)
            self.taken -= self.lost.keys()
            self.lost.clear()
        super().resume(seconds)

    def start(self) -> None:
        """Wikimedia grants strangers ten requests a minute, so with little time they go one after another."""
        h, r = self.here, self.radius_m
        named = _phrases([self.about])[:1] if self.about else []
        if self.years and self.years[1] - self.years[0] <= 50:
            years = " OR ".join(map(str, range(self.years[0], self.years[1] + 1)))
            around = f"nearcoord:{max(10, r):.0f}m,{h.lat},{h.lon}"
            self.by_words([f"{which} ({years}) filetype:bitmap" for which in [*named, around]])
            self.last_page = True  # the nearest pictures are rarely old ones
        elif named:  # what was asked for by name comes first, its surroundings second
            self.by_name()
        else:
            self.next_page()
        if not self.years or self.years[1] >= 2010:
            self.begin("street pictures", lambda: self.towards(["panoramax"]), self.more_street)
        sources = FEW_REQUESTS if self.seconds else ALL
        sources = tuple(self.from_street_map if s is from_street_map else s for s in sources)
        self.begin("landmarks", lambda: landmarks(h.lat, h.lon, r, self.http, sources=sources), self.know)

    def from_street_map(self, *where) -> list[Place]:
        """The landmarks on the street map, out of which the place asked for gets the names people there use."""
        try:
            places = from_street_map(*where)
            if self.about and not self.along:
                with self.lock:
                    called = self.about.names[""]
                    for twin in (p for p in places if same(self.about, p)):
                        called += [n for n in twin.names.get("", []) if n not in called]
            return places
        finally:
            self.map_known.set()

    def by_name(self) -> None:
        """One request for all names; it waits a moment for the local ones, which the street map has."""

        def ask() -> list[View]:
            self.map_known.wait(3 if self.seconds else 30)
            with self.lock:
                # Not all 40 names an encyclopaedia has, only those people there or the asker use.
                called = self.about.model_copy(update={"names": {"": self.about.names[""]}})
                words = _phrases([called])[0]
            try:
                return commons.glance(self.http, self.here.lat, self.here.lon, self.radius_m, words)
            except AgentMapError as e:
                if "too-busy" in str(e):  # their search is, for these words: meanwhile what lies around
                    with self.lock:
                        if not self.pages:
                            self.next_page()
                raise

        def done(views: object) -> None:
            self.take(views)
            if not self.pages:
                self.next_page()

        self.begin(f"commons: pictures named {self.about.name!r}", ask, done)

    def next_page(self) -> None:
        page, self.pages = self.pages, self.pages + 1

        def done(views: object) -> None:
            self.last_page = len(views) < 40 or self.pages >= 10  # some of the 50 may be no pictures
            self.take(views)
            queries, self.queries = self.queries, []
            self.by_words(queries)

        name = f"commons: pictures by location, page {page + 1}"
        self.begin(
            name,
            lambda: commons.glance(self.http, self.here.lat, self.here.lon, self.radius_m, page=page),
            done,
        )

    def by_words(self, queries: list[str], then: Callable[[], None] = lambda: None) -> None:
        for words in queries:

            def done(views: object) -> None:
                self.take(views)
                then()

            self.begin(
                f"commons: {words if len(words) < 80 else words[:77] + '...'}",
                lambda words=words: commons.glance(
                    self.http, self.here.lat, self.here.lon, self.radius_m, words
                ),
                done,
            )

    def know(self, answer: object) -> None:
        """The landmarks are known: ask for pictures of them, and in archives that know names only."""
        places, silent = answer
        self.silent = silent
        self.places = merge([*self.places, *places])
        best = sorted(self.places, key=lambda p: (p.commons_category is None, -p.notability, p.distance_m))[
            :12
        ]
        self.context = list(dict.fromkeys([*self.context, *(a for p in best for a in p.within)]))
        queries = _phrases([p for p in best if not self.about or p.id != self.about.id])
        if not self.seconds:
            self.by_words(queries)
        elif not self.about and self.pages == 1 and any("by location" in p for p in self.pending):
            self.queries = queries[:1]
        elif not self.about:
            self.by_words(queries[:1])
        if not self.seconds:
            for p in best:
                if p.commons_category:
                    self.by_words([f'deepcat:"{p.commons_category}"'])
        names = [n for p in ([self.about] if self.about else best[:6]) for n in p.all_names()[:2]]
        if not names:
            return
        h = self.here
        query = Query(
            names=names, context=self.context[:2], lat=h.lat, lon=h.lon, radius_m=self.radius_m, limit=60
        )
        http = self.http.hurried(30)
        self.begin(
            "internet archive",
            lambda: internet_archive.search(http, query, media="photo", each=self.take),
            self.take,
        )
        slow = Http(60, self.http._given)  # one search of theirs takes 16 to 20 s
        self.begin("library of congress", lambda: loc.search(slow, query), self.take)
        if not self.seconds:  # a stranger gets 200 answers a day
            self.begin("openverse", lambda: openverse.search(http, query), self.take)
        if 55 < h.lat < 69.5 and 10.5 < h.lon < 24.5:
            self.begin("k-samsok (Sweden)", lambda: ksamsok.search(http, query), self.take)

    def widen(self) -> None:
        """Too few so far: ask every source for landmarks and search for the best of them, once per search."""
        if self.wide or not self.seconds:
            return
        self.wide, h = True, self.here
        self.begin(
            "a wider search by more landmarks",
            lambda: landmarks(h.lat, h.lon, self.radius_m, self.http, sources=ALL),
            self.know_more,
        )

    def know_more(self, answer: object) -> None:
        places, self.silent = answer
        self.places = merge([*self.places, *places])
        around = [p for p in self.places if not self.about or p.id != self.about.id]
        best = sorted(around, key=lambda p: (p.commons_category is None, -p.notability, p.distance_m))[:6]
        filed = [f'deepcat:"{p.commons_category}"' for p in best if p.commons_category]
        asked = {name.removeprefix("commons: ") for name in self.jobs}
        self.by_words([q for q in [*filed[:3], *_phrases(best)[:3]] if q not in asked])  # we get 10 a minute
        names = [n for p in best for n in p.all_names()[:2]]
        if names and not self.about:
            h, within = self.here, list(dict.fromkeys(a for p in best for a in p.within))
            query = Query(
                names=names, context=within[:2], lat=h.lat, lon=h.lon, radius_m=self.radius_m, limit=60
            )
            self.begin(
                "internet archive: more landmarks",
                lambda: internet_archive.search(self.http.hurried(30), query, media="photo", each=self.take),
                self.take,
            )

    def more_street(self, views: object) -> None:
        """The first ones are small, so that there is something to see in seconds; better ones follow."""
        if views:
            self.begin(
                "the same street pictures in full size", lambda: self.towards(["panoramax"], True), list
            )
        else:
            self.begin("more street pictures", lambda: self.towards(["kartaview"], True), list)
        if not views or not self.about or self.along:
            self.begin("street pictures of both sides", lambda: self.from_street(60), list)

    def towards(self, sources: list[str], fine: bool = False) -> list[View]:
        """The place from up to eight sides, out of what the street-level services have within 200 m."""
        from agentmap.street import api
        from agentmap.street.place import load
        from agentmap.street.shots import Shot, take
        from agentmap.street.sources.base import Area

        first, last = self.dates()
        client = api.net()
        with ThreadPoolExecutor(1) as pool:
            walls = pool.submit(load, client, Area(center=self.here, radius_m=200))
            found = api.index(self.here, 200, since=first, until=last, sources=sources, client=client)[0]
            walls = walls.result()
        if found.problem and not found.views:
            raise AgentMapError(found.problem)
        sides: dict[int, tuple[View, float]] = {}
        loose: list[tuple[View, float]] = []
        for v in sorted(found.views, key=lambda v: abs(distance(v.camera.position, self.here) - 90)):
            at, camera = v.camera.position, v.camera
            east = (self.here.lon - at.lon) * math.cos(math.radians(at.lat))
            heading = math.degrees(math.atan2(east, self.here.lat - at.lat)) % 360
            if camera.projection == Projection.PERSPECTIVE and camera.heading is not None:
                if abs((camera.heading - heading + 180) % 360 - 180) > 45:
                    continue  # it looks elsewhere
            if camera.heading is not None and int(heading // 45) not in sides:
                wall = walls.wall_ahead(walls.xy(at), heading)
                if not wall or wall[0] >= CLEAR_M:
                    sides[int(heading // 45)] = (v, heading)
            elif camera.heading is None and camera.projection == Projection.PERSPECTIVE:
                loose.append((v, heading))
        for i, pick in enumerate(loose[: 8 - len(sides)]):  # pictures that do not say where they look
            sides[100 + i] = pick
        chosen = {v.id: heading for v, heading in sides.values()}
        shots = []
        for source in api.all_sources(client):
            mine = [v for v, _ in sides.values() if v.provenance.source == source.name]
            for v in source.detail(mine) if mine else []:
                around = v.camera.projection == Projection.EQUIRECTANGULAR
                # A view 424 pixels wide needs only the small file of a panorama.
                size = {"width": 1600, "height": 1200} if fine else {"width": 424, "height": 318}
                aim = {"heading": round(chosen[v.id], 1), "pitch": 8.0, "hfov": 75.0} if around else {}
                name = f"{'' if fine else 'small_'}{len(shots)}"
                shots.append(
                    Shot(
                        v,
                        name,
                        **aim,
                        **size,
                        facts={
                            "spot": v.id,
                            "side": "towards the place"
                            if v.camera.heading is not None
                            else "direction unknown",
                        },
                    )
                )
        folder = f"towards_{self.here.lat:.5f}_{self.here.lon:.5f}"
        with self.large_one:
            views = []
            for i in range(0, len(shots), 2):  # it opens all it is given at once, 300 MB each
                views += take(client, self.ws, shots[i : i + 2], folder)[0]
        return self.at_hand(views)

    def dates(self) -> tuple[date | None, date | None]:
        first, last = self.years or (None, None)
        return first and date(first, 1, 1), last and date(min(last, 9998), 12, 31)

    def from_street(self, length_m: float) -> list[View]:
        """A few facades to both sides from the street-level services, which do not depend on Wikimedia."""
        from agentmap import street

        first, last = self.dates()
        with self.large_one:
            found = street.walk(
                self.here,
                length_m=length_m,
                every_m=20,
                since=first,
                until=last,
                ws=self.ws,
            )
        return self.at_hand(found.views)

    def at_hand(self, views: list[View]) -> list[View]:
        """Offer pictures that are already in the workspace; a finer one takes the place of its small version."""
        views = [v.model_copy(deep=True) for v in views]
        for v in views:
            taken = v.provenance.captured_at
            v.extra |= {"title": f"street view, {v.extra.get('side', 'ahead')}", "matched": "street"}
            v.extra["captured"] = taken.date().isoformat() if taken else ""
        for v in views:
            _measured(self.ws.path(v.path))
        with self.lock:
            for v in views:
                spot = v.extra.get("spot")
                for old in [o for o in self.offered.values() if spot and o.extra.get("spot") == spot]:
                    if (old.width or 0) < (v.width or 0):
                        del self.offered[old.id]
                        self.files.pop(old.id, None)
                        self.fresh = [f for f in self.fresh if f != old.id]
                self.offered[v.id] = v
                self.files[v.id] = self.ws.path(v.path)
                self.taken.add(v.id)
                self.fresh.append(v.id)
        return views

    def take(self, views: object) -> None:
        with self.lock:
            for v in views:
                self.offered.setdefault(v.id, v)

    def worth_waiting(
        self, good: list[View], shown: set[str], missing: bool, plenty: bool
    ) -> tuple[int | None, str]:
        """Seconds until the same call can bring something new, and what; None if that is not to be expected.

        Told once is enough: whoever comes back in vain is not sent round again, unless pictures already found wait
        for a pause that ends at a known time.
        """
        with self.lock:
            good = [v for v in good if not self.of_another(v)]  # nobody has to wait for the neighbours
            known = {v.id for v in good if v.id in shown}
            heard = {id for id in self.offered if id.startswith("commons:")}
            vain = self.known is not None and known <= self.known
            self.refusals = 0 if not missing else 1 if heard - self.heard else self.refusals + 1
            self.known, self.heard = known, heard
            late = {
                n for n in self.pending | self.failed.keys() if self.paused.get(n, 0) or n in self.pending
            }
        if plenty:
            return None, ""
        waits, expected = [], []
        rest = self.files_from - time.time() if self.lost else 0
        waiting = sum(v.id not in shown and (rest > 0 or v.id not in self.lost) for v in good)
        if waiting and (rest > 0 or not vain):
            waits.append(max(rest + 5, 15))
            expected.append(f"{waiting} pictures already found but not looked at")
        if (theirs := {n for n in late if n.startswith("commons")}) and self.refusals < 2:
            waits.append(self.rest(theirs))
            expected.append("what Wikimedia Commons still has")
        if (others := {n for n in late if not n.startswith("commons")}) and not vain:
            waits.append(self.rest(others))
            expected.append(f"answers of {', '.join(sorted(others))}")
        return (round(max(waits)), "; ".join(expected)) if waits else (None, "")

    def rest(self, names: set[str]) -> float:
        """Seconds until none of these wants a pause any more."""
        return max([15, *(self.paused.get(n, 0) - time.monotonic() + 5 for n in names)])

    # candidates

    def sort_out(self) -> tuple[list[View], Counter[str]]:
        """The offered pictures worth a look, most promising first, and why the others are not."""
        with self.lock:
            offered, places = list(self.offered.values()), list(self.places)
        around, good, out = {fold(c) for c in self.context}, [], Counter()
        filed = {
            p.id: {v.id for v in offered if p.commons_category in v.extra.get("categories", [])}
            for p in places
            if p.commons_category
        }
        for v in offered:
            v.extra["shows"] = shows(v, places, filed)
            why = _unfit(v, self.here, self.radius_m, self.years, around)
            if why:
                out[why] += 1
            else:
                good.append(v)
        good = _in_turn(sorted(good, key=lambda v: -_promise(v, self.about, self.wanted)))
        # What was asked for before its neighbours; those are only good when there is time for them.
        return sorted(good, key=self.of_another), out

    def of_another(self, v: View) -> bool:
        return bool(self.about) and not self.along and _beside(v, self.about)

    def candidate(self) -> View | None:
        with self.lock:
            left = [v for v in self.sort_out()[0] if v.id not in self.taken]
            idle = not any(p.startswith("commons") for p in self.pending)
            stuck = any(f.startswith("commons") for f in self.failed)
            if len(left) < 15 and idle and not self.last_page and not stuck:
                self.next_page()
            if not left:
                return None
            self.taken.add(left[0].id)
            return left[0]

    def covered(self, v: View, sink: Path) -> Path:
        """The picture with faces and number plates covered. The untouched download is not kept."""
        from . import blur

        kept, note = sink.with_name(sink.name + "_covered.jpg"), sink.with_name(sink.name + "_covered.json")
        if not (kept.exists() and note.exists()):
            seen = year(v)
            self.files_http.download(v.remote_url, sink, limit=40_000_000)
            if seen and seen < NOBODY_ALIVE:
                v.extra["privacy"] = f"not covered: taken in {seen}"
                return sink
            try:
                done = blur.blur_file(sink, kept, width=WIDE_ENOUGH)
                said = {"faces_covered": done.faces, "plates_covered": done.plates, "by": done.version}
            except AgentMapError as e:
                self.uncovered = str(e)
                v.extra["privacy"] = "faces and number plates not looked for"
                return sink
            note.write_text(json.dumps(said))
            sink.unlink(missing_ok=True)
        v.extra["privacy"] = json.loads(note.read_text())
        return kept

    def fetch(self, until: float) -> None:
        folder = cache_dir() / "pictures"
        while self.left() > until or (self.left() > -120 and len(self.taken) < self.ahead):
            over = not self.pending  # looked up first: what arrives in between is then still seen
            v = self.candidate() if len(self.taken) < self.most else None
            if v is None and len(self.taken) >= self.most:
                return
            if v is None:
                if over:
                    return
                time.sleep(0.05)
                continue
            sink = folder / v.provenance.source / re.sub(r"\W+", "_", v.id)
            try:
                if self.cover:
                    sink = self.covered(v, sink)
                else:
                    self.files_http.download(v.remote_url, sink, limit=40_000_000)
                if _cut_off(sink):
                    sink.unlink(missing_ok=True)
                    raise AgentMapError("the archive sent only the upper part of the picture")
                _measured(sink)
                with Image.open(sink) as im:
                    turned = im.getexif().get(274, 1) >= 5
                    v.width, v.height = im.size[::-1] if turned else im.size
            except (AgentMapError, OSError) as e:
                self.files_from = max(self.files_from, getattr(e, "again_at", None) or 0)
                self.lost[v.id] = str(e) if isinstance(e, AgentMapError) else "not a readable picture"
                continue
            with self.lock:
                self.files[v.id] = sink
                self.fresh.append(v.id)


def _cut_off(path: Path) -> bool:
    """Whether the lower end is the flat grey that decoders fill in where the data of a JPEG stops."""
    with Image.open(path) as im:
        im.draft("RGB", (400, 400))
        rows = np.asarray(im.convert("RGB"))
    end = rows[-max(4, len(rows) // 20) :].astype(int)
    return bool((abs(end - 128) <= 2).all())


@lru_cache(maxsize=4096)
def _measured(path: Path) -> tuple[float, str]:
    """Sharpness and fingerprint. Called as each picture arrives, so that the answer need not wait for them."""
    return quality.assess(path).sharpness, quality.fingerprint(path)


def _unfit(
    v: View, here: LatLon, radius_m: float, years: tuple[int, int] | None, around: set[str]
) -> str | None:
    away = distance(v.camera.position, here) if v.camera.position else None
    if v.extra.get("media") == "video":
        return "video"
    if not v.remote_url:
        return "no file offered, only a page"
    if not v.extra["shows"] and not v.camera.position:
        return "found by a word in its text, but names no landmark here"
    if not licenses.is_open(v.provenance.license):
        return "licence does not clearly allow adaptation"
    if _namesake(v, around):
        return "may show a namesake elsewhere"
    if away is not None and away > radius_m + 2000:
        return "taken more than 2 km outside the area"
    if years:
        when = year(v)
        if when is None or not years[0] <= when <= years[1]:
            return "date unknown" if when is None else "outside the years asked for"
    return None


def _beside(v: View, about: Place) -> bool:
    """Whether nothing says that it shows the place asked for."""
    if v.extra.get("matched") == "street":
        return v.extra.get("side") != "towards the place"
    return str(v.extra.get("role")).endswith("seen from it") or not any(
        s["place"] == about.id for s in v.extra["shows"]
    )


def _promise(view: View, about: Place | None, wanted: Iterable[str] = ()) -> float:
    """How much a picture nobody has looked at yet is likely to help, from its words and size."""
    text = fold(" ".join([view.extra.get("title", ""), *view.extra.get("categories", [])]))
    side = max(view.extra.get("original_size") or [view.width or 0, view.height or 0])
    asked = about is not None and any(s["place"] == about.id for s in view.extra["shows"])
    words = 0.3 * bool(_LIKELY.search(text)) - 0.6 * bool(_UNLIKELY.search(text))
    if wanted:  # asked for in words: a text that has them comes first, whatever kind of picture it is
        said = f"{text} {fold(str(view.extra.get('description') or ''))}"
        words = max(words, 0) + 0.6 * sum(w in said for w in wanted) / len(list(wanted))
    if asked and re.search(_SEEN_FROM, text):  # from a tower or across the water: likely the whole of it
        words += 0.3
    return words + 0.3 * min(1, side / 2000) + 0.5 * asked * (role(view, about, [])[1] if asked else 1)


def _look(search: _Search, looking_for: str | None, until: float, progress) -> tuple[dict, dict, str | None]:
    """Show pictures to the model as they arrive: vectors by id, notes for the caller, and why it could not."""
    vectors: dict[str, np.ndarray] = {}
    ready, notes = threading.Event(), {}

    def prepare() -> None:
        try:
            look.embed([Image.new("RGB", (224, 224))])
            ready.set()
            if looking_for:
                notes["wanted"] = look.encode([looking_for], search.large_one)[0]
        except AgentMapError as e:
            notes["failure"] = str(e)

    if look.available():
        threading.Thread(target=prepare, daemon=True).start()
    else:
        notes["failure"] = "that needs the extra agentmap[finds]"
    if search.cover:
        from . import blur

        threading.Thread(target=blur.prepare, daemon=True).start()
    workers = [threading.Thread(target=search.fetch, args=(until + 1.5,), daemon=True) for _ in range(2)]
    for w in workers:
        w.start()
    said = 0.0

    def time_is_up() -> bool:
        # An empty answer helps nobody: with something still on its way, it may take a few seconds more.
        empty = not search.files and (search.pending or len(search.taken) > len(search.lost))
        return search.left() <= until - (MORE_IF_EMPTY_S if empty else 0)

    def nothing_in_time() -> bool:
        """All that is still to come has asked for a pause that ends after this answer."""
        with search.lock:
            idle = not search.fresh and len(search.files) + len(search.lost) >= len(search.taken)
            if not idle or not search.all_paused():
                return False
            waiting = len(search.taken) < search.most and search.left() > until
            return not waiting or all(v.id in search.taken for v in search.sort_out()[0])

    while not time_is_up() and not nothing_in_time():
        busy = any(w.is_alive() for w in workers)
        batch = []
        if ready.is_set():
            with search.lock:
                batch, search.fresh = search.fresh[:3], search.fresh[3:]
        for id in batch:
            note = cache_dir() / "pictures" / "seen" / f"{re.sub(r'[^A-Za-z0-9]+', '_', id)[-150:]}.npy"
            note.parent.mkdir(parents=True, exist_ok=True)
            if not note.exists():
                np.save(note, look.embed([search.files[id]])[0])
            vectors[id] = np.load(note)
        if not batch:
            wait = not ready.is_set() and "failure" not in notes and search.files
            waiting = looking_for and "wanted" not in notes and "failure" not in notes
            if not busy and not wait and not waiting:
                break
            time.sleep(0.05)
        if time.monotonic() - said > 1:
            said = time.monotonic()
            slow = ", ".join(sorted(search.pending)) or "pictures"
            progress(len(search.files), None, f"{len(search.files)} looked at; waiting for {slow}"[:200])
    return (
        vectors,
        notes,
        notes.get("failure") or (None if ready.is_set() else "the model is still being fetched"),
    )


MORE_IF_EMPTY_S = 7
PLENTY = 30  # pictures that show the place: with these nobody has to wait for more
WIDE_ENOUGH = 4096  # pixels; scans of 20,000 are opened at a quarter
CLEAR_M = 8  # a street picture with a wall closer than this in front of it shows stones, not a building
NOBODY_ALIVE = 1920  # nobody recognisable in a picture from before this year needs hiding

_going: dict[tuple, _Search] = {}
_going_lock = threading.Lock()


def find_pictures(
    ws: Workspace,
    lat: float,
    lon: float,
    radius_m: float = 500,
    *,
    name: str | None = None,
    names: Iterable[str] = (),
    along: bool = False,
    context: list[str] | None = None,
    looking_for: str | None = None,
    shots: Iterable[str] | None = None,
    years: tuple[int, int] | None = None,
    limit: int = 48,
    seconds: float | None = 15,
    cover: bool = True,
    only_new: bool = False,
    http: Http | None = None,
    progress: Callable[[float, float | None, str], None] = lambda *a: None,
) -> PictureSearch:
    """Search, look, deduplicate, rank; the best `limit` are stored as Views.

    After `seconds` it answers with the best so far and says what is missing. Everything fetched is kept, so
    the same call again goes on from there. Without a limit of time it asks every archive and looks at up to
    200 pictures, or four times `limit`, and ties pictures of the same thing together; that takes minutes.
    `name` is the landmark or street asked about: searched for by name and preferred, and
    what neither names it nor looks towards it goes last; `along` says that it is a street, `names` how else it is called. `context` adds city or
    region names that tell this place from its namesakes. `looking_for` ranks by a description in words.
    `cover` hides the faces and number plates that small detectors find; some are missed, and `extra.privacy` says
    what was done. With `only_new` the same call again leaves out what earlier answers held. Pictures from before 1920 stay as they are. `shots` keeps only these kinds of `look.SHOTS`.
    """
    here, gaps = LatLon(lat=lat, lon=lon), []
    about = name and Place(
        id=f"name:{name}",
        name=name,
        names={"": [name, *list(names)[:1]], "also": list(names)[1:]},
        position=here,
        distance_m=0,
    )
    http = http or Http(patience=5 if seconds else 120)
    key = (cover, along, str(ws.root), round(lat, 5), round(lon, 5), radius_m, name, years)
    with _going_lock:
        for k in [k for k, old in _going.items() if old.left() < -600]:
            del _going[k]
        search = _going.get(key) if seconds else None
        if search:
            search.resume(seconds)
        else:
            search = _Search(
                http,
                here,
                radius_m,
                seconds,
                ws=ws,
                cover=cover,
                about=about or None,
                along=along,
                context=context or [],
                years=years,
                limit=limit,
            )
            search.start()
            if seconds:
                _going[key] = search
    search.wanted = {w for w in fold(looking_for or "").split() if len(w) > 3}
    vectors, notes, blind = _look(search, looking_for, 0.17 * seconds if seconds else 0, progress)
    commons_done = not any(n.startswith("commons") for n in [*search.pending, *search.failed])
    if commons_done and "landmarks" not in search.pending and len(search.sort_out()[0]) < limit:
        search.widen()
    with search.lock:
        pending, files = sorted(search.pending), dict(search.files)
        failed = dict(search.failed)
    good, out = search.sort_out()
    views = [v.model_copy(deep=True) for v in good if v.id in files and (blind or v.id in vectors)]
    if not vectors:
        views = [v.model_copy(deep=True) for v in good if v.id in files]

    kinds = list(look.SHOTS)
    known = np.array([vectors[v.id] for v in views]) if vectors and views else None
    if known is not None:
        shares = look.classify(known)
        for v, share in zip(views, shares, strict=True):
            v.extra["shot"] = kinds[int(share.argmax())]
            v.extra["shot_share"] = round(float(share.max()), 2)
        worth = shares @ np.array([_WORTH[k] for k in kinds])
    else:
        worth = np.full(len(views), 0.5)
        if views:
            why = f"what the pictures show was not looked at: {blind or 'time was up'}"
            if shots:
                why += "; so `shots` chose nothing yet and all kinds are here"
            gaps.append(Gap(what="picture contents", why=why, where=here))
    useful = worth  # by its kind alone: what fits a description badly is still a picture of the place
    outward = False  # asked for the view from the place, not of it
    if looking_for and views:
        if known is not None and "wanted" in notes:
            fit = known @ notes["wanted"]
            for v, f in zip(views, fit, strict=True):
                v.extra["fits_description"] = round(float(f), 3)
            spread = (fit - fit.min()) / (np.ptp(fit) or 1)
            worth = 0.15 * worth + spread**2
            # What kind of picture the words mean, if they say so clearly; a plan, a close-up or a room is not what
            # is wanted unless they ask for it.
            wanted = look.classify(notes["wanted"][None])[0]
            sure = 0.5 * max(0, float(wanted.max()) - 0.6) / 0.4
            worth *= 1 - sure + sure * np.minimum(1, shares @ wanted / wanted.max())
            parts = [k in _PARTS and w < 0.6 for k, w in zip(kinds, wanted, strict=True)]
            worth *= 1 - 0.4 * shares @ np.array(parts, dtype=float)
            outward = wanted[kinds.index("aerial")] > 0.6 and bool(re.search(r"\b(from|over)\b", looking_for))
        else:
            why = "the model that reads descriptions is still being fetched (320 MB, once)"
            gaps.append(Gap(what=f"ranking by {looking_for!r}", why=why, where=here))

    scores = []
    for v, w in zip(views, worth, strict=True):
        counts = 1.0
        if about and not along and any(s["place"] == about.id for s in v.extra["shows"]):
            itself = next((p for p in search.places if p.id == about.id), about)
            v.extra["role"], counts = role(v, itself, search.places)
            words = fold(" ".join([str(v.extra.get("title") or ""), *v.extra.get("categories", [])]))
            if v.extra.get("shot") == "aerial" and not _FLOWN.search(words):
                # High above the roofs without having flown: from its tower, if it was taken there or says no more.
                stands = v.camera.position
                if stands and distance(stands, here) < 40:
                    v.extra["role"], counts = "seen from it", 0.35
                elif not stands and v.extra["role"] == "only mentioned" and not re.search(_SEEN_FROM, words):
                    v.extra["role"], counts = "perhaps seen from it", 0.5
            if outward:
                counts = 1.0
        v.extra["sharpness"] = _measured(files[v.id])[0]
        side = max(v.extra.get("original_size") or [v.width or 0, v.height or 0])
        sure = max((_CERTAINTY[s["certainty"]] for s in v.extra["shows"]), default=0.4)
        if v.extra.get("matched") == "street":
            sure = 0.75 if looking_for else 0.9  # its place and direction are known
        elif about and not any(s["place"] == about.id for s in v.extra["shows"]):
            sure *= 0.7
        scores.append(float(w) * (0.4 + 0.6 * min(1, side / 2400)) * sure * counts)
    keep = [
        i
        for i, v in enumerate(views)
        if (v.extra.get("shot") in set(shots) if shots and known is not None else useful[i] >= 0.3)
    ]
    out["shows no part of the place (objects, people, signs, animals)"] += len(views) - len(keep)
    keep.sort(key=lambda i: -scores[i])
    ranked = [views[i] for i in keep]
    chosen = known[keep] if known is not None else None
    repeats = _duplicates(ranked, files, chosen)
    out["duplicate"] += len(repeats)
    for v in ranked:
        same = [r for r, original in repeats.items() if original == v.id]
        if same:
            v.extra["duplicates"] = same
    rows = [n for n, i in enumerate(keep) if views[i].id not in repeats]
    groups = [next((s["place"] for s in ranked[n].extra["shows"]), "") for n in rows]
    order = _order(
        [scores[keep[n]] for n in rows],
        chosen[rows] if chosen is not None else None,
        groups,
        0.2 if looking_for else 0.6,
    )
    best = [ranked[rows[k]] for k in order]
    if about and not along and not outward:
        best.sort(key=lambda v: _beside(v, about))

    before: set[str] = set()
    if only_new and seconds:
        with search.lock:
            before = set(search.given.get(asked := (looking_for, tuple(shots or ()), limit), ()))
            pictures = [v for v in best if v.id not in before][:limit]
            search.given[asked] = before | {v.id for v in pictures}
    else:
        pictures = best[:limit]
    own = [v for v in pictures if v.extra.get("matched") != "street"]
    for v in own:
        v.path = f"files/finds/pictures/{_name(v)}{_suffix(files[v.id])}"
        target = ws.path(v.path)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(files[v.id], target)
    if not seconds and match.available():
        progress(0, None, "matching pictures that show the same thing")
        place = {v.id: vectors[v.id] for v in pictures if v.id in vectors}
        _tie(
            ws, pictures, np.array(list(place.values())) if pictures and len(place) == len(pictures) else None
        )
    ws.put("views", *own)  # those of the street services are stored by them

    missing = [n for n in [*failed, *pending] if n.startswith("commons")]
    plenty = sum(not about or along or not _beside(v, about) for v in best) >= min(PLENTY, limit)
    wait, expected = (
        search.worth_waiting(good, {v.id for v in views}, bool(missing), plenty) if seconds else (None, "")
    )
    again = "; the same call again goes on from here" if wait else ""
    with search.lock:
        rides = among(search.offered.values(), here)
    for ride in rides[:2]:
        here_too = sum(v.extra.get("ride") == ride.id for v in pictures)
        gaps.insert(
            0, Gap(what="a ride along the street", why=f"{ride}; in this answer: {here_too}", where=here)
        )
    if missing and seconds:
        said = next((failed[n] for n in missing if n in failed), f"no answer within {seconds:.0f} s")
        paused = re.search(r"429|pause|waiting for", said)
        some = any(v.id.startswith("commons:") for v in views)
        if search.refusals < 2:
            done = "only part of it so far" if some else "nothing from there yet"
            why = f"{done}: {'it asks us to wait' if paused else said}"
        else:
            why = f"it gives nothing {'more ' if some else ''}for now; this answer is complete without it"
        # Most pictures come from there, so this stands first and once; with plenty at hand it is a side note.
        gap = Gap(what="Wikimedia Commons is still missing", why=why, where=here, tried=missing)
        gaps.insert(len(gaps) if plenty else 0, gap)
        failed = {n: why for n, why in failed.items() if n not in missing}
        pending = [n for n in pending if n not in missing]
    if wait:
        gaps.insert(0, Gap(what="more with the same call", why=f"in {wait} s: {expected}", where=here))
    if before:
        why = f"{len(before)} pictures were in earlier answers and are not repeated"
        gaps.insert(0, Gap(what="only what is new" if pictures else "nothing new", why=why, where=here))
    for what, why in failed.items():
        gaps.append(
            Gap(what=what, why=f"not searched yet, so more may exist: {why}{again}", where=here, tried=[what])
        )
    for s in search.silent:
        gaps.append(Gap(what="landmarks", why=s, where=here, tried=[s.split(":")[0]]))
    pending = [p for p in pending if p not in failed]
    if pending:
        why = f"no answer within {seconds:.0f} s, so more may exist{again}"
        gaps.append(Gap(what=", ".join(pending), why=why, where=here))
    lost = list(search.lost.values())
    unseen = [_unfetched(v, here) for v in good if v.id not in files]
    unseen.sort(key=lambda u: (u.distance_m is None, u.distance_m or 0))
    placed = sum(u.distance_m is not None for u in unseen)
    inside = sum(u.distance_m is not None and u.distance_m <= radius_m for u in unseen)
    where_they_are = (
        f"; of all {len(unseen)} not fetched, {inside or 'none'} {'has' if inside < 2 else 'have'} a position within "
        f"{radius_m:.0f} m and {len(unseen) - placed} state no position; see `not_fetched`"
        if unseen
        else ""
    )
    if lost:
        why = f"{len(lost)} could not be fetched: {Counter(lost).most_common(1)[0][0]}{again}{where_they_are}"
        gaps.append(Gap(what="pictures found but not looked at", why=why, where=here))
    waiting = len(good) - len(views) - len(lost)
    if waiting > 0:
        gaps.append(
            Gap(
                what=f"{waiting} more pictures",
                why=f"found but not looked at yet{again}{'' if lost else where_they_are}",
                where=here,
            )
        )
    if search.uncovered and own:
        gaps.append(Gap(what="covering faces and number plates", why=search.uncovered, where=here))
    if not search.offered and not failed and not pending and not missing:
        asked = sorted({name.split(":")[0] for name in search.jobs} - {"landmarks"})
        why = f"asked {', '.join(asked)}: nothing found"
        gaps.append(Gap(what="pictures", why=why, where=here, tried=asked))
    return PictureSearch(
        again_in_s=wait,
        found=len(search.offered),
        kept=len(best),
        left_out={k: n for k, n in out.items() if n},
        places=search.places,
        pictures=pictures,
        gaps=gaps,
        not_fetched=unseen[:40],
    )


def _unfetched(v: View, here: LatLon) -> Unfetched:
    at, taken = v.camera.position, v.provenance.captured_at
    if not at and (shown := v.extra.get("subject_position")):
        at = LatLon(lat=shown[0], lon=shown[1])
    return Unfetched(
        id=v.id,
        title=str(v.extra.get("title") or "")[:120],
        distance_m=round(distance(at, here)) if at else None,
        captured=str(v.extra.get("captured") or (taken.date() if taken else "")) or None,
        license=v.provenance.license.id,
        page=v.provenance.url,
    )


def _suffix(path: Path) -> str:
    with Image.open(path) as im:
        return {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "TIFF": ".tif", "GIF": ".gif"}.get(
            im.format, ".jpg"
        )


def _series(view: View) -> str:
    """What a picture shares with the others its author numbered: 'Church - 001' and 'Church - 002' are one."""
    title = re.sub(r"\.\w{3,4}$", "", str(view.extra.get("title") or ""))
    return f"{view.extra.get('author')} {fold(re.sub(r'[0-9]+', '', title))}"


def _in_turn(views: list[View]) -> list[View]:
    """One picture of each landmark after another, and within it one of each series, so that neither a large
    collection nor an eager photographer crowds out the rest."""

    def deal(piles: Iterable[list[View]]) -> list[View]:
        return [v for row in zip_longest(*piles) for v in row if v]

    groups: dict[str, dict[str, list[View]]] = {}
    for v in views:
        top = next(iter(v.extra["shows"]), {"place": "", "certainty": "nearby"})
        groups.setdefault(top["place"] + top["certainty"], {}).setdefault(_series(v), []).append(v)
    return deal([deal(series.values()) for series in groups.values()])


def _tie(ws: Workspace, views: list[View], vectors: np.ndarray | None) -> None:
    """Note which pictures show the same thing, and pass a landmark's name on to pictures that had none."""
    ties = match.links([ws.path(v.path) for v in views], vectors)
    for i, j in ties:
        for a, b in ((i, j), (j, i)):
            views[a].extra.setdefault("same_subject", []).append(views[b].id)
    known = {}
    for i, v in enumerate(views):
        if sure := next((s for s in v.extra["shows"] if s["certainty"] in ("stated", "named")), None):
            known[i] = (sure["place"], sure["name"])
    for i, ((place, name), votes) in match.spread_labels(len(views), ties, known).items():
        why = f"the same details as in {votes} picture{'s' * (votes > 1)} of it"
        views[i].extra["shows"].insert(
            0, {"place": place, "name": name, "certainty": "matched", "because": why}
        )


def _name(view: View) -> str:
    title = re.sub(r"\.\w{3,4}$", "", str(view.extra.get("title") or ""))
    words = re.sub(r"[\W_]+", "-", title).strip("-").lower()[:60].strip("-")
    return f"{words or 'picture'}_{re.sub(r'[^A-Za-z0-9]+', '-', view.id)}"
