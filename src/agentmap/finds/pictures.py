"""The best open pictures of a place: gathered from archives, looked at, deduplicated and ranked."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from agentmap.core import AgentMapError, Gap, LatLon, View, Workspace, distance
from agentmap.core.http import cache_dir

from . import licenses, look, match, quality
from .http import Http
from .places import FEW_REQUESTS, Place, fold, landmarks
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
_CERTAINTY = {"stated": 1.0, "named": 0.9, "matched": 0.8, "nearby": 0.6}


class PictureSearch(BaseModel):
    """`pictures` come best first, chosen so that the first ones differ from each other."""

    found: int = Field(description="Distinct pictures the archives offered")
    kept: int = Field(description="Of those, how many passed licence, date and content")
    left_out: dict[str, int] = Field(default_factory=dict, description="Why the others were not kept")
    places: list[Place] = Field(default_factory=list)
    pictures: list[View] = Field(default_factory=list)
    gaps: list[Gap] = Field(default_factory=list)


def _ask(jobs: dict[str, Callable[[], object]], gaps: list[Gap], where: LatLon) -> dict[str, object]:
    """Run lookups side by side; one that fails becomes a gap and never an empty answer."""

    def run(job):
        try:
            return job(), None
        except AgentMapError as e:
            return None, str(e)

    with ThreadPoolExecutor(8) as pool:
        answers = dict(zip(jobs, pool.map(run, jobs.values()), strict=True))
    for name, (_, failure) in answers.items():
        if failure:
            gaps.append(Gap(what=name, why=failure, where=where, tried=[name.split(":")[0]]))
    return {name: answer for name, (answer, failure) in answers.items() if not failure}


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


def year(view: View) -> int | None:
    """The year a picture was taken, also when the archive only gives something like 'circa 1937'."""
    if view.provenance.captured_at:
        return view.provenance.captured_at.year
    m = re.search(r"\b(1[89]\d\d|20\d\d)\b", str(view.extra.get("captured") or ""))
    return int(m.group(1)) if m else None


def _duplicates(views: list[View], small: dict[str, Path], vectors: np.ndarray | None) -> dict[str, str]:
    """Maps a repeated picture to the one it repeats. `views` come best first, so the best one stays."""
    prints = [quality.fingerprint(small[v.id]) for v in views]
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


def _order(scores: list[float], vectors: np.ndarray | None, groups: list[str]) -> list[int]:
    """Best first, but each pick is worth less the more it resembles, or shares a place with, earlier ones."""
    left, picked, seen = set(range(len(scores))), [], Counter()
    closest = np.zeros(len(scores))
    while left:
        i = max(left, key=lambda k: scores[k] * (1 - 0.6 * closest[k]) * 0.85 ** seen[groups[k]])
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


def gather(
    http: Http,
    here: LatLon,
    radius_m: float,
    places: list[Place],
    context: list[str],
    gaps: list[Gap],
    progress=lambda *a: None,
) -> tuple[list[View], dict[str, set[str]]]:
    """Everything the archives offer, and which pictures they file under which place."""
    jobs: dict[str, Callable[[], object]] = {
        "commons: pictures by location": lambda: commons.near(http, here.lat, here.lon, radius_m)
    }
    for p in places:
        if p.commons_category:
            jobs[f"commons: category {p.commons_category}"] = lambda p=p: commons.category(
                http, p.commons_category
            )
    for n, words in enumerate(_phrases(places), 1):
        jobs[f"commons: names in text, part {n}"] = lambda words=words: commons.text(http, words, 100)
    # Other archives know nothing of position, so only landmarks with a distinctive name are worth asking for.
    names = [n for p in places[:6] for n in p.all_names()[:2]]
    query = Query(names=names, context=context[:2], lat=here.lat, lon=here.lon, radius_m=radius_m, limit=60)
    others = http.hurried(30)
    if names:
        jobs["internet archive"] = lambda: internet_archive.search(others, query, media="photo")
        jobs["library of congress"] = lambda: loc.search(others, query)
        jobs["openverse"] = lambda: openverse.search(others, query)
    if 55 < here.lat < 69.5 and 10.5 < here.lon < 24.5:
        jobs["k-samsok (Sweden)"] = lambda: ksamsok.search(others, query)
    answers = _ask(jobs, gaps, here)
    elsewhere = [v for found in answers.values() for v in found if isinstance(v, View)]
    answers = {name: found for name, found in answers.items() if not any(isinstance(v, View) for v in found)}
    matched: dict[int, str] = {}
    filed: dict[str, set[str]] = {}
    for p in places:
        ids = answers.get(f"commons: category {p.commons_category}") or []
        filed[p.id] = {f"commons:{i}" for i in ids}
        matched |= dict.fromkeys(ids, "category")
    for name, ids in answers.items():
        for i in ids:
            matched.setdefault(i, "near" if name.endswith("by location") else "text")
    views: list[View] = []
    ids = list(matched)
    for i in range(0, len(ids), 50):
        try:
            views += commons.details(http, {id: matched[id] for id in ids[i : i + 50]})
        except AgentMapError as e:
            why = f"{len(ids) - i} of {len(ids)} pictures found were not looked up: {e}"
            gaps.append(Gap(what="commons: details", why=why, where=here, tried=["commons"]))
            break
        progress(0.1 + 0.2 * i / len(ids), 1, f"details of {len(ids)} pictures")
    return views + elsewhere, filed


def glance(
    http: Http, here: LatLon, radius_m: float, names: list[str] | None, gaps: list[Gap]
) -> tuple[list[Place], list[View], dict[str, set[str]]]:
    """The nearest pictures and the best for the landmarks' names, in as few requests as possible."""

    def known() -> list[Place]:
        return landmarks(here.lat, here.lon, radius_m, http.hurried(8), sources=FEW_REQUESTS)[0]

    jobs: dict[str, Callable[[], object]] = {
        f"commons: pictures by location, page {n + 1}": lambda n=n: commons.glance(
            http, here.lat, here.lon, radius_m, page=n
        )
        for n in range(2)
    }
    answers = _ask(jobs | {"landmarks": known}, gaps, here)
    places: list[Place] = _wanted(answers.get("landmarks") or [], names, here)
    views = {v.id: v for name in jobs for v in answers.get(name) or []}
    if words := _phrases(_asked(places)[:8]):
        named = "commons: names in text"
        job = {named: lambda: commons.glance(http, here.lat, here.lon, radius_m, words[0])}
        for v in _ask(job, gaps, here).get(named) or []:
            views.setdefault(v.id, v)
    filed = {
        p.id: {v.id for v in views.values() if p.commons_category in v.extra.get("categories", [])}
        for p in places
        if p.commons_category
    }
    return places, list(views.values()), filed


def _wanted(places: list[Place], names: list[str] | None, here: LatLon) -> list[Place]:
    """The landmarks with one of these names, or the names themselves when no landmark has them."""
    if not names:
        return places
    wanted = {fold(n) for n in names}
    known = [p for p in places if any(w in fold(n) for w in wanted for n in p.all_names())]
    return known or [
        Place(id=f"name:{names[0]}", name=names[0], names={"": names}, position=here, distance_m=0)
    ]


def _asked(places: list[Place]) -> list[Place]:
    """The best known, the nearest, and whatever has a category of its own."""
    return sorted(places, key=lambda p: (p.commons_category is None, -p.notability, p.distance_m))[:12]


def _namesake(view: View, context: set[str]) -> bool:
    """Found by name alone, with nothing in its text that ties it to this city. There are many Clock Towers."""
    if not context or view.camera.position or view.extra.get("matched") != "text":
        return False
    extra = view.extra
    words = " ".join([extra.get("title", ""), extra.get("description") or "", *extra.get("categories", [])])
    text = f" {fold(words)} "
    return not any(f" {c} " in text for c in context)


def find_pictures(
    ws: Workspace,
    lat: float,
    lon: float,
    radius_m: float = 500,
    *,
    names: list[str] | None = None,
    context: list[str] | None = None,
    looking_for: str | None = None,
    shots: Iterable[str] | None = None,
    years: tuple[int, int] | None = None,
    limit: int = 48,
    quick: bool = False,
    http: Http | None = None,
    progress: Callable[[float, float, str], None] = lambda *a: None,
) -> PictureSearch:
    """Search, look, deduplicate, rank; the best `limit` are downloaded and stored as Views.

    `names` limits the search to landmarks with one of these names, or searches for the names themselves when
    no landmark has them. `context` adds city or region names that tell this place from its namesakes.
    `looking_for` ranks by a description in words. `shots` keeps only these kinds of `look.SHOTS`.
    `quick` asks Commons alone, for at most 150 pictures, and looks at twice `limit`.
    """
    http = http or Http(patience=120)
    here, gaps = LatLon(lat=lat, lon=lon), []
    progress(0, 1, "landmarks")
    if quick:
        places, offered, filed = glance(http.hurried(75), here, radius_m, names, gaps)
        cities = [*(context or []), *(a for p in _asked(places) for a in p.within)]
    else:
        places, silent = landmarks(lat, lon, radius_m, http)
        gaps += [Gap(what="landmarks", why=s, where=here, tried=[s.split(":")[0]]) for s in silent]
        places = _wanted(places, names, here)
        asked = _asked(places)
        progress(0.1, 1, f"archives, for {len(asked)} landmarks")
        cities = list(dict.fromkeys([*(context or []), *(a for p in asked for a in p.within)]))
        offered, filed = gather(http, here, radius_m, asked, cities, gaps, progress)
    around = {fold(c) for c in cities}
    if quick and years:
        why = f"a brief search checked the dates of only {len(offered)} pictures; a thorough one checks more"
        gaps.append(Gap(what="pictures from the years asked for", why=why, where=here))

    out: Counter[str] = Counter()
    views: list[View] = []
    for v in offered:
        v.extra["shows"] = shows(v, places, filed)
        away = distance(v.camera.position, here) if v.camera.position else None
        when = year(v)
        if v.extra.get("media") == "video":
            out["video"] += 1
        elif not v.remote_url:
            out["no file offered, only a page"] += 1
        elif not v.extra["shows"] and not v.camera.position:
            out["found by a word in its text, but names no landmark here"] += 1
        elif not licenses.is_open(v.provenance.license):
            out["licence does not clearly allow adaptation"] += 1
        elif _namesake(v, around):
            out["may show a namesake elsewhere"] += 1
        elif away is not None and away > radius_m + 2000:
            out["taken more than 2 km outside the area"] += 1
        elif years and (when is None or not years[0] <= when <= years[1]):
            out["date unknown" if when is None else "outside the years asked for"] += 1
        else:
            views.append(v)

    on_record = {s["place"] for v in views for s in v.extra["shows"] if s["certainty"] != "nearby"}
    views = _in_turn(views)
    most = 2 * limit if quick else max(200, 4 * limit)
    if len(views) > most:
        out["not looked at, beyond the most promising"] += len(views) - most
        views = views[:most]
    small = _first_look(http, views, gaps, progress)
    views = [v for v in views if v.id in small]
    vectors = None
    if views and look.available():
        progress(0.7, 1, "looking at the pictures")
        vectors = look.embed([small[v.id] for v in views])
        shares = look.classify(vectors)
        kinds = list(look.SHOTS)
        for v, share in zip(views, shares, strict=True):
            v.extra["shot"] = kinds[int(share.argmax())]
            v.extra["shot_share"] = round(float(share.max()), 2)
        worth = shares @ np.array([_WORTH[k] for k in kinds])
    else:
        worth = np.full(len(views), 0.5)
        if views:
            why = "what the pictures show was not looked at; that needs the extra agentmap[finds]"
            gaps.append(Gap(what="picture contents", why=why, where=here))
    if looking_for and vectors is not None and views:
        fit = vectors @ look.encode([looking_for])[0]
        for v, f in zip(views, fit, strict=True):
            v.extra["fits_description"] = round(float(f), 3)
        spread = (fit - fit.min()) / (np.ptp(fit) or 1)
        worth = 0.15 * worth + spread**2

    scores = []
    for v, w in zip(views, worth, strict=True):
        v.extra["sharpness"] = quality.assess(small[v.id]).sharpness
        side = max(v.extra.get("original_size") or [v.width or 0, v.height or 0])
        sure = max((_CERTAINTY[s["certainty"]] for s in v.extra["shows"]), default=0.4)
        scores.append(float(w) * (0.4 + 0.6 * min(1, side / 2400)) * sure)
    keep = [
        i for i, v in enumerate(views) if (v.extra.get("shot") in set(shots) if shots else worth[i] >= 0.3)
    ]
    out["shows no part of the place (objects, people, signs, animals)"] += len(views) - len(keep)
    keep.sort(key=lambda i: -scores[i])
    ranked = [views[i] for i in keep]
    chosen = vectors[keep] if vectors is not None else None
    repeats = _duplicates(ranked, small, chosen)
    out["duplicate"] += len(repeats)
    for v in ranked:
        same = [r for r, original in repeats.items() if original == v.id]
        if same:
            v.extra["duplicates"] = same
    rows = [n for n, i in enumerate(keep) if views[i].id not in repeats]
    groups = [next((s["place"] for s in ranked[n].extra["shows"]), "") for n in rows]
    order = _order([scores[keep[n]] for n in rows], chosen[rows] if chosen is not None else None, groups)
    best = [ranked[rows[k]] for k in order]

    fetched = _fetch(ws, http, best[:limit], gaps, progress)
    if not quick and match.available():
        progress(0.95, 1, "matching pictures that show the same thing")
        place = {v.id: vectors[i] for i, v in enumerate(views)} if vectors is not None else {}
        _tie(ws, fetched, np.array([place[v.id] for v in fetched]) if place and fetched else None)
    ws.put("views", *fetched)
    covered = {s["place"] for v in best for s in v.extra["shows"] if s["certainty"] != "nearby"}
    for p in [] if quick else asked:
        if p.id not in covered:
            why = (
                "open pictures exist but none could be fetched or passed"
                if p.id in on_record
                else ("no open picture was found that is filed under it or names it")
            )
            gaps.append(Gap(what=f"pictures of {p.name}", why=why, where=p.position, tried=["commons"]))
    left_out = {k: n for k, n in out.items() if n}
    return PictureSearch(
        found=len(offered), kept=len(best), left_out=left_out, places=places, pictures=fetched, gaps=gaps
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


def _first_look(http: Http, views: list[View], gaps: list[Gap], progress) -> dict[str, Path]:
    """Small renditions of all candidates, kept in the cache."""
    folder, done = cache_dir() / "small", 0
    failures: Counter[str] = Counter()

    def get(v: View) -> tuple[str, Path | None]:
        nonlocal done
        sink = folder / v.provenance.source / re.sub(r"\W+", "_", v.id)
        try:
            http.download(v.extra.get("small_url") or v.remote_url, sink, limit=40_000_000)
            quality.fingerprint(sink)  # a file that cannot be read is no picture
        except (AgentMapError, OSError) as e:
            failures[str(e) if isinstance(e, AgentMapError) else "not a readable picture"] += 1
            return v.id, None
        done += 1
        if done % 20 == 0:
            progress(0.3 + 0.4 * done / len(views), 1, f"first look, {done} of {len(views)}")
        return v.id, sink

    with ThreadPoolExecutor(2) as pool:  # Wikimedia asks for at most two downloads at a time
        got = list(pool.map(get, views))
    if failures:
        why = f"{failures.total()} of {len(views)} pictures could not be fetched, so they are missing here: "
        why += failures.most_common(1)[0][0]
        gaps.append(Gap(what="pictures found but not looked at", why=why))
    return {id: path for id, path in got if path}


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


def _fetch(ws: Workspace, http: Http, views: list[View], gaps: list[Gap], progress) -> list[View]:
    def get(v: View) -> View | None:
        suffix = Path(v.remote_url.split("?")[0]).suffix.lower()
        suffix = suffix if suffix in (".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".gif") else ".jpg"
        v.path = f"files/finds/pictures/{_name(v)}{suffix}"
        try:
            http.download(v.remote_url, ws.path(v.path), limit=80_000_000)
        except AgentMapError as e:
            gaps.append(Gap(what=f"picture {v.id}", why=str(e)))
            return None
        return v

    progress(0.85, 1, f"downloading the best {len(views)}")
    with ThreadPoolExecutor(2) as pool:
        return [v for v in pool.map(get, views) if v]
