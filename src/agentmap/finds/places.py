"""What is notable around a point, under every name people there use for it.

The name in the local language is what finds the good pictures, so names are the main product here.
"""

from __future__ import annotations

import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from difflib import SequenceMatcher
from statistics import median
from typing import TYPE_CHECKING
from urllib.parse import unquote

from pydantic import BaseModel, Field

from agentmap.core import AgentMapError, LatLon, License, Provenance, distance

from .names import agree, fold

if TYPE_CHECKING:  # tools import this module for its types; the network client can wait
    from .http import Http

WIKIDATA = "https://query.wikidata.org/sparql"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
# Public servers their operators offer for general use, asked in turn.
OVERPASS = ("https://overpass-api.de/api/interpreter", "https://overpass.private.coffee/api/interpreter")

# Occurrences (battles, cups, coups) and organisations' abstract areas have coordinates but cannot be seen.
_QUERY = """
SELECT ?item ?at ?links ?category ?image ?height ?floors ?start ?native
  (GROUP_CONCAT(DISTINCT ?kindLabel; separator="|") AS ?kinds)
  (GROUP_CONCAT(DISTINCT CONCAT(LANG(?label), "=", STR(?label)); separator="|") AS ?labels)
  (GROUP_CONCAT(DISTINCT CONCAT(LANG(?alias), "=", STR(?alias)); separator="|") AS ?aliases)
  (GROUP_CONCAT(DISTINCT ?areaLabel; separator="|") AS ?areas)
WHERE {
  SERVICE wikibase:around {
    ?item wdt:P625 ?at .
    bd:serviceParam wikibase:center "Point(%(lon)f %(lat)f)"^^geo:wktLiteral ;
                    wikibase:radius "%(km)f" .
  }
  ?item wikibase:sitelinks ?links .
  FILTER NOT EXISTS { ?item wdt:P31/wdt:P279* wd:Q1190554 }
  FILTER NOT EXISTS { ?item wdt:P576 ?gone }
  OPTIONAL { ?item wdt:P17/wdt:P37/wdt:P424 ?code }
  OPTIONAL { ?item rdfs:label ?label .
             FILTER(LANG(?label) = "en" || LANG(?label) = "mul" || LANG(?label) = ?code) }
  OPTIONAL { ?item skos:altLabel ?alias . FILTER(LANG(?alias) = "en" || LANG(?alias) = ?code) }
  OPTIONAL { ?item wdt:P31 ?kind . ?kind rdfs:label ?kindLabel . FILTER(LANG(?kindLabel) = "en") }
  OPTIONAL { ?item wdt:P131 ?area . ?area rdfs:label ?areaLabel .
             FILTER(LANG(?areaLabel) = "en" || LANG(?areaLabel) = ?code) }
  OPTIONAL { ?item wdt:P373 ?p373 }
  OPTIONAL { ?sitelink schema:about ?item ; schema:isPartOf <https://commons.wikimedia.org/> ;
             schema:name ?commons . FILTER(STRSTARTS(?commons, "Category:")) }
  BIND(COALESCE(?p373, STRAFTER(?commons, "Category:")) AS ?category)
  OPTIONAL { ?item wdt:P18 ?image }
  OPTIONAL { ?item wdt:P2048 ?height }
  OPTIONAL { ?item wdt:P1101 ?floors }
  OPTIONAL { ?item wdt:P571 ?start }
  OPTIONAL { ?item wdt:P1705 ?native }
}
GROUP BY ?item ?at ?links ?category ?image ?height ?floors ?start ?native
LIMIT 500
"""


# Kinds with coordinates and nothing standing there to look at, for records the query cannot filter.
_UNSEEN = re.compile(r"coup|battle|championship|tournament|metropolitan area|sports season|election")


class Place(BaseModel):
    """A named thing in the real world. `position` is where the source puts it, often its middle."""

    id: str = Field(description="'wikidata:Q...' where known, otherwise 'osm:way/...'")
    name: str
    names: dict[str, list[str]] = Field(default_factory=dict, description="Every known name by language code")
    position: LatLon
    distance_m: float
    within: list[str] = Field(default_factory=list, description="Names of the district or city it lies in")
    kinds: list[str] = Field(default_factory=list)
    notability: int = Field(default=0, description="Number of Wikimedia sites with a page about it")
    commons_category: str | None = None
    image: str | None = Field(default=None, description="File name on Commons chosen by Wikidata editors")
    facts: dict[str, str] = Field(default_factory=dict, description="Height, floors, start as recorded")
    provenance: list[Provenance] = Field(default_factory=list)

    def all_names(self) -> list[str]:
        """Distinct names, the main one first."""
        seen: dict[str, str] = {}
        for name in [self.name, *(n for group in self.names.values() for n in group)]:
            seen.setdefault(fold(name), name)
        return list(seen.values())


def _point(wkt: str) -> LatLon | None:
    m = re.match(r"Point\(([-\d.eE]+) ([-\d.eE]+)\)", wkt)
    return LatLon(lon=float(m.group(1)), lat=float(m.group(2))) if m else None


def _by_language(*packed: str) -> dict[str, list[str]]:
    names: dict[str, list[str]] = {}
    for entry in "|".join(packed).split("|"):
        code, _, name = entry.partition("=")
        if name and name not in names.setdefault(code, []):
            names[code].append(name)
    return names


def _from_query_service(http: Http, lat: float, lon: float, radius_m: float) -> list[Place]:
    here = LatLon(lat=lat, lon=lon)
    query = _QUERY % {"lat": lat, "lon": lon, "km": radius_m / 1000}
    answer = http.json(WIKIDATA, {"query": query}, headers={"Accept": "application/sparql-results+json"})
    places: dict[str, Place] = {}
    for row in answer["results"]["bindings"]:
        v = {k: cell["value"] for k, cell in row.items()}
        qid, at = v["item"].rsplit("/", 1)[-1], _point(v["at"])
        names = _by_language(v.get("labels", ""), v.get("aliases", ""))
        if qid in places or not at or not names:
            continue
        if v.get("native"):
            names.setdefault("native", []).append(v["native"])
        main = next((names[k][0] for k in ("en", "mul") if k in names), next(iter(names.values()))[0])
        facts = {k: v[k] for k in ("height", "floors", "start") if v.get(k) and "well-known" not in v[k]}
        places[qid] = Place(
            id=f"wikidata:{qid}",
            name=main,
            names=names,
            position=at,
            distance_m=round(distance(here, at), 1),
            within=[a for a in v.get("areas", "").split("|") if a],
            kinds=[k for k in v.get("kinds", "").split("|") if k],
            notability=int(v["links"]),
            commons_category=v.get("category") or None,
            image=unquote(v["image"].rsplit("/", 1)[-1]) if v.get("image") else None,
            facts=facts,
            provenance=[_wikidata(qid)],
        )
    return list(places.values())


def _wikidata(qid: str) -> Provenance:
    return Provenance(
        source="wikidata",
        source_id=qid,
        url=f"https://www.wikidata.org/wiki/{qid}",
        license=License(id="CC0-1.0", commercial=True, derivatives=True),
        retrieved_at=datetime.now(UTC),
    )


def _entities(http: Http, qids: list[str], props: str) -> dict[str, dict]:
    found: dict[str, dict] = {}
    for i in range(0, len(qids), 50):
        ask = {"action": "wbgetentities", "format": "json", "ids": "|".join(qids[i : i + 50]), "props": props}
        found |= http.json(WIKIDATA_API, ask)["entities"]
    return {k: e for k, e in found.items() if "missing" not in e}


def _claims(entity: dict, prop: str) -> list:
    """Current values of a property, preferred ones first."""
    claims = [c for c in entity.get("claims", {}).get(prop, []) if c["rank"] != "deprecated"]
    claims.sort(key=lambda c: c["rank"] != "preferred")
    return [c["mainsnak"]["datavalue"]["value"] for c in claims if "datavalue" in c["mainsnak"]]


def _from_entity_api(http: Http, lat: float, lon: float, radius_m: float, limit: int = 100) -> list[Place]:
    """The nearest `limit` items. Several requests where the query service needs one, but another door."""
    here = LatLon(lat=lat, lon=lon)
    ask = {"action": "query", "list": "geosearch", "format": "json", "gscoord": f"{lat}|{lon}"}
    ask |= {"gsradius": int(min(max(radius_m, 10), 10000)), "gslimit": limit}
    qids = [hit["title"] for hit in http.json(WIKIDATA_API, ask)["query"]["geosearch"]]
    items = _entities(http, qids, "labels|aliases|claims|sitelinks")
    seen = {q: e for q, e in items.items() if not _claims(e, "P585") and not _claims(e, "P576")}
    kinds = {q: [v["id"] for v in _claims(e, "P31")] for q, e in seen.items()}
    areas = {q: [v["id"] for v in _claims(e, "P131")] for q, e in seen.items()}
    # Look up in one go what the kinds and areas are called and which languages the countries speak.
    countries = sorted({v["id"] for e in seen.values() for v in _claims(e, "P17")})
    wanted = list(
        dict.fromkeys([*countries, *(i for ids in (*kinds.values(), *areas.values()) for i in ids)])
    )
    known = _entities(http, wanted[:50], "labels|claims") if wanted else {}
    spoken = sorted({v["id"] for c in countries if c in known for v in _claims(known[c], "P37")})
    languages = _entities(http, spoken, "claims") if spoken else {}
    codes = {"en", "mul"} | {c for e in languages.values() for c in _claims(e, "P424")}

    def labels(ids: list[str], wanted: set[str]) -> list[str]:
        return [v["value"] for i in ids for k, v in known.get(i, {}).get("labels", {}).items() if k in wanted]

    places = []
    for qid, e in seen.items():
        at = next((v for v in _claims(e, "P625")), None)
        names = {k: [v["value"]] for k, v in e.get("labels", {}).items() if k in codes}
        for code, aliases in e.get("aliases", {}).items():
            if code in codes:
                names.setdefault(code, []).extend(a["value"] for a in aliases)
        if not at or not names:
            continue
        links = e.get("sitelinks", {})
        commons = links.get("commonswiki", {}).get("title", "")
        position = LatLon(lat=at["latitude"], lon=at["longitude"])
        facts = {
            "height": next((v["amount"].lstrip("+") for v in _claims(e, "P2048")), None),
            "floors": next((v["amount"].lstrip("+") for v in _claims(e, "P1101")), None),
            "start": next((v["time"].lstrip("+") for v in _claims(e, "P571")), None),
        }
        places.append(
            Place(
                id=f"wikidata:{qid}",
                name=next((names[k][0] for k in ("en", "mul") if k in names), next(iter(names.values()))[0]),
                names=names,
                position=position,
                distance_m=round(distance(here, position), 1),
                within=labels(areas[qid], codes),
                kinds=labels(kinds[qid], {"en"}),
                notability=len(links),
                commons_category=next(iter(_claims(e, "P373")), commons.partition("Category:")[2]) or None,
                image=next(iter(_claims(e, "P18")), None),
                facts={k: v for k, v in facts.items() if v},
                provenance=[_wikidata(qid)],
            )
        )
    return places


def from_wikidata(http: Http, lat: float, lon: float, radius_m: float) -> list[Place]:
    try:
        return _from_query_service(http.hurried(20), lat, lon, radius_m)
    except AgentMapError:
        return _from_entity_api(http, lat, lon, radius_m)


def from_wikidata_query(http: Http, lat: float, lon: float, radius_m: float) -> list[Place]:
    """One request or none: the way around costs several of the few that Wikimedia grants a minute."""
    return _from_query_service(http.hurried(10), lat, lon, radius_m)


def from_openstreetmap(http: Http, lat: float, lon: float, radius_m: float) -> list[Place]:
    http = http.hurried(20)  # its public servers are often overloaded, and the names are mostly elsewhere too
    here = LatLon(lat=lat, lon=lon)
    around = f"(around:{radius_m:.0f},{lat},{lon})[name]"
    keys = ("historic", "tourism", "man_made", '"building"~"mosque|church|cathedral|temple|palace|castle"')
    parts = "".join(f"nwr{around}[{k}];" for k in keys) + f"nwr{around}[amenity=place_of_worship];"
    query = f"[out:json][timeout:25];({parts});out tags center 400;"
    failure: AgentMapError | None = None
    for server in OVERPASS:
        try:
            elements = http.json(server, {"data": query})["elements"]
            break
        except AgentMapError as e:
            failure = e
    else:
        raise failure
    places = []
    for e in elements:
        tags, at = e["tags"], e.get("center", e)
        position = LatLon(lat=at["lat"], lon=at["lon"])
        names = {"": [tags["name"]]} | {
            k[5:]: [n.strip() for n in v.split(";")]
            for k, v in tags.items()
            if re.fullmatch(r"name:\w{2,3}", k)
        }
        for key in ("alt_name", "old_name"):
            if key in tags:
                names[""] += [n.strip() for n in tags[key].split(";")]
        id = f"{e['type']}/{e['id']}"
        kinds = [tags[k] for k in ("historic", "tourism", "man_made", "amenity", "building") if k in tags]
        qid = tags.get("wikidata", "")
        places.append(
            Place(
                id=f"wikidata:{qid}" if re.fullmatch(r"Q\d+", qid) else f"osm:{id}",
                name=names.get("en", names[""])[0],
                names=names,
                position=position,
                distance_m=round(distance(here, position), 1),
                kinds=[k for k in kinds if k != "yes"],
                commons_category=(tags.get("wikimedia_commons") or "").partition("Category:")[2] or None,
                facts={k: tags[t] for k, t in _OSM_FACTS.items() if t in tags},
                provenance=[
                    Provenance(
                        source="openstreetmap",
                        source_id=id,
                        url=f"https://www.openstreetmap.org/{id}",
                        license=License(
                            id="ODbL-1.0",
                            attribution="OpenStreetMap contributors",
                            share_alike=True,
                            commercial=True,
                            derivatives=True,
                        ),
                        retrieved_at=datetime.now(UTC),
                    )
                ],
            )
        )
    return places


def from_geonames(http: Http, lat: float, lon: float, radius_m: float) -> list[Place]:
    """Fewer landmarks than the others and no categories, but no request once the country's file is here."""
    from . import gazetteer

    here = LatLon(lat=lat, lon=lon)
    city, seen = gazetteer.near(here, radius_m)
    return [
        Place(
            id=f"geonames:{e.id}",
            name=e.name,
            names={"": list(e.names)},
            position=e.at,
            distance_m=round(distance(here, e.at), 1),
            kinds=[gazetteer.KINDS[e.kind]],
            within=[city.name],
            provenance=[e.provenance()],
        )
        for e in seen
    ]


ALL = (from_wikidata, from_openstreetmap, from_geonames)
FEW_REQUESTS = (from_wikidata_query, from_geonames)

_OSM_FACTS = {"height": "height", "floors": "building:levels", "start": "start_date"}


def _same(a: Place, b: Place) -> bool:
    if a.id == b.id:
        return True
    if distance(a.position, b.position) > 150 or (
        a.id.startswith("wikidata") and b.id.startswith("wikidata")
    ):
        return False
    left, right = ({fold(n) for n in p.all_names()} for p in (a, b))
    return any(SequenceMatcher(None, x, y).ratio() > 0.87 for x in left for y in right)


def merge(places: list[Place]) -> list[Place]:
    """Join records of the same thing from different sources, keeping every name and every source."""
    kept: list[Place] = []
    for place in places:
        twin = next((k for k in kept if _same(k, place)), None)
        if twin is None:
            kept.append(place.model_copy(deep=True))
            continue
        for code, names in place.names.items():
            known = twin.names.setdefault(code, [])
            known += [n for n in names if n not in known]
        twin.within = twin.within or place.within
        twin.kinds += [k for k in place.kinds if k not in twin.kinds]
        twin.facts = place.facts | twin.facts
        twin.commons_category = twin.commons_category or place.commons_category
        twin.provenance += place.provenance
    return kept


def landmarks(
    lat: float,
    lon: float,
    radius_m: float = 1000,
    http: Http | None = None,
    sources: tuple = (from_wikidata, from_openstreetmap, from_geonames),
) -> tuple[list[Place], list[str]]:
    """Notable places, best known first, and one line for each source that could not be asked."""
    if http is None:
        from .http import Http

        http = Http()

    def ask(source) -> tuple[list[Place], str | None]:
        try:
            return source(http, lat, lon, radius_m), None
        except AgentMapError as e:
            return [], f"{source.__name__.removeprefix('from_')}: {e}"

    with ThreadPoolExecutor() as pool:
        answers = list(pool.map(ask, sources))
    silent = [failure for _, failure in answers if failure]
    if len(silent) == len(answers):
        raise AgentMapError("no source of places answered; " + "; ".join(silent))
    found = merge([place for places, _ in answers for place in places])
    found = [p for p in found if not any(_UNSEEN.search(k) for k in p.kinds)]
    return sorted(found, key=lambda p: (-p.notability, p.distance_m)), silent


class Match(BaseModel):
    """One place a name or address may mean."""

    name: str
    position: LatLon
    kind: str | None = Field(default=None, description="What it is, in the source's words")
    id: str | None = Field(default=None, description="'wikidata:Q...' where known")
    provenance: Provenance


class Resolved(Match):
    alternatives: list[Match] = Field(
        default_factory=list, description="Other places it may mean, best first"
    )


# The Wikipedia most likely to know a name written in this script.
_SCRIPTS = (
    ("ar", "\u0600-\u06ff"),
    ("ru", "\u0400-\u04ff"),
    ("ja", "\u3040-\u30ff"),
    ("zh", "\u4e00-\u9fff"),
    ("ko", "\uac00-\ud7af"),
    ("he", "\u0590-\u05ff"),
    ("el", "\u0370-\u03ff"),
    ("hi", "\u0900-\u097f"),
    ("th", "\u0e00-\u0e7f"),
)


def _agreement(asked: str, *texts: str | None) -> float:
    """The share of the asked words that a record contains, 0 to 1."""
    words = fold(asked).split()
    known = set(fold(" ".join(t for t in texts if t)).split())
    return sum(w in known for w in words) / len(words) if words else 0


def _by_gazetteer(http: Http, asked: str) -> list[tuple[float, Match]]:
    from . import gazetteer

    def kind(code: str) -> str:
        return gazetteer.KINDS.get(code) or ("place or district" if code[:3] in ("PPL", "ADM") else code)

    return [
        (
            score,
            Match(
                name=e.name,
                position=e.at,
                kind=f"{kind(e.kind)}, {e.country}",
                id=f"geonames:{e.id}",
                provenance=e.provenance(),
            ),
        )
        for score, e in gazetteer.search(asked)[:12]
    ]


def _by_landmark(http: Http, asked: str) -> list[tuple[float, Match]]:
    params = {"action": "query", "format": "json", "formatversion": 2, "generator": "search", "gsrlimit": 10}
    params |= {"gsrsearch": f"{fold(asked)} haswbstatement:P625", "prop": "coordinates|entityterms"}
    params |= {"wbetterms": "label|alias|description", "colimit": 10}
    language = next((code for code, letters in _SCRIPTS if re.search(f"[{letters}]", asked)), "en")
    pages = http.json(WIKIDATA_API, params | {"wbetlanguage": language}).get("query", {}).get("pages", [])
    found = []
    for page in pages:
        terms = page.get("entityterms", {})
        at, names = page.get("coordinates"), terms.get("label", []) + terms.get("alias", [])
        if not at or not names:
            continue
        kind = next(iter(terms.get("description", [])), None)
        # Its own name counts for more than a description that mentions the words.
        name = max(names, key=lambda n: SequenceMatcher(None, fold(n), fold(asked.split(",")[0])).ratio())
        exact = fold(name) == fold(asked.split(",")[0]) or fold(name) == fold(asked)
        score = _agreement(asked, *names, kind) + 0.5 * exact - 0.02 * page["index"]
        found.append(
            (
                score,
                Match(
                    name=names[0],
                    position=LatLon(lat=at[0]["lat"], lon=at[0]["lon"]),
                    kind=kind,
                    id=f"wikidata:{page['title']}",
                    provenance=_wikidata(page["title"]),
                ),
            )
        )
    return found


def _by_article(http: Http, asked: str) -> list[tuple[float, Match]]:
    """Wikipedia's full text knows nicknames that no list of names has."""
    language = next((code for code, letters in _SCRIPTS if re.search(f"[{letters}]", asked)), "en")
    params = {"action": "query", "format": "json", "formatversion": 2, "generator": "search", "gsrlimit": 10}
    params |= {"gsrsearch": fold(asked), "prop": "coordinates|description|extracts|pageprops|info"}
    params |= {"colimit": 10, "exintro": 1, "explaintext": 1, "exlimit": 10, "ppprop": "wikibase_item"}
    params |= {"inprop": "url"}
    answer = http.json(f"https://{language}.wikipedia.org/w/api.php", params)
    found = []
    for page in answer.get("query", {}).get("pages", []):
        if not page.get("coordinates"):
            continue
        at, qid = page["coordinates"][0], page.get("pageprops", {}).get("wikibase_item")
        # Only the words before "is" name the subject; the rest may mention any neighbour.
        subject = re.split(
            r"\b(?:is|was|are|were|هو|هي|كان|كانت)\b|\s[—–]\s", page.get("extract") or "", maxsplit=1
        )[0]
        score = _agreement(asked, page["title"], page.get("description"), subject[:300])
        found.append(
            (
                score - 0.02 * page["index"],
                Match(
                    name=page["title"],
                    position=LatLon(lat=at["lat"], lon=at["lon"]),
                    kind=page.get("description"),
                    id=f"wikidata:{qid}" if qid else None,
                    provenance=Provenance(
                        source="wikipedia",
                        source_id=f"{language}:{page['title']}",
                        url=page.get("fullurl"),
                        license=License(
                            id="CC-BY-SA-4.0", share_alike=True, commercial=True, derivatives=True
                        ),
                        retrieved_at=datetime.now(UTC),
                    ),
                ),
            )
        )
    return found


def _by_photos(http: Http, asked: str) -> list[tuple[float, Match]]:
    """Where photos titled with this name were taken: the last resort for names only visitors use."""
    params = {"action": "query", "format": "json", "formatversion": 2, "generator": "search", "gsrlimit": 50}
    params |= {
        "gsrsearch": " ".join(f"intitle:{w}" for w in fold(asked).split()),
        "gsrnamespace": 6,
        "prop": "coordinates",
        "colimit": 50,
    }
    pages = http.json("https://commons.wikimedia.org/w/api.php", params).get("query", {}).get("pages", [])
    spots = [LatLon(lat=c[0]["lat"], lon=c[0]["lon"]) for p in pages if (c := p.get("coordinates"))]
    best = max(([s for s in spots if distance(s, c) < 300] for c in spots), key=len, default=[])
    if len(best) < 2 or len(best) <= len(spots) / 2:
        return []
    middle = LatLon(lat=median(s.lat for s in best), lon=median(s.lon for s in best))
    apart = max(distance(middle, s) for s in best)
    kind = f"where {len(best)} photos with this title were taken, up to {apart:.0f} m from here"
    license = License(id="CC0-1.0", commercial=True, derivatives=True)
    provenance = Provenance(source="commons", license=license, retrieved_at=datetime.now(UTC))
    return [(0.9, Match(name=asked, position=middle, kind=kind, provenance=provenance))]


def _by_french_address(http: Http, asked: str) -> list[tuple[float, Match]]:
    answer = http.json("https://data.geopf.fr/geocodage/search", {"q": asked, "limit": 5})
    open_licence = License(
        id="etalab-2.0", attribution="IGN, Base Adresse Nationale", commercial=True, derivatives=True
    )
    return [
        _address(asked, f["properties"]["label"], f["geometry"]["coordinates"], "geopf", open_licence)
        for f in answer.get("features", [])
    ]


def _by_us_address(http: Http, asked: str) -> list[tuple[float, Match]]:
    url = "https://geocoding.geo.census.gov/geocoder/locations/onelineaddress"
    answer = http.json(url, {"address": asked, "benchmark": "Public_AR_Current", "format": "json"})
    public = License(id="public-domain", attribution="US Census Bureau", commercial=True, derivatives=True)
    # The service only returns addresses it matched, and spells them its own way (Ave for Avenue).
    return [
        (
            0.95,
            _address(
                asked,
                m["matchedAddress"],
                (m["coordinates"]["x"], m["coordinates"]["y"]),
                "us-census",
                public,
            )[1],
        )
        for m in answer["result"]["addressMatches"]
    ]


def _by_own_geocoder(http: Http, asked: str) -> list[tuple[float, Match]]:
    """A Nominatim server the user chose. The public one may not be built into tools, so it is not a default."""
    server = os.environ["AGENTMAP_GEOCODER"].rstrip("/")
    odbl = License(
        id="ODbL-1.0",
        attribution="OpenStreetMap contributors",
        share_alike=True,
        commercial=True,
        derivatives=True,
    )
    answer = http.json(f"{server}/search", {"q": asked, "format": "jsonv2", "limit": 5})
    return [
        (
            1 - 0.02 * i,
            _address(
                asked, r["display_name"], (float(r["lon"]), float(r["lat"])), "nominatim", odbl, r.get("type")
            )[1],
        )
        for i, r in enumerate(answer)
    ]


def _address(asked, label, lonlat, source, license, kind="address") -> tuple[float, Match]:
    at = LatLon(lon=lonlat[0], lat=lonlat[1])
    provenance = Provenance(source=source, license=license, retrieved_at=datetime.now(UTC))
    # A street without the house number is another place, sometimes kilometres away.
    numbers = re.findall(r"\d+", asked)
    right = all(n in re.findall(r"\d+", label) for n in numbers)
    # Postcodes are extra, any other extra word is not: "Louvre, Paris" is not Rue du Louvre.
    plain = re.sub(r"\b\d+\b", " ", label)
    score = agree(re.sub(r"\b\d+\b", " ", asked), plain)
    return score if right else min(score, 0.5), Match(
        name=label, position=at, kind=kind, provenance=provenance
    )


def resolve(place: str, http: Http | None = None) -> Resolved:
    """Coordinates for "48.8606,2.3376", a landmark in any language ("Louvre, Paris"), or a street address.

    Landmarks come from GeoNames, when the city is named too, then from Wikidata and Wikipedia; addresses from the public services of France and the USA, or
    anywhere from the Nominatim server named in AGENTMAP_GEOCODER. A name with several meanings gives the best
    match and lists the others in `alternatives`. No good match raises AgentMapError with the nearest misses.
    """
    asked = place.strip()
    m = re.fullmatch(r"\(?\s*([-+]?\d+(?:\.\d+)?)\s*[,; ]\s*([-+]?\d+(?:\.\d+)?)\s*\)?", asked)
    if m:
        lat, lon = map(float, m.groups())
        if abs(lat) > 90 or abs(lon) > 180:
            raise AgentMapError(
                f"{asked!r} is not a position: latitude comes first, within 90, then longitude"
            )
        given = Provenance(source="given", license=License(id="CC0-1.0", commercial=True, derivatives=True))
        return Resolved(name=asked, position=LatLon(lat=lat, lon=lon), provenance=given)
    if not fold(asked):
        raise AgentMapError("no place given; a place is 'lat,lon', a landmark name or a street address")
    if http is None:
        from .http import Http

        http = Http(patience=45)

    has_number = bool(re.search(r"\d", asked))
    # Files on this machine and address services first; the encyclopaedias allow only a few requests a minute.
    steps = [[_by_gazetteer, _by_french_address], [_by_landmark], [_by_article], [_by_photos]]
    if has_number:  # most likely a house, and the file of a large country takes a while to read
        steps = [[_by_french_address, _by_us_address], [_by_gazetteer], *steps[1:]]
    if os.environ.get("AGENTMAP_GEOCODER"):
        steps.insert(0, [_by_own_geocoder])
    found: list[tuple[float, Match]] = []
    silent: list[str] = []

    def ask(source) -> list[tuple[float, Match]]:
        try:
            return source(http, asked)
        except AgentMapError as e:
            silent.append(str(e))
            return []

    for step in steps:
        with ThreadPoolExecutor() as pool:
            found += [hit for hits in pool.map(ask, step) for hit in hits]
        if any(score >= 0.9 for score, _ in found):
            break
    found.sort(key=lambda hit: -hit[0])
    distinct: list[Match] = []
    for score, match in found:
        if score >= 0.6 and all(
            distance(match.position, d.position) > (150 if fold(match.name) == fold(d.name) else 30)
            for d in distinct
        ):
            distinct.append(match)
    if distinct:
        best, *others = distinct
        return Resolved(**dict(best), alternatives=others[:5])
    why = f"no place found for {asked!r}"
    if found:
        why += "; the nearest misses were " + ", ".join(repr(m.name) for _, m in found[:3])
    if silent:
        why += "; not every source answered: " + "; ".join(silent)
    if has_number and not os.environ.get("AGENTMAP_GEOCODER"):
        why += ". Street addresses are known for France and the USA; AGENTMAP_GEOCODER can name a Nominatim server"
    raise AgentMapError(f"{why}. 'lat,lon' always works")
