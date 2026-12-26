"""What is notable around a point, under every name people there use for it.

The name in the local language is what finds the good pictures, so names are the main product here.
"""

from __future__ import annotations

import difflib
import math
import os
import re
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from statistics import median
from typing import TYPE_CHECKING
from urllib.parse import unquote

from pydantic import BaseModel, Field

from agentmap.core import AgentMapError, LatLon, License, Provenance, distance

from .names import agree, fold, words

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


# What a tile of the street map calls things worth a picture. Shops, bins and bus stops are most of the rest.
_WORTH_SEEING = {"art_gallery", "attraction", "castle", "college", "library", "monument", "museum"}
_WORTH_SEEING |= {"place_of_worship", "stadium", "theatre", "town_hall", "railway"}
_FAITHS = {
    "christian": "church",
    "muslim": "mosque",
    "jewish": "synagogue",
    "hindu": "temple",
    "buddhist": "temple",
}
_NOT_WORTH = {"tram_stop", "subway_entrance", "halt", "community_centre", "artwork", "bus_stop"}


def from_street_map(http: Http, lat: float, lon: float, radius_m: float, most: int = 40) -> list[Place]:
    """OpenStreetMap by way of the map tiles: no category and few names, but a file or two, in any country."""
    from agentmap.street import mvt
    from agentmap.street.net import Net
    from agentmap.street.place import TILES, ZOOM

    here, net = LatLon(lat=lat, lon=lon), Net()
    up = min(radius_m, 3000) / 111320
    side = up / max(0.01, math.cos(math.radians(lat)))
    box = (lon - side, lat - up, lon + side, lat + up)
    (x0, y0), (x1, y1) = mvt.tile_of(box[3], box[0], ZOOM), mvt.tile_of(box[1], box[2], ZOOM)
    tiles = [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]
    template = net.json(TILES)["tiles"][0]
    files = net.files([template.format(z=ZOOM, x=x, y=y) for x, y in tiles], suffix=".mvt", missing_ok=True)
    odbl = License(
        id="ODbL-1.0",
        attribution="OpenStreetMap contributors",
        share_alike=True,
        commercial=True,
        derivatives=True,
    )
    about = Provenance(source="openfreemap", license=odbl, retrieved_at=datetime.now(UTC))
    seen: dict[str, tuple[int, Place]] = {}
    for (x, y), file in zip(tiles, files, strict=True):
        for f in mvt.decode(file.read_bytes(), ZOOM, x, y, {"poi"}, box):
            said = f.properties
            what = said.get("subclass") or said.get("class")
            if not said.get("name") or said.get("class") not in _WORTH_SEEING or what in _NOT_WORTH:
                continue
            east, north = f.lines[0][0]
            at = LatLon(lat=north, lon=east)
            if (away := distance(here, at)) > radius_m:
                continue
            number, kind = divmod(
                f.id or 0, 10
            )  # the tiles keep the id of the map, with its kind as last digit
            id = f"osm:{({1: 'node', 2: 'way', 3: 'relation'}).get(kind, 'tile')}/{number}"
            names = {"": [said["name"]]}
            if said.get("name_en") and said["name_en"] != said["name"]:
                names["en"] = [said["name_en"]]
            place = Place(
                id=id,
                name=said["name"],
                names=names,
                position=at,
                distance_m=round(away, 1),
                kinds=[_FAITHS.get(what, what.replace("_", " "))],
                provenance=[about],
            )
            seen.setdefault(id, (said.get("rank") or 999, place))
    return [place for _, place in sorted(seen.values(), key=lambda s: s[0])[:most]]


ALL = (from_wikidata, from_openstreetmap, from_geonames, from_street_map)
FEW_REQUESTS = (from_wikidata_query, from_geonames, from_street_map)

_OSM_FACTS = {"height": "height", "floors": "building:levels", "start": "start_date"}


def same(a: Place, b: Place) -> bool:
    if a.id == b.id:
        return True
    if distance(a.position, b.position) > 150 or (
        a.id.startswith("wikidata") and b.id.startswith("wikidata")
    ):
        return False
    left, right = ({fold(n) for n in p.all_names()} for p in (a, b))
    return any(difflib.SequenceMatcher(None, x, y).ratio() > 0.87 for x in left for y in right)


def merge(places: list[Place]) -> list[Place]:
    """Join records of the same thing from different sources, keeping every name and every source."""
    kept: list[Place] = []
    for place in places:
        twin = next((k for k in kept if same(k, place)), None)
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
    sources: tuple = ALL,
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
    names: list[str] = Field(
        default_factory=list, exclude=True, description="Its other names, if the source has any"
    )
    unused: str | None = Field(default=None, exclude=True, description="Words of the question it leaves out")
    provenance: Provenance


class Unfetched(BaseModel):
    """A picture that was found but not fetched: what the archive's answer already said about it."""

    id: str
    title: str = ""
    distance_m: int | None = Field(default=None, description="None: the archive states no position")
    captured: str | None = None
    license: str
    page: str | None = None


class Resolved(Match):
    alternatives: list[Match] = Field(
        default_factory=list, description="Other places it may mean, best first"
    )
    doubt: str | None = Field(default=None, description="Why this may be the wrong place")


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


# Words for a kind of place in the languages requests come in, compared after `fold`.
_KIND_WORDS = {
    "church": "church kirche eglise iglesia chiesa igreja kerk kirke kyrka kosciol kilise كنيسة "
    "cathedral dom cathedrale catedral cattedrale duomo chapel kapelle chapelle capilla basilica basilique",
    "mosque": "mosque moschee mosquee mezquita moschea cami camii masjid مسجد جامع",
    "fort": "fort fortress festung forteresse fortaleza fortezza castle burg schloss chateau castillo castello "
    "kasteel حصن قلعة",
    "museum": "museum musee museo museu muzeum muze متحف",
    "station": "station bahnhof hauptbahnhof gare estacion stazione estacao محطة",
    "bridge": "bridge brucke pont puente ponte brug kopru جسر",
    "tower": "tower turm tour torre toren kule برج",
    "theatre": "theatre theater teatro opera مسرح",
    "palace": "palace palast palais palacio palazzo قصر",
}
_KIND_OF = {fold(w): kind for kind, words in _KIND_WORDS.items() for w in words.split()}
_STREET = re.compile(
    r"\b(street|st|rue|avenue|ave|av|road|rd|boulevard|bd|lane|quai|calle|carrer|via|viale|rua|avenida|weg|"
    r"allee|platz|place|square|plaza|piazza|ulica|caddesi|sokak|شارع|carrera|cra|jalan|улица|проспект)\b|(strasse|gasse|weg|platz|straat|laan|plein|"
    r"gata|gade|vej)\b"
)


def _kinds_in(text: str) -> set[str]:
    return {_KIND_OF[w] for w in fold(text).split() if w in _KIND_OF}


def _without_kind(asked: str) -> str | None:
    """ "church of X, Paris" as "X, Paris"; None when no kind is named or nothing else is."""
    head, *rest = asked.split(",")
    words = re.split(r"[\s]+", head.strip())
    left = [w for w in words if fold(w) not in _KIND_OF]
    while left and fold(left[0]) in {"of", "the", "de", "du", "la", "le", "der", "des", "di", "del", "da"}:
        left = left[1:]
    return ",".join([" ".join(left), *rest]) if left and len(left) < len(words) else None


_SAINT = re.compile(
    r"(st|saint|sainte|ste|sankt|san|santa|santo|sant|sao|sint|notre dame|sacre c\w+ur|our lady|nossa senhora)\s+\w"
)
_NOT_A_CHURCH = re.compile(
    r"\b(park|parc|parque|jardin|gardens?|hospital|hopital|hotel|college|school|university|market|marche|mercado|"
    r"island|airport|quarter|quartier|barrio|district|canal|hill|bay|beach|cemetery|cimetiere)\b"
)


def _as_church(asked: str) -> str | None:
    """ "Saint-Sernin, Toulouse" as "church Saint-Sernin, Toulouse": quarters and streets are named after the church.

    None for a town of its own, such as Saint-Denis near Paris, and when more words say what it is.
    """
    from . import gazetteer

    head, comma, tail = asked.partition(",")
    said = fold(head)
    first = _SAINT.match(said)
    if not (comma and first) or _kinds_in(head) or _NOT_A_CHURCH.search(said):
        return None
    if _STREET.search(said[len(first[1]) :]) or re.search(r"\d", said):
        return None
    try:
        if not gazetteer.cities(asked) or gazetteer.town(asked):
            return None
    except AgentMapError:
        return None
    return f"church {head.strip()},{tail}"


def _church_first(asked: str, http: Http) -> Resolved | None:
    """The church that a saint's name stands for, naming what else is called so; None if there is none."""
    church = _as_church(asked)
    if not church:
        return None
    from . import gazetteer

    try:
        if known := gazetteer.best_known(asked, "CH"):
            got = Resolved(**dict(_from_gazetteer(0.99, known)[1]))
        elif gazetteer.quarter(asked):
            return None
        else:
            got = resolve(church, http, _quick=True)
        plain = _by_gazetteer(http, asked)
    except AgentMapError:
        return None
    if not known:
        if "church" not in _kinds_in(f"{got.name} {got.kind}"):
            return None
        # The street map is searched loosely: Saint-Michael is not Saint-Michel. GeoNames knows other languages.
        by_name = gazetteer.core(asked.split(",")[0]) <= gazetteer.core(got.name)
        if not by_name and not (got.id or "").startswith("geonames:"):
            return None
    if "agrees only in part" in (got.doubt or ""):  # "Santo Domingo de Guzman" is enough for Santo Domingo
        got.doubt = None
    others = [
        m
        for score, m in plain
        if score >= 0.9 and 100 < distance(m.position, got.position) < _IN_CITY and m.id != got.id
    ][:3]
    if others and not (got.doubt or "").startswith("took "):
        got.doubt = "; ".join([_took(got, others), *([got.doubt] if got.doubt else [])])
        got.alternatives = [*others, *got.alternatives][:5]
    return got


def _took(best: Match, others: list[Match]) -> str:
    def said(m: Match) -> str:
        return f"{m.name} ({(m.kind or 'place').split(',')[0]})"

    also = ", ".join(f"{said(m)} at {m.position.lat:.4f},{m.position.lon:.4f}" for m in others)
    return f"took {said(best)}; also named so: {also}"


def _only_named_after(kinds: set[str], m: Match) -> bool:
    """Whether this is a street, a stop or a quarter, and the words asked for something else."""
    said = fold(m.kind or "")
    if said.startswith(("street", "address")):
        return bool(kinds - _kinds_in(m.name))
    if said.startswith("place or district"):
        return bool(kinds - _kinds_in(m.name))
    return _is_stop(m) and bool(kinds) and "station" not in kinds


def _is_stop(m: Match) -> bool:
    return fold(m.kind or "").startswith(("subway", "station", "mtro", "railway station", "metro"))


def _is_street(m: Match) -> bool:
    return bool(re.match(r"(street|address|road|square|rda?\b|st\b|sqr\b)", (m.kind or "").lower()))


def _judged(asked: str, hits: list[tuple[float, Match]]) -> list[tuple[float, Match]]:
    """Less for a street or a stop where none was asked for: it is often only named after what was."""
    head = fold(asked.split(",")[0])
    if _house_number(asked):  # a house in a street, not the station named after it
        return [(s if _is_street(m) else min(s, 0.65), m) for s, m in hits]
    if _STREET.search(head) and not _kinds_in(head):
        return [(min(s, 0.65) if _is_stop(m) else s, m) for s, m in hits]
    if _STREET.search(head) or re.search(r"\d", head):
        return hits
    judged, kinds = [], _kinds_in(head)
    for score, m in hits:
        if _only_named_after(kinds, m):
            score = min(score, 0.65)
        elif (m.kind or "").startswith(("street", "address")) and _STREET.search(fold(m.name)):
            score = min(score, 0.85)
        judged.append((score, m))
    return judged


def _by_gazetteer(http: Http, asked: str) -> list[tuple[float, Match]]:
    from . import gazetteer

    kind = _said_kind
    hits = gazetteer.search(asked)[:12]
    # "church of X" is filed as "Église X" or as X, a church; only what is of that kind counts.
    if (plain := _without_kind(asked)) and (kinds := _kinds_in(asked.split(",")[0])):
        alike = [
            (s, e) for s, e in gazetteer.search(plain)[:12] if kinds & _kinds_in(f"{e.name} {kind(e.kind)}")
        ]
        hits = sorted([*hits, *alike], key=lambda hit: -hit[0])
    # A town of that name nearby is better known than a quarter: Saint-Denis for "Saint-Denis, Paris".
    # A village far outside comes after what is in the city: Saint-Michel-sur-Orge for "Saint-Michel, Paris".
    near = gazetteer.cities(asked)
    hits = [
        (score - 0.15 * (_said_kind(e.kind) == "place or district" and _far(e.at, near)), e)
        for score, e in hits
    ]
    if town := gazetteer.town(asked):
        hits = [(1.01, town), *hits]
    return [_from_gazetteer(score, e) for score, e in hits]


def _by_first_words(http: Http, asked: str) -> list[tuple[float, Match]]:
    """ "Holstentor Lübeck Feldseite": a landmark and its city, then words that describe. They are named, not used."""
    from . import gazetteer

    tokens = asked.split()
    if "," in asked or _house_number(asked):
        return []
    for size in range(len(tokens) - 1, 1, -1):
        first, rest = " ".join(tokens[:size]), " ".join(tokens[size:])
        if any(c.people > 100_000 for c in gazetteer.cities(f"x, {rest}")):
            return []  # "Eiffel Tower Paris Las Vegas" is not the one in Paris
        for head, city in gazetteer._split(first)[:2]:
            if city.people < 50_000:
                continue
            hits = [h for h in _judged(first, _by_gazetteer(http, f"{head}, {city.name}")) if h[0] >= 0.85]
            if hits:
                match = hits[0][1].model_copy(update={"unused": rest})
                return [(0.75, match)]
    return []


def _far(at: LatLon, cities: list) -> bool:
    return bool(cities) and min(distance(at, c.at) for c in cities) > 10_000


def _said_kind(code: str) -> str:
    from . import gazetteer

    return gazetteer.KINDS.get(code) or ("place or district" if code[:3] in ("PPL", "ADM") else code)


def _from_gazetteer(score: float, e) -> tuple[float, Match]:
    kind = f"{_said_kind(e.kind)}, {e.where or e.country}"
    return score, Match(
        name=e.name,
        position=e.at,
        kind=kind,
        id=f"geonames:{e.id}",
        names=list(e.names),
        provenance=e.provenance(),
    )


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
        name = max(
            names, key=lambda n: difflib.SequenceMatcher(None, fold(n), fold(asked.split(",")[0])).ratio()
        )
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


def _house_number(asked: str) -> str | None:
    """The 100 of "100 rue X, Paris", "rue X 100, Paris" or "X-Straße 100, Berlin"; not that of "Pier 39"."""
    head = fold(asked.split(",")[0])
    number = re.search(r"^\d+\s?(?:bis|ter|[a-z]\b)?(?=\s)|(?<=\s)\d+\s?(?:bis|ter|[a-z])?$", head)
    return number[0].strip() if number and _STREET.search(head) else None


def _number_first(asked: str) -> str:
    """ "rue X 100, Paris" as "100 rue X, Paris", the only order that the French and American services read."""
    head, *rest = asked.split(",")
    last = re.fullmatch(r"\s*(\D.*?)\s+(\d+\s?(?:bis|ter|[a-z])?)\s*", head, re.I)
    return ",".join([f"{last[2]} {last[1]}", *rest]) if last and _house_number(asked) else asked


def _by_french_address(http: Http, asked: str) -> list[tuple[float, Match]]:
    asked = _number_first(asked)
    answer = http.json("https://data.geopf.fr/geocodage/search", {"q": asked, "limit": 5})
    open_licence = License(
        id="etalab-2.0", attribution="IGN, Base Adresse Nationale", commercial=True, derivatives=True
    )
    return [
        _address(asked, f["properties"]["label"], f["geometry"]["coordinates"], "geopf", open_licence)
        for f in answer.get("features", [])
    ]


def _apart(points: list[tuple[float, float]], town: LatLon) -> list[LatLon]:
    """The middles of the streets these (lon, lat) belong to, long and central ones first; a large city has namesakes."""
    left = [LatLon(lat=lat, lon=lon) for lon, lat in dict.fromkeys(points)]
    streets = []
    while left:
        street, edge = [], [left.pop()]
        while edge:
            p = edge.pop()
            street.append(p)
            edge += [q for q in left if distance(p, q) < 1200]
            left = [q for q in left if q not in edge]
        lat, lon = median(p.lat for p in street), median(p.lon for p in street)
        middle = min(street, key=lambda p: distance(p, LatLon(lat=lat, lon=lon)))
        length = max(distance(middle, p) for p in street)
        streets.append((length / (2000 + distance(middle, town)), middle))
    return [middle for _, middle in sorted(streets, key=lambda s: -s[0])]


def _digits(text: str) -> list[str]:
    return re.findall(r"\d+", text)  # 2nd Street is not 42nd Street


_WAYS = {"cra": "carrera", "cr": "carrera", "kra": "carrera", "cl": "calle", "cll": "calle", "jl": "jalan"}


def _way(name: str) -> str:
    """A street name as it is compared: "Cra. 70" is "Carrera 70"."""
    from agentmap.street.place import _plain

    first, *rest = _plain(name).split() or [""]
    return " ".join([_WAYS.get(first, first) if rest else first, *rest])


def _misspelt(wanted: str, streets: Iterable[str]) -> str | None:
    """The street that is probably meant. Every word has to be nearly right: West is not East."""

    def near(a: str, b: str) -> bool:
        return a == b or (min(len(a), len(b)) > 3 and difflib.SequenceMatcher(None, a, b).ratio() >= 0.85)

    close = difflib.get_close_matches(wanted, [k for k in streets if _digits(k) == _digits(wanted)], 5, 0.88)
    words = wanted.split()
    alike = (
        k
        for k in close
        if len(k.split()) != len(words) or all(near(a, b) for a, b in zip(words, k.split(), strict=True))
    )
    return next(alike, None)


def _by_street_map(http: Http, asked: str) -> list[tuple[float, Match]]:
    """A street named together with its city, "Moi Avenue, Nairobi", read from the tiles of the street map.

    This works in every country, but knows no house numbers: then the middle of the street is a half answer. A number
    may be the name itself, "Carrera 70", so the whole is looked for first.
    """
    from agentmap.street import mvt
    from agentmap.street.net import Net
    from agentmap.street.place import TILES, ZOOM

    from . import gazetteer

    head = asked.split(",")[0].strip()
    whole = _way(head)
    street = _way(re.sub(r"^\d+\s*(bis|ter|[a-z])?\b|\b\d+\s*[a-z]?$", "", head))
    towns = gazetteer.cities(asked)[:1]
    if not towns or not whole:
        return []
    town, net, seen = towns[0].at, Net(), set()
    template = net.json(TILES)["tiles"][0]
    lines: dict[str, list[tuple[float, float]]] = {}
    spelled: dict[str, str] = {}
    near, exact = None, False
    for reach in (2000, 6000, 10000) if towns[0].people > 1_000_000 else (2000, 6000):
        up = reach / 111320
        side = up / max(0.01, math.cos(math.radians(town.lat)))
        w, s, e, n = town.lon - side, town.lat - up, town.lon + side, town.lat + up
        (x0, y0), (x1, y1) = mvt.tile_of(n, w, ZOOM), mvt.tile_of(s, e, ZOOM)
        tiles = [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1) if (x, y) not in seen]
        seen |= set(tiles)
        files = net.files(
            [template.format(z=ZOOM, x=x, y=y) for x, y in tiles], suffix=".mvt", missing_ok=True
        )
        for (x, y), file in zip(tiles, files, strict=True):
            for f in mvt.decode(file.read_bytes(), ZOOM, x, y, {"transportation_name"}):
                points = [p for line in f.lines for p in line]
                called = [f.properties.get(k) for k in ("name", "name:latin", "name:en", "name_int")]
                for name in dict.fromkeys(filter(None, called)):
                    spelled.setdefault(_way(name), name)
                    lines.setdefault(_way(name), []).extend(points)
        near = next((k for k in (whole, street) if k and k in lines), None)
        if near == whole or (near and reach >= 6000):
            exact = True
            break
    near = near or _misspelt(whole, lines) or (_misspelt(street, lines) if street else None)
    if not near:
        return []
    odbl = License(
        id="ODbL-1.0",
        attribution="OpenStreetMap contributors",
        share_alike=True,
        commercial=True,
        derivatives=True,
    )
    about = Provenance(source="openfreemap", license=odbl, retrieved_at=datetime.now(UTC))
    half = _digits(near) != _digits(whole)
    what = "street; the house number is not known" if half else "street"
    # A name that is only similar is a guess, and `resolve` says so.
    score = 0.7 if half else 0.95 if exact else 0.74
    return [
        (score - 0.01 * i, Match(name=spelled[near], position=at, kind=what, provenance=about))
        for i, at in enumerate(_apart(lines[near], town)[:4])
    ]


def _alike(a: str, b: str) -> bool:
    """One word in two spellings, or two words for one kind of building."""
    same_kind = a in _KIND_OF and _KIND_OF[a] == _KIND_OF.get(b)
    return same_kind or difflib.SequenceMatcher(None, a, b).ratio() > 0.8


def _by_sights(http: Http, asked: str) -> list[tuple[float, Match]]:
    """ "Louvre Pyramid", or "X, city": among what the street map names around the part that is known."""
    from . import gazetteer

    head = asked.split(",")[0]
    around = [(c.at, 3000.0) for c in gazetteer.cities(asked)[:1]]
    if not around and len(fold(head).split()) > 1:
        known = [hits[0] for w in fold(head).split() if len(w) > 4 and (hits := gazetteer.search(w))]
        around = [(e.at, 800.0) for s, e in known if s >= 0.9][:2]
    wanted, found = words(head), []
    for at, reach in around:
        for p in from_street_map(http, at.lat, at.lon, reach, most=2000):
            best = 0.0
            for name in p.all_names():
                own = words(name)
                share = sum(any(_alike(w, o) for o in own) for w in wanted) / len(wanted)
                best = max(best, share - 0.03 * max(0, len(own) - len(wanted)))
            if best >= (0.75 if reach > 800 else 0.9):  # without a city every word must fit
                kind = f"{p.kinds[0]}, on the street map"
                found.append(
                    (
                        min(best, 0.95),
                        Match(
                            name=p.name, position=p.position, kind=kind, id=p.id, provenance=p.provenance[0]
                        ),
                    )
                )
    return sorted(found, key=lambda hit: -hit[0])[:5]


def _by_us_address(http: Http, asked: str) -> list[tuple[float, Match]]:
    asked = _number_first(asked)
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


_IN_CITY = 40000  # metres from the middle of a city that still count as in it


def _cities_named(asked: str, silent: list[str]) -> list:
    from . import gazetteer

    try:
        return gazetteer.cities(asked)
    except AgentMapError as e:
        silent.append(str(e))
        return []


_resolved: dict[str, Resolved] = {}  # for the next call about the same place


def resolve(place: str, http: Http | None = None, *, _quick: bool = False) -> Resolved:
    """Coordinates for "48.8606,2.3376", a landmark in any language ("Louvre, Paris"), or a street address.

    The best known landmarks come with the package, others from GeoNames when the city is named too, then from
    Wikidata and Wikipedia; streets from OpenStreetMap when the city is named; house numbers from the public
    services of France and the USA, or anywhere from the Nominatim server named in AGENTMAP_GEOCODER. A name with several meanings gives the best
    match and lists the others in `alternatives`; `doubt` says why it may be the wrong one. No good match, or a
    doubtful one while a source is silent, raises AgentMapError with what came nearest.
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
    remember = http is None
    if remember and asked in _resolved:
        return _resolved[asked].model_copy(deep=True)
    if http is None:
        from .http import Http

        http = Http(patience=45)

    if church := _church_first(asked, http):
        if remember:
            _resolved[asked] = church.model_copy(deep=True)
        return church
    has_number = bool(re.search(r"\d", asked))
    # Files on this machine and address services first; the encyclopaedias allow only a few requests a minute.
    steps = [
        [_by_gazetteer, _by_french_address],
        [_by_street_map, _by_sights],
        [_by_first_words],
        [_by_landmark],
        [_by_article],
        [_by_photos],
    ]
    if has_number:  # most likely a house, and the file of a large country takes a while to read
        steps = [[_by_french_address, _by_us_address], [_by_gazetteer], *steps[1:]]
    if _quick:  # not the encyclopaedias
        steps = steps[: steps.index([_by_first_words])]
    if os.environ.get("AGENTMAP_GEOCODER"):
        steps.insert(0, [_by_own_geocoder])
    found: list[tuple[float, Match]] = []
    silent: list[str] = []

    def ask(source) -> list[tuple[float, Match]]:
        try:
            return _judged(asked, source(http, asked))
        except AgentMapError as e:
            silent.append(str(e))
            return []

    for step in steps:
        with ThreadPoolExecutor() as pool:
            found += [hit for hits in pool.map(ask, step) for hit in hits]
        # The street without the house number is as good as it gets where no service knows the numbers.
        enough = 0.7 if step[0] in (_by_street_map, _by_first_words) else 0.9
        if any(score >= enough for score, _ in found):
            break
    # "Al Hisn Fort, Sharjah" is the one in that city, not the one of the same name elsewhere in the emirate.
    named = _cities_named(asked, silent)

    def away(match: Match) -> float:
        return min((distance(match.position, c.at) for c in named), default=0)

    found.sort(key=lambda hit: (hit[0] < 0.6 or away(hit[1]) > _IN_CITY, -hit[0]))
    distinct: list[Match] = []
    for score, match in found:
        if score >= 0.6 and all(
            distance(match.position, d.position) > (150 if fold(match.name) == fold(d.name) else 30)
            for d in distinct
        ):
            distinct.append(match)
    if distinct:
        best, *others = distinct
        score = max(s for s, m in found if m is best)
        doubts = []
        if away(best) > _IN_CITY:
            nearest = min(named, key=lambda c: distance(best.position, c.at))
            doubts.append(f"{best.name} is {away(best) / 1000:.0f} km from {nearest.name}")
        if score < 0.75 and not _house_number(asked):
            doubts.append(f"the name agrees only in part with {best.name!r}")
        if best.unused:
            doubts.append(f"took {best.name!r}; {best.unused!r} was not used to find it")
        number = _house_number(asked)
        if number and not re.search(rf"\b{number}\b", fold(best.name)):
            doubts.append(f"house number {number} is not known; this is a point on {best.name}")
        kinds = _kinds_in(asked.split(",")[0])
        if _only_named_after(kinds, best):
            what = best.kind.split(",")[0]
            doubts.append(f"a {' or '.join(sorted(kinds))} was asked for and this is a {what}")
        if best.unused or not (doubts and silent):  # a source that is silent now may know the right one
            rivals = [
                m
                for m in others
                if max(s for s, x in found if x is m) > score - 0.05
                and distance(m.position, best.position) > (1000 if m.name == best.name else 5000)
                and away(m) <= _IN_CITY
            ][:3]
            if rivals:
                also = ", ".join(
                    f"{m.name} ({m.kind or 'place'}) at {m.position.lat:.4f},{m.position.lon:.4f}"
                    for m in rivals
                )
                doubts.append(f"{also} {'fits' if len(rivals) == 1 else 'fit'} as well")
            elif also := [
                m
                for m in others
                if max(s for s, x in found if x is m) >= score - 0.11
                and distance(m.position, best.position) > 150
                and away(m) <= _IN_CITY
                and (not kinds or kinds & _kinds_in(f"{m.name} {m.kind}"))
            ][:3]:
                doubts.append(_took(best, also))
            answer = Resolved(**dict(best), alternatives=others[:5], doubt="; ".join(doubts) or None)
            if remember:
                _resolved[asked] = answer.model_copy(deep=True)
            return answer
    why = f"no place found for {asked!r}"
    if distinct:
        at = distinct[0].position
        why = f"not sure what {asked!r} is: {'; '.join(doubts)}; it is at {at.lat:.5f},{at.lon:.5f}"
        found = []
    if found:
        why += "; the nearest misses were " + ", ".join(repr(m.name) for _, m in found[:3])
    if silent:
        why += "; not every source answered: " + "; ".join(silent)
    if has_number and not os.environ.get("AGENTMAP_GEOCODER"):
        why += (
            ". House numbers are known for France and the USA; AGENTMAP_GEOCODER can name a Nominatim server"
        )
    raise AgentMapError(f"{why}. 'lat,lon' always works")
