"""Wikimedia Commons: by location, by the place's category, by what a picture depicts, and by text."""

from __future__ import annotations

import html
import re
from datetime import UTC, datetime

from agentmap.core import AgentMapError, Camera, LatLon, Projection, Provenance, View
from agentmap.finds import licenses
from agentmap.finds.http import Http

from . import Query

API = "https://commons.wikimedia.org/w/api.php"
_QUERY = {"action": "query", "format": "json", "formatversion": 2}
_PROPS = _QUERY | {
    "prop": "imageinfo|coordinates|categories",
    "iiprop": "url|size|mime|extmetadata|sha1|mediatype",
    "iiurlwidth": 500,
    "iiextmetadatafilter": "DateTimeOriginal|DateTime|LicenseShortName|LicenseUrl|Artist|Credit"
    "|ImageDescription|GPSLatitude|GPSLongitude",
    "coprop": "type|name|dim|globe",
    "coprimary": "all",
    "colimit": 500,
    "clshow": "!hidden",
    "cllimit": 500,
}


def _text(value: str | None) -> str | None:
    if not value:
        return None
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", str(value)))).strip() or None


def _when(raw: str | None) -> tuple[datetime | None, str | None]:
    """A full date becomes a datetime; anything vaguer stays the text it was."""
    text = _text(raw)
    if not text:
        return None, None
    m = re.match(r"(\d{4})[-:](\d{2})[-:](\d{2})(?:[ T](\d{2}):(\d{2})(?::(\d{2}))?)?", text)
    if m:
        try:
            return datetime(*(int(g or 0) for g in m.groups()), tzinfo=UTC), text
        except ValueError:
            pass
    if m := re.match(r"Taken on (\d{1,2} \w+ \d{4})(?:, (\d{2}:\d{2}:\d{2}))?$", text):
        try:
            return datetime.strptime(f"{m[1]} {m[2] or '00:00:00'}", "%d %B %Y %H:%M:%S").replace(
                tzinfo=UTC
            ), text
        except ValueError:
            pass
    return None, text


def _all_around(title: str, categories: list[str], width: int, height: int) -> bool:
    """Whether it is a panorama of all directions: twice as wide as high, and said to be one or part of a ride."""
    told = " ".join([title, *categories])
    return abs(width - 2 * height) <= 0.01 * width and bool(
        _RIDE.match(title) or re.search(r"\b360|equirectangular|photosphere|spherical pano", told, re.I)
    )


_RIDE = re.compile(r"Mapillary \(\d+, ([\w-]{15,})\)")  # the picture, then the ride


def _rendition(info: dict, width: int) -> tuple[str, int, int]:
    """Address and size of a rendition at most `width` wide, in a size Wikimedia keeps ready.

    Originals come from a host with a far smaller allowance, so they are the answer only for tiny pictures.
    """
    given, full, tall = info.get("thumburl") or "", info["width"], info["height"]
    sizes = [s for s in (330, 500, 960, 1280, 1920) if s < full and s <= width]
    if "/500px-" not in given or not sizes:
        return info["url"], full, tall
    return given.replace("/500px-", f"/{sizes[-1]}px-"), sizes[-1], round(tall * sizes[-1] / full)


def to_view(page: dict, matched: str) -> View | None:
    info = (page.get("imageinfo") or [None])[0]
    if not info or info.get("mime", "").startswith(("application/", "audio/", "image/svg")):
        return None
    meta = {k: v.get("value") for k, v in (info.get("extmetadata") or {}).items()}
    captured, written = _when(meta.get("DateTimeOriginal"))
    author = _text(meta.get("Artist"))
    camera, extra = Camera(), {}
    for c in page.get("coordinates") or []:
        if c.get("globe", "earth") != "earth":
            continue
        if c.get("type") == "camera" or c.get("primary"):
            camera = Camera(position=LatLon(lat=c["lat"], lon=c["lon"]))
            extra["position_is"] = "camera"
        else:
            extra["subject_position"] = [c["lat"], c["lon"]]
    video = info.get("mediatype") == "VIDEO"
    address, width, height = (info["url"], info["width"], info["height"]) if video else _rendition(info, 1280)
    extra |= {
        "title": page["title"].removeprefix("File:"),
        "description": _text(meta.get("ImageDescription")),
        "author": author,
        "categories": [c["title"].removeprefix("Category:") for c in page.get("categories") or []],
        "matched": matched,
        "captured": written,
        "original_url": info["url"],
        "original_size": [info["width"], info["height"]],
        "sha1": info.get("sha1"),
        "media": "video" if video else "photo",
        "duration_s": info.get("duration") if video else None,
    }
    if ride := _RIDE.match(extra["title"]):
        extra["ride"] = ride[1]
    if not video and _all_around(extra["title"], extra["categories"], info["width"], info["height"]):
        camera.projection = Projection.EQUIRECTANGULAR
    return View(
        id=f"commons:{page['pageid']}",
        camera=camera,
        width=width,
        height=height,
        remote_url=address,
        provenance=Provenance(
            source="commons",
            source_id=page["title"],
            url=info.get("descriptionurl"),
            license=licenses.parse(meta.get("LicenseShortName"), meta.get("LicenseUrl"), author),
            captured_at=captured,
            retrieved_at=datetime.now(UTC),
        ),
        extra={k: v for k, v in extra.items() if v not in (None, [])},
    )


def _list(http: Http, what: str, limit: int, params: dict) -> list[int]:
    """Page ids from one list query, following its continuation."""
    ids: list[int] = []
    more: dict = {}
    while len(ids) < limit:
        answer = http.json(API, _QUERY | {"list": what} | params | more)
        ids += [hit["pageid"] for hit in answer["query"][what] if hit.get("pageid")]
        more = answer.get("continue")
        if not more:
            break
    return ids[:limit]


def _pages(http: Http, which: dict) -> dict[int, dict]:
    """The pages an API query names or generates, with all we want to know, each remembered by itself."""
    pages: dict[int, dict] = {}
    more: dict | None = {}
    while more is not None:
        answer = http.json(API, _PROPS | which | more)
        for page in answer.get("query", {}).get("pages", []):
            first = pages.setdefault(page["pageid"], page)
            if first is not page:
                for key in ("imageinfo", "coordinates", "categories"):
                    first[key] = first.get(key, []) + page.get(key, [])
        more = answer.get("continue")
        if more and which.get("generator") and not {"iicontinue", "cocontinue", "clcontinue"} & more.keys():
            more = None  # these pages are complete; the rest would be further results
    for id, page in pages.items():
        http.remember(f"commons page {id}", page)
    return pages


def glance(
    http: Http, lat: float, lon: float, radius_m: float, words: str | None = None, page: int = 0
) -> list[View]:
    """50 pictures with everything about them for one request: the best for `words`, or taken in the radius.

    The nearest 50 would not do: at the Louvre they all stand within 27 m.
    """
    around = f"nearcoord:{max(10, radius_m):.0f}m,{lat},{lon} filetype:bitmap"
    which = {"generator": "search", "gsrsearch": words or around, "gsrnamespace": 6, "gsrlimit": 50}
    pages = _pages(http, which | ({"gsroffset": 50 * page} if page else {})).values()
    views = [to_view(p, "text" if words else "near") for p in sorted(pages, key=lambda p: p.get("index", 0))]
    return [v for v in views if v]


def details(http: Http, matched: dict[int, str]) -> list[View]:
    """Everything about pages by id and how each was found, 50 a request, the most the API gives strangers.

    Each page is remembered by itself, so another search that meets the same pictures asks only for new ones.
    """
    known = {id: page for id in matched if (page := http.recall(f"commons page {id}"))}
    missing = [id for id in matched if id not in known]
    for i in range(0, len(missing), 50):
        known |= _pages(http, {"pageids": "|".join(map(str, missing[i : i + 50]))})
    views = [to_view(known[id], how) for id, how in matched.items() if id in known]
    return [v for v in views if v]


def near(http: Http, lat: float, lon: float, radius_m: float, limit: int = 500) -> list[int]:
    """Pictures and videos with coordinates in the radius, nearest first."""
    where = {"gscoord": f"{lat}|{lon}", "gsradius": int(min(max(radius_m, 10), 10000)), "gsnamespace": 6}
    # A list of coordinates has no continuation, so one request asks for all of it.
    found = _list(http, "geosearch", limit, where | {"gsprimary": "all", "gslimit": min(limit, 500)})
    return list(dict.fromkeys(found))


def category(http: Http, name: str, limit: int = 200) -> list[int]:
    """Files in a category and its subcategories."""
    try:
        return text(http, f'deepcat:"{name}"', limit)
    except AgentMapError:  # refused for categories with too many branches
        return members(http, name, limit)


def members(http: Http, name: str, limit: int = 2000) -> list[int]:
    """Files directly in a category. This is no search, so it answers also when the search is too busy."""
    params = {
        "cmtitle": f"Category:{name}",
        "cmtype": "file",
        "cmprop": "ids",
        "cmlimit": min(limit, 500),
    }
    return _list(http, "categorymembers", limit, params)


def text(http: Http, words: str, limit: int = 50) -> list[int]:
    """Commons search, best match first. Takes its syntax: deepcat:, haswbstatement:, filetype:, "phrase"."""
    params = {"srsearch": words, "srnamespace": 6, "srlimit": min(limit, 500), "srprop": "", "srinfo": ""}
    return _list(http, "search", limit, params)


def search(http: Http, query: Query) -> list[View]:
    matched: dict[int, str] = {}
    if query.category:
        matched |= dict.fromkeys(category(http, query.category, query.limit), "category")
    if query.names:
        words = " OR ".join(f'"{n}"' for n in query.names)
        for id in text(http, words, query.limit):
            matched.setdefault(id, "text")
    return details(http, matched)
