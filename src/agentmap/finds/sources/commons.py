"""Wikimedia Commons: by location, by the place's category, by what a picture depicts, and by text."""

from __future__ import annotations

import html
import re
from datetime import UTC, datetime

from agentmap.core import Camera, LatLon, Provenance, View
from agentmap.finds import licenses
from agentmap.finds.http import Http

from . import Query

API = "https://commons.wikimedia.org/w/api.php"
_PROPS = {
    "action": "query",
    "format": "json",
    "formatversion": 2,
    "prop": "imageinfo|coordinates|categories",
    "iiprop": "url|size|mime|extmetadata|sha1|mediatype",
    "iiurlwidth": 1920,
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
    return None, text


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
    return View(
        id=f"commons:{page['pageid']}",
        camera=camera,
        width=info["width"] if video else info.get("thumbwidth") or info["width"],
        height=info["height"] if video else info.get("thumbheight") or info["height"],
        remote_url=info["url"] if video else info.get("thumburl") or info["url"],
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


def _run(http: Http, generator: dict, matched: str, limit: int) -> list[View]:
    """Page through a generator, 50 pictures a request, following the API's own continuation."""
    pages: dict[int, dict] = {}
    params = _PROPS | generator
    for _ in range(-(-limit // 50) * 3):
        answer = http.json(API, params)
        for page in answer.get("query", {}).get("pages", []):
            known = pages.setdefault(page.get("pageid", 0), page)
            for key in ("imageinfo", "coordinates", "categories"):
                if page.get(key):
                    known[key] = page[key]
        if "continue" not in answer or ("batchcomplete" in answer and len(pages) >= limit):
            break
        params = _PROPS | generator | answer["continue"]
    views = [to_view(p, matched) for p in pages.values()]
    return [v for v in views if v][:limit]


def near(http: Http, lat: float, lon: float, radius_m: float, limit: int = 200) -> list[View]:
    return _run(
        http,
        {
            "generator": "geosearch",
            "ggscoord": f"{lat}|{lon}",
            "ggsradius": int(min(max(radius_m, 10), 10000)),
            "ggsnamespace": 6,
            "ggslimit": 50,
            "ggsprimary": "all",
        }
        | ({"ggslimit": min(limit, 500)} if limit > 50 else {}),
        "near",
        limit,
    )


def category(http: Http, name: str, limit: int = 200) -> list[View]:
    generator = {"generator": "categorymembers", "gcmtitle": f"Category:{name}", "gcmtype": "file"}
    return _run(http, generator | {"gcmlimit": 50}, "category", limit)


def text(http: Http, words: str, limit: int = 50, matched: str = "text") -> list[View]:
    generator = {"generator": "search", "gsrsearch": words, "gsrnamespace": 6, "gsrlimit": 50}
    return _run(http, generator, matched, limit)


def search(http: Http, query: Query) -> list[View]:
    found: dict[str, View] = {}
    if query.category:
        for v in category(http, query.category, query.limit):
            found.setdefault(v.id, v)
    if query.qid:
        for v in text(http, f"haswbstatement:P180={query.qid}", query.limit, "depicts"):
            found.setdefault(v.id, v)
    if query.names:
        words = " OR ".join(f'"{n}"' for n in query.names)
        for v in text(http, words, query.limit):
            found.setdefault(v.id, v)
    return list(found.values())
