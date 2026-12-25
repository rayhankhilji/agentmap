"""Library of Congress: prints and photographs, strongest from 1850 to 1940, and early films.

Its rights statements are observations, not licences. "No known restrictions on publication" without a
reservation is passed on as usable, under an id of its own. Everything else, films without any statement
included, stays unknown, with the words of the Library in `rights`.

The Library also gives coordinates. They are those of the city, identical for every picture of Paris, so they
are left out: a position that is off by kilometres would pass for one that is not.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime

from agentmap.core import Camera, License, Provenance, View
from agentmap.finds.http import Http

from . import Query, _fields

SITE = "https://www.loc.gov"
_CLEAR = re.compile(r"no known (?:copyright )?restrictions? on (?:publication|reproduction|use)", re.I)
_BUT = re.compile(r"in the u\.?s|elsewhere|may be restricted|might be restricted|copied from", re.I)
_RENDITION = re.compile(r"^(?P<url>[^#]+)#h=(?P<h>\d+)&w=(?P<w>\d+)$")
_IIIF = re.compile(r"^(?P<base>.+/iiif/[^/]+)/full/pct:(?P<pct>[\d.]+)/0/default\.jpg$")


def rights(statement: str | None, credit: str | None = None) -> License:
    if statement and _CLEAR.search(statement) and not _BUT.search(statement):
        return License(
            id="LoC-no-known-restrictions",
            url="https://www.loc.gov/rr/print/195_copr.html",
            attribution=credit,
            commercial=True,
            derivatives=True,
        )
    return License(id="unknown", attribution=credit)


def _pictures(urls: list[str]) -> dict | None:
    """The largest rendition up to 1920 px, one of about 500 px, and the original where its address is known."""
    sizes = [m.groupdict() for m in map(_RENDITION.match, urls) if m]
    if not sizes:
        return None
    sizes = sorted(
        ({"url": s["url"], "w": int(s["w"]), "h": int(s["h"])} for s in sizes), key=lambda s: s["w"]
    )
    big, small = sizes[-1], next((s for s in sizes if max(s["w"], s["h"]) >= 450), sizes[-1])
    iiif = _IIIF.match(big["url"])
    if iiif:
        full = [round(big[k] * 100 / float(iiif["pct"])) for k in "wh"]
        scale = min(1, 1920 / max(full))
        return {
            "remote_url": f"{iiif['base']}/full/!1920,1920/0/default.jpg" if scale < 1 else big["url"],
            "size": [round(n * scale) for n in full],
            "small_url": small["url"],
            "original_size": full,
        }
    # Beside every "...v.jpg" or "...r.jpg" of the prints division lies the scan itself, "...u.tif".
    scan = re.sub(r"/service/(pnp/.+)[rv]\.jpg$", r"/master/\1u.tif", big["url"])
    return {
        "remote_url": big["url"],
        "size": [big["w"], big["h"]],
        "small_url": small["url"],
        "original_url": scan if scan != big["url"] else None,
    }


def to_view(result: dict) -> View | None:
    """A picture or a film. None for books and interviews, and for what the Library shows only on its premises
    or does not offer for download."""
    if {"book", "personal narrative"} & set(result.get("original_format") or []):
        return None
    item = result.get("item") or {}
    films = [r for r in result.get("resources") or [] if r.get("video") and not r.get("download_restricted")]
    film = films[0] if films else None
    picture = None if film else _pictures(result.get("image_url") or [])
    if result.get("access_restricted") or not (film or picture):
        return None
    makers = [c["title"] for c in item.get("creators") or [] if isinstance(c, dict) and c.get("title")]
    author = _fields.text(makers or item.get("contributors"))
    written = _fields.text(item.get("date") or result.get("date"))
    statement = _fields.text(item.get("rights_advisory") or item.get("rights_information"))
    number = result["id"].rstrip("/").rsplit("/", 1)[-1]
    if film:
        size = [film.get("width"), film.get("height")]
        media = {"media": "video", "duration_s": film.get("duration")}
        remote = film["video"]
    else:
        size, remote = picture.pop("size"), picture.pop("remote_url")
        media = picture | {"media": "photo", "pictures_in_item": len(result.get("resources") or [])}
    return View(
        id=f"loc:{number}",
        camera=Camera(),
        width=size[0],
        height=size[1],
        remote_url=remote,
        provenance=Provenance(
            source="loc",
            source_id=number,
            url=f"{SITE}/item/{number}/",
            license=rights(statement, "; ".join(filter(None, [author, "Library of Congress"]))),
            captured_at=_fields.when(written),
            retrieved_at=datetime.now(UTC),
        ),
        extra=_fields.known(
            {
                "title": _fields.text(result.get("title")),
                "description": _fields.text(item.get("summary") or item.get("notes")),
                "author": author,
                "categories": item.get("subjects") or item.get("subject_headings"),
                "matched": "text",
                "captured": written,
                "rights": statement,
                "license_basis": "statement by the Library of Congress" if statement else None,
            }
            | media
        ),
    )


def _ask(http: Http, part: str, words: str, query: Query, **more) -> list[View]:
    params = {"q": words, "fo": "json", "at": "results,pagination", "c": 50 if query.limit <= 50 else 100}
    if query.years:
        params["dates"] = "{}/{}".format(*query.years)
    found = http.json(f"{SITE}/{part}/", params | more)
    return [v for v in map(to_view, found.get("results") or []) if v]


def search(http: Http, query: Query) -> list[View]:
    """Pictures for each name, then early films. The catalogue is in Latin script and matches every word."""
    where = query.context[0] if query.context else ""
    latin = [n for n in query.names if re.search(r"[A-Za-z]", n)][:3]
    asked = [n if where.casefold() in n.casefold() else f"{n} {where}" for n in latin]
    found: dict[str, View] = {}
    for words in asked:
        for v in _ask(http, "photos", words, query):
            found.setdefault(v.id, v)
        if len(found) >= query.limit:
            break
    views = list(found.values())[: query.limit]
    if asked:
        views += _ask(http, "film-and-videos", asked[0], query, fa="partof:national screening room")
    return views
