"""Internet Archive: openly licensed films, home movies and photo collections that anyone may upload to.

The licence of an item is what its uploader chose. Nobody checks it, so `license_basis` says so on every view.
A search costs one request, and each item it returns costs one more to learn its files, sizes and durations.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Literal
from urllib.parse import quote

from agentmap.core import AgentMapError, Camera, Provenance, View
from agentmap.finds import licenses
from agentmap.finds.http import Http

from . import Query, _fields

SEARCH = "https://archive.org/advancedsearch.php"
IIIF = "https://iiif.archive.org/image/iiif/3"
LICENSE_BASIS = "chosen by the uploader; the Internet Archive does not check it"

_OPEN = "licenseurl:(*creativecommons.org*) AND NOT licenseurl:(*-nd*)"
_MEDIA = {None: "movies OR image", "video": "movies", "photo": "image"}
_FIELDS = ["identifier", "title", "subject", "description"]
_ITEMS = 30  # Each is a request, a second apart.
_NAMED, _UNNAMED = 12, 4  # An album can hold hundreds of files. Those named after the place count for more.
_VIDEO = (".mp4", ".m4v", ".webm", ".ogv", ".mov")
_PHOTO = (".jpg", ".jpeg", ".png")
_ALTERED = re.compile(
    r"colou?ri[sz]ed|in colou?r!|de-?oldify|upscal|\bAI[ -](enhanced|restored|generated)", re.I
)


def _any(names: list[str]) -> str:
    return "(" + " OR ".join('"' + n.replace('"', " ").strip() + '"' for n in names) + ")"


def _expression(query: Query, open_only: bool, media: str) -> str:
    names = _any(query.names)
    parts = [f"(title:{names} OR subject:{names} OR description:{names})", f"mediatype:({media})"]
    if query.context:
        parts.append(_any(query.context))
    if open_only:
        parts.append(_OPEN)
    if query.years:
        first, last = query.years
        parts.append(f"(date:[{first}-01-01 TO {last}-12-31] OR (*:* AND NOT date:[* TO *]))")
    return " AND ".join(parts)


def _names_place(value: str | list[str] | None, names: list[str]) -> bool:
    said = (_fields.text(value) or "").casefold()
    return any(n.casefold() in said for n in names)


def _closeness(item: dict, names: list[str]) -> int:
    """The archive does not rank by relevance: a title about the place comes before a passing mention."""
    return next((i for i, f in enumerate(_FIELDS[1:]) if _names_place(item.get(f), names)), len(_FIELDS))


def _seconds(length: str | None) -> float | None:
    """Lengths come as "902.47" or as "15:02"."""
    if not re.fullmatch(r"[\d:.]+", length or ""):
        return None
    total = 0.0
    for part in length.split(":"):
        total = total * 60 + float(part or 0)
    return total or None


def _best_files(files: list[dict], endings: tuple[str, ...]) -> list[dict]:
    """One file for each original: the tallest version, and the smallest of those that are equally tall."""
    best: dict[str, dict] = {}
    for f in files:
        name = f["name"]
        thumb = f.get("format") in ("JPEG Thumb", "Thumbnail", "Item Tile")
        if thumb or f.get("private") or not name.lower().endswith(endings):
            continue
        original = f.get("original") or name

        def rank(x: dict) -> tuple[int, int]:
            return -int(x.get("height") or 0), int(x.get("size") or 0)

        if original not in best or rank(f) < rank(best[original]):
            best[original] = f
    return list(best.values())


def to_views(item: dict, names: list[str]) -> list[View]:
    """The pictures or clips of one item, given its answer from the metadata service."""
    meta = item.get("metadata") or {}
    if not meta or meta.get("access-restricted-item"):
        return []
    video = meta.get("mediatype") == "movies"
    found = _best_files(item.get("files") or [], _VIDEO if video else _PHOTO)
    named = [f for f in found if _names_place(f["name"], names)]
    return [_view(meta, f, len(found), video) for f in named[:_NAMED] or found[:_UNNAMED]]


def _same_day(written: str | None, uploaded: str | None) -> bool:
    day, added = _fields.when(written), _fields.when((uploaded or "")[:10])
    return bool(day and added and abs((added - day).days) <= 1)


def _view(meta: dict, file: dict, siblings: int, video: bool) -> View:
    item, name = meta["identifier"], file["name"]
    title, author = _fields.text(meta.get("title")), _fields.text(meta.get("creator"))
    written, about = _fields.text(meta.get("date")), _fields.text(meta.get("description"))
    subject = _fields.text(meta.get("subject"))
    uploaded = _fields.text(meta.get("addeddate") or meta.get("publicdate"))
    if _same_day(written, uploaded):
        written = None  # filled in with the upload; it does not say when the picture was taken
    original = f"https://archive.org/download/{item}/{quote(name)}"
    picture = f"{IIIF}/{quote(f'{item}/{name}', safe='')}/full"
    size = (
        (int(file.get("width") or 0) or None, int(file.get("height") or 0) or None) if video else (None, None)
    )
    license = licenses.parse(None, _fields.text(meta.get("licenseurl")), author)
    usable = licenses.is_open(license)
    return View(
        id=f"internet_archive:{item}"
        + (f":{hashlib.sha256(name.encode()).hexdigest()[:8]}" if siblings > 1 else ""),
        camera=Camera(),
        width=size[0],
        height=size[1],
        remote_url=(original if video else f"{picture}/!1920,1920/0/default.jpg") if usable else None,
        provenance=Provenance(
            source="internet_archive",
            source_id=f"{item}/{name}",
            url=f"https://archive.org/details/{item}",
            license=license,
            captured_at=_fields.when(written),
            retrieved_at=datetime.now(UTC),
        ),
        extra=_fields.known(
            {
                "title": f"{title}: {name}" if siblings > 1 else title,
                "description": about,
                "author": author,
                "categories": [s.strip() for s in re.split(r"[;,]", subject or "") if s.strip()],
                "matched": "text",
                "captured": written,
                "license_basis": LICENSE_BASIS if meta.get("licenseurl") else None,
                "rights": _fields.text(meta.get("rights")),
                # Machine-made colour and detail is not evidence of how a place looked.
                "altered": bool(_ALTERED.search(f"{title} {about} {subject}")) or None,
                "original_url": original if usable else None,
                "small_url": f"{picture}/!500,500/0/default.jpg" if usable and not video else None,
                "media": "video" if video else "photo",
                "duration_s": _seconds(file.get("length")) if video else None,
                "bytes": int(file.get("size") or 0) or None,
            }
        ),
    )


def search(
    http: Http,
    query: Query,
    *,
    media: Literal["photo", "video"] | None = None,
    open_only: bool = True,
    each: Callable[[list[View]], None] = lambda views: None,
) -> list[View]:
    """Items that name the place in their title, subject or description, of both media unless one is asked for.

    Most of the archive has no licence that allows adaptation. Those items are left out, or with
    `open_only=False` returned as links: a `provenance.url` to look at, and no `remote_url` to fetch.
    `each` gets the views of every item as soon as they are read, which takes about a second per item.
    When the archive stops answering halfway, the views read so far are returned.
    """
    if not query.names:
        return []
    found = http.json(
        SEARCH,
        {"q": _expression(query, open_only, _MEDIA[media]), "fl[]": _FIELDS, "rows": 200, "output": "json"},
    )
    if "response" not in found:
        raise AgentMapError("archive.org did not understand the search")
    items = sorted(found["response"]["docs"], key=lambda d: _closeness(d, query.names))
    views: list[View] = []
    for doc in items[:_ITEMS]:
        try:
            new = to_views(http.json(f"https://archive.org/metadata/{doc['identifier']}"), query.names)
            views += new
            each(new)
        except AgentMapError:
            if not views:
                raise
            break
        if len(views) >= query.limit:
            break
    return views[: query.limit]
