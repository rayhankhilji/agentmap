"""K-samsök: photographs in Swedish museums and archives, one index kept by the National Heritage Board.

Richest for Sweden, and full of what Swedes photographed abroad since the 1860s. Texts are in Swedish, so the
Swedish name of a place finds the most: "Louvren" rather than "Louvre".
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from datetime import UTC, datetime

from agentmap.core import AgentMapError, Camera, License, Provenance, View
from agentmap.finds import licenses
from agentmap.finds.http import Http

from . import Query, _fields

API = "https://kulturarvsdata.se/ksamsok/api"
_P = "{http://kulturarvsdata.se/presentation#}"


def _license(image: ET.Element, credit: str | None) -> License:
    """Sources write one licence as an address with or without a version, or as "License#by-sa"."""
    urls = [e.text or "" for e in image if e.tag in (f"{_P}mediaLicense", f"{_P}mediaLicenseUrl")]
    for url in urls:
        if re.search(r"creativecommons\.org/(licenses/by|publicdomain/)", url):
            return licenses.parse(None, url, credit)
    code = " ".join(urls).lower()
    if "pdmark" in code or "licenses/mark" in code:
        return licenses.parse(None, "https://creativecommons.org/publicdomain/mark/1.0/", credit)
    named = re.search(r"license#(cc0|by(?:-nc)?(?:-nd|-sa)?)\b", code)
    if named:
        return licenses.parse("CC0" if named[1] == "cc0" else f"CC {named[1]}", None, credit)
    if "#inc" in code or "/inc/" in code:
        return License(id="InC", url="http://rightsstatements.org/vocab/InC/1.0/", attribution=credit)
    return License(id="unknown", attribution=credit)


def to_view(item: ET.Element, matched: str) -> View | None:
    def said(tag: str, within: ET.Element = item) -> str | None:
        return _fields.text([e.text for e in within.iter(_P + tag) if e.text and e.text.strip()])

    image = item.find(f"{_P}image")
    address = said("entityUri")
    if image is None or not address:
        return None
    sources = {e.get("type"): (e.text or "").strip() for e in image.iter(f"{_P}src")}
    largest = sources.get("highres") or ""
    scan = largest.lower().endswith((".tif", ".tiff"))
    remote = ("" if scan else largest) or sources.get("lowres") or sources.get("thumbnail")
    if not remote:
        return None
    author = said("byline", image) or said("copyright", image)
    keeper, written = said("organization"), said("timeLabel")
    where = next((e.text for e in item.iter() if e.tag.endswith("}coordinates") and e.text), "")
    point = re.match(r"\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)", where)
    number = address.split("kulturarvsdata.se/")[-1]
    return View(
        id=f"ksamsok:{number}",
        camera=Camera(),
        remote_url=remote,
        provenance=Provenance(
            source="ksamsok",
            source_id=number,
            url=address,
            license=_license(image, "; ".join(filter(None, [author, keeper])) or None),
            captured_at=_fields.when(written),
            retrieved_at=datetime.now(UTC),
        ),
        extra=_fields.known(
            {
                "title": said("itemLabel"),
                "description": said("description"),
                "author": author,
                "categories": [e.text for e in item.iter(f"{_P}tag") if e.text],
                "matched": matched,
                "captured": written,
                "position_is": "subject" if point else None,
                "subject_position": [float(point[2]), float(point[1])] if point else None,
                "small_url": sources.get("lowres"),
                # DigitaltMuseum, which holds most of them, serves the full scan under the same address.
                "original_url": re.sub(r"(ems\.dimu\.org/.+dimension=)\w+", r"\1max", largest),
                "media": "photo",
            }
        ),
    )


def _ask(http: Http, condition: str, matched: str, count: int) -> list[View]:
    params = {
        "method": "search",
        "query": f'{condition} and itemType="foto" and thumbnailExists=j',
        "hitsPerPage": min(count, 500),
        "recordSchema": "presentation",
    }
    try:
        answer = ET.fromstring(http.bytes(API, params))
    except ET.ParseError as e:
        raise AgentMapError("kulturarvsdata.se did not answer with XML") from e
    if answer.find("totalHits") is None:
        raise AgentMapError(f"kulturarvsdata.se answered: {_fields.text(' '.join(answer.itertext()))}")
    views = [to_view(i, matched) for i in answer.iter(f"{_P}item")]
    return [v for v in views if v]


def _all_words(name: str) -> str:
    """The index takes a phrase as any of its words, so each word becomes a condition of its own."""
    return "(" + " and ".join(f'text="{w}"' for w in re.findall(r"[\w-]+", name)) + ")"


def search(http: Http, query: Query) -> list[View]:
    """Photographs that name the place, then ones located near it. Those that may be adapted come first."""
    found: dict[str, View] = {}
    if query.names:
        named = "(" + " or ".join(map(_all_words, query.names)) + ")"
        where = f" and {_all_words(query.context[0])}" if query.context else ""
        for v in _ask(http, named + where, "text", 2 * query.limit):
            found.setdefault(v.id, v)
    if query.lat is not None and query.lon is not None:
        dy = query.radius_m / 111_320
        dx = dy / max(0.01, math.cos(math.radians(query.lat)))
        w, s, e, n = query.lon - dx, query.lat - dy, query.lon + dx, query.lat + dy
        box = f'boundingBox=/WGS84 "{w:.6f} {s:.6f} {e:.6f} {n:.6f}"'
        for v in _ask(http, box, "near", 2 * query.limit):
            found.setdefault(v.id, v)
    views = [v for v in found.values() if _fields.in_years(v.extra.get("captured"), query.years)]
    return sorted(views, key=lambda v: not licenses.is_open(v.provenance.license))[: query.limit]
