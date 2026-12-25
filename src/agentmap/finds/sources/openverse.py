"""Openverse: one index over Flickr, museums and other collections of openly licensed pictures.

Anonymous use is a few searches a day, so a search is exactly one request. A free registration raises that:
put its id and secret in OPENVERSE_CLIENT_ID and OPENVERSE_CLIENT_SECRET. Openverse does not know when a
picture was taken; `provenance.url` leads to the page that may.
"""

from __future__ import annotations

import os
import time
from datetime import UTC, datetime

from agentmap.core import AgentMapError, Camera, Provenance, View
from agentmap.core.http import client
from agentmap.finds import licenses
from agentmap.finds.http import Http

from . import Query, _fields

API = "https://api.openverse.org/v1"
_tokens: dict[str, tuple[str, float]] = {}


def _token() -> str | None:
    """A bearer token for the registration in the environment, kept in memory until shortly before it ends."""
    who, secret = os.environ.get("OPENVERSE_CLIENT_ID"), os.environ.get("OPENVERSE_CLIENT_SECRET")
    if not who or not secret:
        return None
    token, ends = _tokens.get(who, ("", 0.0))
    if time.time() > ends:
        form = {"grant_type": "client_credentials", "client_id": who, "client_secret": secret}
        with client() as web:  # Not through the cache: it would leave the token on the disk.
            reply = web.post(f"{API}/auth_tokens/token/", data=form)
        answer = reply.json() if reply.status_code == 200 else {}
        token = answer.get("access_token")
        if not token:
            raise AgentMapError("Openverse did not accept OPENVERSE_CLIENT_ID and OPENVERSE_CLIENT_SECRET")
        _tokens[who] = (token, time.time() + answer.get("expires_in", 0) - 60)
    return token


def _words(query: Query) -> str:
    """Any of the names, and the first context word. The service takes 200 characters."""
    where = f" {query.context[0]}" if query.context else ""
    names: list[str] = []
    for name in query.names:
        if len(" | ".join([*names, f'"{name}"'])) + len(where) + 2 <= 200:
            names.append(f'"{name}"')
    return f"({' | '.join(names)}){where}"


def to_view(result: dict) -> View | None:
    if not result.get("url"):
        return None
    # The two marks are named "cc0" and "pdm"; everything else is the code of a Creative Commons licence.
    code, version = result.get("license") or "", result.get("license_version") or ""
    name = {"cc0": "CC0", "pdm": "Public domain"}.get(code, f"CC {code.upper()} {version}")
    author = result.get("creator")
    return View(
        id=f"openverse:{result['id']}",
        camera=Camera(),
        width=result.get("width"),
        height=result.get("height"),
        remote_url=result["url"],
        provenance=Provenance(
            source="openverse",
            source_id=result["id"],
            url=result.get("foreign_landing_url"),
            license=licenses.parse(name, result.get("license_url"), author),
            retrieved_at=datetime.now(UTC),
        ),
        extra=_fields.known(
            {
                "title": _fields.text(result.get("title")),
                "author": author,
                # A tag with an accuracy was guessed by a machine, not written by a person.
                "categories": [t["name"] for t in result.get("tags") or [] if t.get("accuracy") is None],
                "matched": "text",
                "collection": result.get("source"),
                "small_url": result.get("thumbnail"),
                "media": "photo",
            }
        ),
    )


def search(http: Http, query: Query) -> list[View]:
    """One page of pictures that may be adapted. Wikimedia Commons is left out: it is searched directly."""
    if not query.names:
        return []
    token = _token()
    params = {
        "q": _words(query),
        "license_type": "modification",
        "excluded_source": "wikimedia",
        "page_size": min(query.limit, 50 if token else 20),
    }
    auth = {"headers": {"Authorization": f"Bearer {token}"}} if token else {}
    found = http.json(f"{API}/images/", params, **auth)
    return [v for v in map(to_view, found.get("results") or []) if v]
