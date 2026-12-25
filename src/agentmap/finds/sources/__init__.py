"""One module per archive. Each offers `search(http, query) -> list[View]`.

A source returns what the archive says and nothing more: unfetched `View`s with `remote_url`, licence and
provenance. `extra` uses these keys wherever the archive knows them:

    title, description   text as the archive gives it
    author               the maker as credited
    categories           list of names
    position_is          "camera" or "subject": what `camera.position` or `subject_position` rests on
    subject_position     [lat, lon] when the archive locates what is shown, not the camera
    matched              how the picture was found: "near", "category", "depicts", "text"
    small_url            a rendition of about 500 px for a first look, where there is one
    original_size        [width, height] when `remote_url` is a smaller rendition
    captured             the date as written, when it is not a full date ("circa 1937", "1960s")
    media                "photo" (default) or "video"; a video has `remote_url` and `duration_s`

A source raises `AgentMapError` when it cannot answer. It never returns an empty list for a failure.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class Query(BaseModel):
    """What to look for. Names carry the place in every known language; the local one often finds the most."""

    names: list[str] = Field(default_factory=list)
    context: list[str] = Field(default_factory=list, description="City or region names that disambiguate")
    lat: float | None = None
    lon: float | None = None
    radius_m: float = 300
    qid: str | None = Field(default=None, description="Wikidata id of the place")
    category: str | None = Field(default=None, description="Wikimedia Commons category of the place")
    years: tuple[int, int] | None = None
    limit: int = 50
