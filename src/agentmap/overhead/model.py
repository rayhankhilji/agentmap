"""What a source of pictures from above is, and what a picture from above says about itself.

`catalog/*.json` holds one list of `Source` per region. A source is in there only after somebody read its terms
at the publisher and saw a real picture come back; `terms.quote` and `tests` are the traces of both.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from agentmap.core import Gap, License, View


class Terms(BaseModel):
    """What the publisher allows, as read at the publisher and not at a third party."""

    model_config = ConfigDict(extra="forbid")

    url: str = Field(description="page or document that states the terms")
    quote: str = Field(
        description="the deciding sentence, verbatim, in its original language, under 300 signs"
    )
    read: date
    store: bool | None = Field(description="may pictures be kept and passed on; None if the terms do not say")
    service: str | None = Field(
        default=None, description="limits on the service rather than the data: rates, bulk use, fair use"
    )


class Grid(BaseModel):
    """A tile pyramid that is not the usual web one."""

    model_config = ConfigDict(extra="forbid")

    epsg: int
    origin: tuple[float, float] = Field(description="x, y of the top left corner of tile 0,0")
    resolutions: list[float] = Field(description="units of the CRS per pixel, by level, coarse to fine")
    levels: list[str] | None = Field(default=None, description="names of the levels if not 0, 1, 2 ...")
    tile: int = 256


class Access(BaseModel):
    """How a picture is asked for.

    wms            url, layer, format, epsg, version, style
    tiles          url with {z} {x} {y}, or {-y} for rows counted from the south; `grid` if not web mercator
    arcgis_image   url of an ImageServer (exportImage)
    arcgis_map     url of a MapServer (export); `layer` as 'show:0' if needed
    cog            url of one cloud-optimised GeoTIFF
    stac           url of a STAC API or static collection; `collection`, `asset`
    custom         `reader` names a function in readers.py
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["wms", "tiles", "arcgis_image", "arcgis_map", "cog", "stac", "custom"]
    url: str
    layer: str | None = None
    style: str = ""
    version: str = "1.3.0"
    format: str = "image/jpeg"
    epsg: int = 3857
    max_px: int = Field(default=2048, description="largest side of one answer")
    min_zoom: int = 0
    max_zoom: int | None = Field(default=None, description="deepest level with pictures of its own")
    tile: int = Field(default=256, description="pixels per tile side")
    grid: Grid | None = None
    collection: str | None = None
    asset: str | None = None
    reader: str | None = None
    clip: bool = Field(
        default=False, description="a drawn map surrounds the picture: nothing outside `area` counts"
    )
    paints_gaps: bool = Field(default=True, description="flat white or black can mean 'nothing here'")
    params: dict[str, str] = Field(default_factory=dict, description="further parameters of every request")
    headers: dict[str, str] = Field(default_factory=dict)


class DateLookup(BaseModel):
    """A way to ask on which day the picture at one point was taken."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["wfs", "wms_info", "arcgis_query", "arcgis_identify"]
    url: str
    layer: str | None = None
    field: str = Field(description="property that holds the date")
    gsd_field: str | None = Field(default=None, description="property that holds metres per pixel")
    gsd_scale: float = Field(default=1.0, description="multiplies gsd_field to give metres")
    epsg: int = 4326
    params: dict[str, str] = Field(default_factory=dict)


class Edition(BaseModel):
    """The same place in another year, from the same publisher and in the same way."""

    model_config = ConfigDict(extra="forbid")

    captured: str = Field(description="'1949', '2018-06' or '1950/1965'")
    layer: str | None = Field(default=None, description="replaces access.layer")
    url: str | None = Field(default=None, description="replaces access.url")
    params: dict[str, str] = Field(default_factory=dict)
    gsd_m: float | None = None
    max_zoom: int | None = None
    bands: Literal["rgb", "grey", "cir"] | None = None


class Source(BaseModel):
    """One open picture from above, usually covering a country, a state or a city."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$", description="short and stable: 'fr-ign-bdortho'")
    name: str
    publisher: str
    area: list[str] | dict[str, Any] = Field(
        description="ISO 3166 codes ('FR', 'DE-BY'), or a GeoJSON geometry in lon, lat; as true as is known"
    )
    gsd_m: float = Field(gt=0, description="metres per pixel as flown and published, never the zoom level")
    captured: str | None = Field(default=None, description="'2023', '2021/2024': when the area was flown")
    bands: Literal["rgb", "grey", "cir", "relief"] = Field(
        default="rgb", description="cir: near infrared as red; relief: a drawing of heights, not a photograph"
    )
    kind: Literal["aerial", "satellite", "drone"] = "aerial"
    true_ortho: bool | None = Field(default=None, description="True: buildings do not lean")
    license: License
    terms: Terms
    access: Access
    dates: DateLookup | None = None
    editions: list[Edition] = Field(default_factory=list, description="other years, newest first")
    tests: list[tuple[float, float]] = Field(
        min_length=1, description="lat, lon of places where a real picture came back; make them built-up"
    )
    notes: str | None = Field(default=None, description="what someone relying on it must know")
    waits_for: str | None = Field(default=None, description="why it is not in use yet; None: it is")
    shift_m: tuple[float, float] | None = Field(
        default=None,
        description="measured: metres east and north by which its pictures lie off; taken out on reading",
    )
    position_error_m: float | None = Field(default=None, description="what is left after that")


class Offer(BaseModel):
    """A picture that exists at a place, not fetched yet."""

    source: str = Field(description="pass it as `source` to get this one")
    name: str
    gsd_m: float = Field(description="metres per pixel as published")
    captured: str | None = None
    bands: str = "rgb"
    license: str
    commercial: bool | None = None


class Above(BaseModel):
    """One picture from above."""

    # First, so that nobody reads through everything else before learning that the picture shows too little.
    gaps: list[Gap] = Field(default_factory=list)
    preview: str | None = None
    id: str | None = Field(default=None, description="this view; accepted wherever a place is")
    lat: float | None = Field(default=None, description="the place in the middle of the picture")
    lon: float | None = None
    camera_lat: float | None = Field(
        default=None, description="where the camera hangs, if not above the place"
    )
    camera_lon: float | None = None
    height_m: float | None = Field(default=None, description="of the camera above the ground at the place")
    heading: float | None = None
    pitch: float | None = None
    hfov: float | None = None
    width_m: float | None = Field(default=None, description="from the left to the right edge at the place")
    depth_m: float | None = Field(
        default=None, description="from the top to the bottom edge, straight down only"
    )
    position_error_m: float | None = Field(
        default=None,
        description="how far a point may lie off, measured here; None: as the publisher surveyed it",
    )
    evidence: str | None = Field(
        default=None,
        description="same picture in classes: white seen from above, grey painted wall, black sky",
    )
    gsd_m: float | None = Field(default=None, description="metres per pixel as published by the source")
    captured: str | None = Field(default=None, description="day or period of the flight")
    captured_at: datetime | None = Field(default=None, description="only where the hour is known")
    source: str | None = None
    license: str | None = None
    commercial: bool | None = Field(
        default=None, description="may everything in it be used commercially; None: a licence does not say"
    )
    attribution: str | None = None
    others: list[Offer] = Field(
        default_factory=list, description="other pictures of this place that show something at this width"
    )


class Flight(BaseModel):
    """Views along a path or around a place, in order."""

    count: int
    preview: list[str] = Field(default_factory=list, description="numbered contact sheets")
    folder: str | None = None
    source: str | None = None
    captured: str | None = None
    gsd_m: float | None = None
    commercial: bool | None = Field(
        default=None, description="may everything in it be used commercially; None: a licence does not say"
    )
    licenses: list[str] = Field(default_factory=list, description="everything that must be credited")
    gaps: list[Gap] = Field(default_factory=list)
    views: list[View] = Field(default_factory=list)


class CityBlock(BaseModel):
    """A piece of a published 3D city as one file."""

    path: str = Field(description=".glb in metres, y up, x east, -z north, zero at `lat`, `lon`, `alt_m`")
    lat: float
    lon: float
    alt_m: float = Field(description="above the WGS84 ellipsoid")
    half_m: float
    triangles: int
    textured: bool
    captured: str | None = None
    source: str
    license: str
    commercial: bool | None = Field(
        default=None, description="may everything in it be used commercially; None: a licence does not say"
    )
    share_alike: bool | None = Field(
        default=None, description="must what is made from it carry the same licence"
    )
    attribution: str | None = None
    conditions: str | None = Field(default=None, description="what the publisher asks for besides the credit")
    others: list[str] = Field(default_factory=list)
    gaps: list[Gap] = Field(default_factory=list)
