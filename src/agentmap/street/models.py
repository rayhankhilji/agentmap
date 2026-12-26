"""What the functions of this area return. Kept apart from them, because this is all a tool list needs."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field

from agentmap.core import Gap, LatLon, View

Side = Literal["left", "right", "ahead", "back"]


class Way(BaseModel):
    """A direction in which there is a next picture."""

    heading: float
    id: str = Field(description="the picture there")
    distance_m: float = Field(description="to that picture")
    reaches_m: float = Field(description="how far pictures continue this way, followed up to 300 m")
    street: str | None = None


class OtherDate(BaseModel):
    date: str
    id: str


class Look(BaseModel):
    """One picture and where it leaves you."""

    preview: str | None = None
    id: str | None = Field(default=None, description="this view; accepted wherever a place is")
    lat: float | None = None
    lon: float | None = None
    position_error_m: float | None = None
    heading: float | None = None
    heading_error_deg: float | None = Field(default=None, description="if worked out from the drive")
    pitch: float | None = None
    hfov: float | None = None
    street: str | None = None
    captured_at: datetime | None = None
    asked_distance_m: float | None = Field(default=None, description="from the place asked for to the camera")
    moved_m: float | None = None
    moved_heading: float | None = Field(default=None, description="from start to end of the move")
    target_visible: bool | None = Field(
        default=None,
        description="False: something hides it; null: partly hidden (a tower behind houses) or not checked, see `gaps`",
    )
    below_street: str | None = Field(default=None, description="if the camera seems to be in an underpass")
    camera_car: str | None = Field(default=None, description="what was done to leave it out")
    usable: list[float] | None = Field(
        default=None, description="part without the camera car: left, top, right, bottom, 0 to 1"
    )
    wall_m: float | None = Field(default=None, description="to the mapped building straight ahead")
    finest_hfov: float | None = Field(
        default=None, description="a narrower view than this magnifies without showing more"
    )
    ways: list[Way] = Field(default_factory=list)
    other_dates: list[OtherDate] = Field(default_factory=list, description="pictures from this same spot")
    source: str | None = None
    license: str | None = None
    attribution: str | None = None
    gaps: list[Gap] = Field(default_factory=list)


class SourceCoverage(BaseModel):
    source: str
    pictures: int
    panoramas: int = 0
    first: date | None = None
    last: date | None = None
    problem: str | None = None


class Drive(BaseModel):
    """Pictures of one day and camera: what a walk can be made of."""

    source: str
    date: str
    camera: str
    pictures: int
    panorama: bool
    px_per_degree: float | None = None
    spacing_m: float | None = Field(default=None, description="median distance between neighbours")


class Coverage(BaseModel):
    pictures: int
    panoramas: int
    streets_covered: float | None = Field(
        default=None, description="share of the mapped street length with a picture within 15 m"
    )
    sources: list[SourceCoverage]
    drives: list[Drive] = Field(description="best resolution first")
    gaps: list[Gap] = Field(default_factory=list)


class Views(BaseModel):
    """Pictures in the workspace, with everything known about each."""

    count: int
    preview: list[str] = Field(default_factory=list, description="numbered contact sheets")
    folder: str | None = None
    index: str | None = Field(
        default=None, description="table of the views in order: file, place, direction, date, credit"
    )
    licenses: dict[str, int] = Field(default_factory=dict)
    gaps: list[Gap] = Field(default_factory=list)
    views: list[View] = Field(default_factory=list)


class Walk(Views):
    street: str | None = Field(default=None, description="as mapped, which can differ from the name given")
    length_m: float = 0
    route: list[LatLon] = Field(default_factory=list)


class Angles(Views):
    seen_by: int = Field(default=0, description="pictures that see the target by geometry, before selection")
    blocked: int = Field(
        default=0, description="of those compared, pictures that show something in front of it"
    )
    facade: list[LatLon] = Field(default_factory=list, description="left and right end, seen from outside")
    facade_width_m: float | None = None
    rectified: list[View] = Field(default_factory=list)


class StreetSides(BaseModel):
    street: str
    length_m: int = Field(description="within the area")
    left_shown: float | None = Field(description="share of the buildings on the left that a picture shows")
    right_shown: float | None


class Streets(Views):
    index: str | None = Field(
        default=None, description="CSV: street, side, metres, building, picture, label, or why none"
    )
    shown: float | None = Field(
        default=None, description="share of the street sides with buildings that a picture shows"
    )
    radius_m: float | None = None
    labels: dict[str, int] = Field(default_factory=dict, description="rows of the index by label")
    streets: list[StreetSides] = Field(default_factory=list)


class Seam(BaseModel):
    """Where two cameras meet in the picture of a front."""

    at_m: float = Field(description="from the left end of the front")
    misfit_cm: float | None = Field(description="how far they miss each other; null: too little to compare")
    joined: bool = Field(
        description="False: a line in the picture marks it, and something may repeat or miss"
    )


class Front(BaseModel):
    """One building front along a street."""

    number: int
    side: str = Field(description="left or right of the way")
    from_m: float = Field(description="along the way")
    to_m: float
    at: LatLon = Field(description="its middle, at the wall")
    facing: float = Field(description="heading of someone who looks at it squarely")
    width_m: float
    building: str | None = Field(default=None, description="id of its building in `buildings`")
    height_m: float | None = Field(default=None, description="as mapped, often to the eaves")
    height_from: str | None = Field(default=None, description="how that height is known, and its error")
    preview: str | None = Field(default=None, description="straightened: every metre has the same size")
    wide: str | None = Field(
        default=None,
        description="the same with at least 60 cm of the neighbours on each side; `preview` has 4 %",
    )
    wide_adds_m: tuple[float, float] | None = Field(
        default=None, description="how much wider that is than `preview`, on the left and on the right"
    )
    metres_per_pixel: float | None = None
    pavement_m: float | None = Field(
        default=None,
        description="height of the pavement above the lower edge of the picture, found in the pictures",
    )
    pavement_seen: bool | None = Field(
        default=None, description="False: not clear in this one, taken from the others of the street"
    )
    pieces: int = Field(default=1, description="cameras side by side that a long front was made from")
    seams: list[Seam] = Field(default_factory=list)
    aligned: bool = Field(default=False, description="its cameras were put right together")
    hidden: float | None = Field(
        default=None, description="share of the ground floor behind lorries and trees"
    )
    slant_deg: float | None = Field(
        default=None, description="how far its ledges lean clockwise in the picture"
    )
    oblique: str | None = Field(default=None, description="a view from the side, where none stands before it")
    oblique_part: tuple[float, float] | None = Field(
        default=None, description="between which fractions of that picture's width the front lies"
    )
    scale_measured: bool | None = Field(
        default=None,
        description="False: the scale rests on the camera's recorded position and can be 20 % off",
    )
    doubt: str | None = Field(
        default=None, description="why this may be another house, or its pieces may not fit"
    )
    empty_parts: list[int] = Field(
        default_factory=list, description="parts, from the left, without a picture"
    )
    roof_in_picture: bool | None = None
    captured: str | None = None
    license: str | None = None


class Fronts(Walk):
    fronts: list[Front] = Field(default_factory=list)
