"""What forge offers an agent as a tool. The kit itself is Python: `agentmap.forge`."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field

from agentmap.core import Gap, tool


class PartShift(BaseModel):
    part: str
    right_cm: float | None = Field(default=None, description="move the part this far to the right to agree")
    up_cm: float | None = None
    miss_cm: float
    matched: float = Field(description="share of its outline, where not hidden, with a photo edge nearby")
    contradicted: float = Field(default=0, description="share that should show clearly and does not")


class ViewComparison(BaseModel):
    view: str
    contradicts: list[str] = Field(default=[], description="what in this photo speaks against the model")
    camera_found: bool = Field(description="False: the picture does not settle the camera; no numbers given")
    speaks_for: bool = Field(default=False, description="this photo bears the model out")
    miss_cm: float | None = Field(
        default=None, description="median over matched lines only: small for wrong models too"
    )
    matched: float | None = Field(default=None, description="share of the outline found in the photo")
    contradicted: float | None = Field(
        default=None, description="share that should show clearly and does not"
    )
    unsupported: float | None = Field(
        default=None,
        description="share of the outline in pieces (single windows) that fit no better here than 0.4-1.6 m aside",
    )
    lacking: float | None = Field(
        default=None, description="metres of clear photo line per m2 of surface that is plain in the model"
    )
    faint: float | None = Field(default=None, description="share too weak to tell, or beside glass")
    hidden: float | None = Field(default=None, description="share behind other things, judged by colour")
    photo_license: str | None = Field(default=None, description="of the photo, which the sheet contains")
    photo_attribution: str | None = None
    parts: list[PartShift] = []
    camera_moved: dict[str, float] = Field(default={}, description="metres east, north, up; degrees")
    camera: dict[str, float] = Field(default={}, description="as used, in the model's east, north, up metres")
    sheet: str | None = None
    notes: list[str] = []


class ModelComparison(BaseModel):
    verdict: Literal["agrees", "contradicts", "cannot tell"] = "cannot tell"
    why: str = ""
    preview: list[str] = []
    views: list[ViewComparison] = []
    pictures_in_model: list[dict] = Field(
        default=[], description="pictures whose pixels the model's textures contain, as its file states"
    )
    made_up: list[str] = Field(
        default=[],
        description="parts and materials the model's own file marks as assumed, not seen or measured",
    )
    contains_share_alike_pixels: bool | None = Field(default=None, description="None: the file does not say")
    gaps: list[Gap] = []


@tool("compare_model", read_only=True, within_s=600)
def compare_model(
    model: str,
    views: Annotated[list[str], Field(min_length=1, max_length=24, description="ids from look or collect")],
    lat: Annotated[float | None, Field(description="of the origin, if not in the file")] = None,
    lon: float | None = None,
    turn: Annotated[float, Field(description="compass direction of -z")] = 0,
    ground_y: float = 0,
) -> ModelComparison:
    """Whether a 3D model (.glb) of a building agrees with street photos of it, and where not, in cm.

    It objects well and seldom confirms: "cannot tell" is usual for right models too, and goods in a shop window can
    make it object. Wrong models have passed. "agrees" takes two photos."""
    from pathlib import Path

    from . import check

    return check.against_views(Path(model), views, lat=lat, lon=lon, turn=turn, ground_y=ground_y)
