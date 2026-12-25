"""What forge offers an agent as a tool. The kit itself is Python: `agentmap.forge`."""

from __future__ import annotations

from typing import Annotated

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
    camera_found: bool = Field(description="False: the picture does not settle the camera; no numbers given")
    miss_cm: float | None = Field(default=None, description="median, over the matched outline only")
    matched: float | None = Field(default=None, description="share of the outline found in the photo")
    contradicted: float | None = Field(
        default=None, description="share that should show clearly and does not"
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
    preview: list[str] = []
    views: list[ViewComparison] = []
    pictures_in_model: list[dict] = Field(
        default=[], description="pictures whose pixels the model's textures contain, as its file states"
    )
    contains_share_alike_pixels: bool | None = Field(default=None, description="None: the file does not say")
    gaps: list[Gap] = []


@tool("compare_model", read_only=True, within_s=300)
def compare_model(
    model: Annotated[str, Field(description=".glb file, in metres")],
    views: Annotated[list[str], Field(min_length=1, max_length=24, description="ids from look or collect")],
    lat: Annotated[
        float | None, Field(description="where the model's origin is; read from forge files")
    ] = None,
    lon: float | None = None,
    turn: Annotated[float, Field(description="compass direction of the model's -z axis")] = 0,
    ground_y: Annotated[float, Field(description="height of the street in the model")] = 0,
) -> ModelComparison:
    """A 3D model rendered from the camera of real street photos, beside them, with each part's error in cm.

    The camera is first corrected so that model and photo lines agree, within about 2 m and 3 degrees of the
    recorded one; an error shared by the whole model is absorbed by that. Parts are the node names in the file.
    Exposure follows the material seen most. About 5 s per view."""
    from pathlib import Path

    from . import check

    return check.against_views(Path(model), views, lat=lat, lon=lon, turn=turn, ground_y=ground_y)
