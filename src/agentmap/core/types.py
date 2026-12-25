"""The nouns every area shares.

The rule behind all of them: nothing about the real world enters the system without saying where it came
from, under which licence, and whether it was seen, measured, derived or assumed.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from .geo import LatLon


class AgentMapError(Exception):
    """An expected failure. The message reaches the agent as is: say what happened and what is possible."""


class Evidence(StrEnum):
    OBSERVED = "observed"  # directly visible in a source, or recorded by a survey
    MEASURED = "measured"  # computed from observations, with a stated error
    DERIVED = "derived"  # follows from other facts by a rule, such as floors x storey height
    ASSUMED = "assumed"  # a plausible fill for something nobody recorded


class License(BaseModel):
    id: str = Field(description="SPDX id where one exists, otherwise the source's own name")
    url: str | None = None
    attribution: str | None = None
    share_alike: bool = False
    commercial: bool | None = Field(default=None, description="None means unknown")
    derivatives: bool | None = Field(default=None, description="None means unknown")


class Provenance(BaseModel):
    source: str = Field(description="Short stable id of the source, such as 'panoramax'")
    source_id: str | None = None
    url: str | None = None
    license: License
    captured_at: datetime | None = None
    retrieved_at: datetime | None = None
    parents: list[str] = Field(default_factory=list, description="Ids of the records this was made from")


class Projection(StrEnum):
    PERSPECTIVE = "perspective"
    EQUIRECTANGULAR = "equirectangular"
    FISHEYE = "fisheye"


class Camera(BaseModel):
    """Where a view was taken from and where it looks. None means unknown, never a guess."""

    position: LatLon | None = None
    position_error_m: float | None = None
    height_above_ground_m: float | None = None
    heading: float | None = None
    pitch: float | None = None
    roll: float | None = None
    projection: Projection = Projection.PERSPECTIVE
    hfov: float | None = Field(default=None, description="Horizontal field of view in degrees")


class View(BaseModel):
    """One image of the real world. For a video frame, `extra` holds the video id and timestamp."""

    id: str
    camera: Camera
    provenance: Provenance
    width: int | None = None
    height: int | None = None
    path: str | None = Field(default=None, description="File relative to the workspace, once fetched")
    remote_url: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class Measurement(BaseModel):
    """A quantity in the real world. `error` is one standard deviation in the same unit."""

    id: str
    what: str
    value: float
    unit: str = "m"
    error: float | None = None
    evidence: Evidence
    provenance: Provenance
    line: list[LatLon] | None = Field(default=None, description="Where it was measured, as points in order")


class Gap(BaseModel):
    """Something that was looked for and not found. As much a result as a hit is."""

    what: str
    why: str
    where: LatLon | None = None
    tried: list[str] = Field(default_factory=list)
