"""What a place is made of, in metres.

Everything is in the scene's `Frame`: x east, y north, z up, z = 0 at the terrain under the centre.
Rings are lists of [x, y]. An outer ring runs anticlockwise, holes clockwise; the first point is not repeated.

A quantity is a core `Measurement`: value, one-sigma error, evidence and source. Where several sources speak
about the same thing, all are kept in `*_claims`, and the chosen value says in `method` how it was reached.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from agentmap.core import Frame, Gap, LatLon, License, Measurement, Provenance

Ring = list[list[float]]


VAGUE = 4.0


class Quantity(Measurement):
    """A Measurement that also says how it was reached."""

    method: str = ""
    range95: tuple[float, float] | None = Field(
        default=None, description="95 % range, given where the error is lopsided and +- would mislead"
    )
    raw: float | None = Field(default=None, description="What the source itself says, before any correction")

    @property
    def vague(self) -> bool:
        """Not known well enough to build from: the top of the 95 % range is over `VAGUE` times its bottom."""
        low, high = self.range95 or (self.value - 2 * self.error, self.value + 2 * self.error)
        return high > VAGUE * low


class Polygon(BaseModel):
    outer: Ring
    holes: list[Ring] = Field(default_factory=list)


class Conflict(BaseModel):
    """Two sources that cannot both be right within their stated errors."""

    what: str
    claims: list[str] = Field(description="ids of the claims that disagree")
    spread: float = Field(description="Largest disagreement, in the unit of the claims")
    chosen: str = Field(description="Id of the claim, or the rule, that decided")


class Roof(BaseModel):
    shape: str | None = Field(
        default=None, description="flat, gabled, hipped, mansard, shed, complex or a source tag"
    )
    eaves: Quantity | None = Field(default=None, description="Ground to the edge of the roof")
    pitch_deg: Quantity | None = None
    ridge_heading: float | None = Field(default=None, description="Degrees from north, 0 to 180")
    material: str | None = None
    color: str | None = None
    provenance: Provenance | None = None


class Building(BaseModel):
    id: str
    polygons: list[Polygon]
    ground_z: float | None = Field(default=None, description="Lowest terrain along the outline")
    height: Quantity | None = Field(default=None, description="Ground to the top of the roof, without masts")
    height_claims: list[Quantity] = Field(default_factory=list)
    base: float = Field(
        default=0.0, description="Height above ground where it starts; above 0 for an overhang"
    )
    floors: Quantity | None = None
    roof: Roof = Field(default_factory=Roof)
    name: str | None = None
    names: dict[str, str] = Field(default_factory=dict, description="By language code")
    use: str | None = None
    facade_material: str | None = None
    facade_color: str | None = None
    part_of: str | None = Field(default=None, description="Id of the whole building when this is a part")
    has_parts: bool = False
    conflicts: list[Conflict] = Field(default_factory=list)
    provenance: Provenance
    tags: dict[str, Any] = Field(default_factory=dict)


class Section(BaseModel):
    """A cross-section of a street at one point of its centreline."""

    at_m: float = Field(description="Distance from the start of the centreline")
    point: list[float]
    heading: float = Field(description="Direction of the centreline, degrees from north")
    carriageway: float | None = Field(default=None, description="Kerb to kerb")
    street: float | None = Field(default=None, description="Facade to facade")
    left_facade: float | None = Field(default=None, description="Centreline to the facade on the left")
    right_facade: float | None = None


class Road(BaseModel):
    id: str
    line: list[list[float]] = Field(description="Centreline as [x, y, z]")
    kind: str = Field(
        description="motorway, primary, residential, service, footway, steps, cycleway, rail ..."
    )
    name: str | None = None
    names: dict[str, str] = Field(default_factory=dict)
    lanes: int | None = None
    oneway: bool | None = None
    surface: str | None = None
    level: int = Field(default=0, description="0 on the ground, above 0 bridge, below 0 tunnel")
    width: Quantity | None = Field(
        default=None, description="Carriageway, kerb to kerb; path width for footways"
    )
    width_claims: list[Quantity] = Field(default_factory=list)
    street_width: Quantity | None = Field(default=None, description="Median distance facade to facade")
    sections: list[Section] = Field(default_factory=list)
    conflicts: list[Conflict] = Field(default_factory=list)
    provenance: Provenance
    tags: dict[str, Any] = Field(default_factory=dict)


class Tree(BaseModel):
    id: str
    position: list[float] = Field(description="[x, y, z] of the foot")
    height: Quantity | None = None
    crown_diameter: Quantity | None = None
    trunk_diameter: Quantity | None = None
    species: str | None = None
    genus: str | None = None
    provenance: Provenance


class Thing(BaseModel):
    """Street furniture and other point objects: lamps, benches, bollards, bins, signals."""

    id: str
    kind: str
    position: list[float]
    height: Quantity | None = None
    heading: float | None = None
    provenance: Provenance
    tags: dict[str, Any] = Field(default_factory=dict)


class Area(BaseModel):
    """A surface on the ground: water, park, sidewalk, carriageway, parking, plaza, sand."""

    id: str
    kind: str
    polygons: list[Polygon]
    name: str | None = None
    surface: str | None = None
    provenance: Provenance
    tags: dict[str, Any] = Field(default_factory=dict)


class Line(BaseModel):
    """A linear object: kerb, wall, fence, hedge, shoreline."""

    id: str
    kind: str
    line: list[list[float]]
    height: Quantity | None = None
    provenance: Provenance
    tags: dict[str, Any] = Field(default_factory=dict)


class Raster(BaseModel):
    """A height grid in the scene frame, stored as a float32 .npy file: array[row, col], NaN where unknown.

    The centre of cell [row, col] lies at x = x0 + col * step, y = y0 + row * step. Rows run north.
    """

    kind: str = Field(description="'terrain' is the bare ground, 'surface' includes buildings and trees")
    path: str = Field(description="Relative to the workspace")
    x0: float
    y0: float
    step: float
    shape: tuple[int, int]
    error: float | None = Field(default=None, description="One-sigma vertical error in metres")
    native_step: float = Field(
        description="Cell size of the source in metres; detail below this is interpolation"
    )
    provenance: Provenance


class Scene(BaseModel):
    id: str
    frame: Frame
    center: LatLon
    size_m: tuple[float, float] = Field(description="Width west-east, height south-north")
    geoid_height: float | None = Field(
        default=None, description="Ellipsoid height minus sea-level height at the centre, metres"
    )
    buildings: list[Building] = Field(default_factory=list)
    roads: list[Road] = Field(default_factory=list)
    trees: list[Tree] = Field(default_factory=list)
    things: list[Thing] = Field(default_factory=list)
    areas: list[Area] = Field(default_factory=list)
    lines: list[Line] = Field(default_factory=list)
    terrain: Raster | None = None
    surface: Raster | None = None
    gaps: list[Gap] = Field(default_factory=list)
    licenses: list[License] = Field(default_factory=list, description="Everything that must be credited")

    @property
    def share_alike(self) -> bool:
        return any(lic.share_alike for lic in self.licenses)

    def building(self, id: str) -> Building:
        return next(b for b in self.buildings if b.id == id)
