"""Height grids as delivered by a survey: a north-up array in the survey's own projection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from agentmap.core import Provenance


@dataclass
class Bounds:
    """Degrees, WGS84."""

    south: float
    west: float
    north: float
    east: float

    def intersects(self, o: Bounds) -> bool:
        return self.west <= o.east and self.east >= o.west and self.south <= o.north and self.north >= o.south

    def contains(self, o: Bounds) -> bool:
        return self.west <= o.west and self.east >= o.east and self.south <= o.south and self.north >= o.north


@dataclass
class Grid:
    """`z[row, col]`, row 0 in the north. (left, top) is the outer corner of cell [0, 0]. NaN is no data."""

    z: np.ndarray
    left: float
    top: float
    step: float
    epsg: int
    step_y: float | None = None  # only for grids in degrees, where the two differ

    def sample(self, x: np.ndarray, y: np.ndarray, order: int = 1) -> np.ndarray:
        """Values at coordinates in the grid's own projection; NaN outside. order 0 nearest, 1 bilinear."""
        from scipy.ndimage import map_coordinates

        col = (np.asarray(x) - self.left) / self.step - 0.5
        row = (self.top - np.asarray(y)) / (self.step_y or self.step) - 0.5
        return map_coordinates(
            self.z.astype(np.float64), [row, col], order=order, cval=np.nan, mode="constant"
        )


@dataclass
class Survey:
    """What a surface source returns for a place. Heights are in metres above `vertical`."""

    dsm: Grid | None  # top surface: roofs, crowns
    dtm: Grid | None  # bare ground
    provenance: Provenance
    error: float  # one-sigma vertical error on hard surfaces, metres
    vertical: str  # EPSG code of the height system, such as "EPSG:5720" for NGF-IGN69
    native_step: float  # metres between independent samples
    dsm_is_laser: bool = True


class SurfaceSource(Protocol):
    """A module in `ground/surfaces/` offers one object `SOURCE` of this shape."""

    id: str
    rank: int  # lower is asked first
    bounds: Bounds  # rough outer limits, cheap to test

    def fetch(self, where: Bounds) -> Survey | None:
        """The survey for this box, padded or exact. None when the place is not covered.

        Raises AgentMapError when the service fails, so "not covered" and "not reachable" stay distinct.
        """
        ...
