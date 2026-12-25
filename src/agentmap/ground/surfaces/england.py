"""England: the Environment Agency's LIDAR Composite, 1 m, first return surface and terrain."""

from __future__ import annotations

from agentmap.core import License

from ..grid import Bounds, Survey
from . import _raster as r

_URL = "https://environment.data.gov.uk/spatialdata/lidar-composite-{}-1m/wcs"
_DSM = (
    "digital-surface-model-first-return-dsm",
    "df4e3ec3-315e-48aa-aaaf-b5ae74d7b2bb__Lidar_Composite_Elevation_FZ_DSM_1m",
)
_DTM = (
    "digital-terrain-model-dtm",
    "13787b9a-26a4-4775-8523-806d13af58fc__Lidar_Composite_Elevation_DTM_1m",
)
_EPSG = 27700
_EXTENT = (80000, 4000, 656000, 665000)  # DescribeCoverage

_LICENSE = License(
    id="OGL-UK-3.0",
    url="https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/",
    attribution="Contains Environment Agency information © Environment Agency and/or database right",
    commercial=True,
    derivatives=True,
)


class _England:
    id = "ea-lidar"
    rank = 10
    bounds = Bounds(49.85, -6.45, 55.85, 1.8)

    def fetch(self, where: Bounds) -> Survey | None:
        box = r.project(where, _EPSG, 1)
        left, bottom = max(box[0], _EXTENT[0]), max(box[1], _EXTENT[1])
        right, top = min(box[2], _EXTENT[2]), min(box[3], _EXTENT[3])
        if left >= right or bottom >= top:
            return None
        # One after the other: the service answers 429 to clients that ask in parallel.
        dsm, dtm = (
            r.wcs(_URL.format(path), coverage, (left, bottom, right, top), ("E", "N"), _EPSG)
            for path, coverage in (_DSM, _DTM)
        )
        return r.survey(
            r.paste([dsm], box, 1, _EPSG),
            r.paste([dtm], box, 1, _EPSG),
            source=self.id,
            source_id="LIDAR Composite First Return DSM 1m, LIDAR Composite DTM 1m",
            url="https://environment.data.gov.uk/dataset/df4e3ec3-315e-48aa-aaaf-b5ae74d7b2bb",
            license=_LICENSE,
            # The dataset description states a vertical RMSE of 15 cm for the surveys it is made of.
            error=0.15,
            vertical="EPSG:5701",
        )


SOURCE = _England()
