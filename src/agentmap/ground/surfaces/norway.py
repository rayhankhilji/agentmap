"""Norway: the national height model of Kartverket, 1 m, from laser scans of 2 points per m2 and more."""

from __future__ import annotations

from agentmap.core import License

from ..grid import Bounds, Survey
from . import _raster as r

_URL = "https://hoydedata.no/arcgis/rest/services/NHM_{}_{}/ImageServer"

_LICENSE = License(
    id="CC-BY-4.0",
    url="https://creativecommons.org/licenses/by/4.0/",
    attribution="©Kartverket",
    commercial=True,
    derivatives=True,
)


def _zone(lon: float) -> int:
    """The model is published in three UTM zones; the nearest one has the least distortion."""
    return 25832 if lon < 12 else 25833 if lon < 24 else 25835


class _Norway:
    id = "kartverket"
    rank = 10
    bounds = Bounds(57.9, 4.4, 71.3, 31.2)

    def fetch(self, where: Bounds) -> Survey | None:
        epsg = _zone((where.west + where.east) / 2)
        box = r.project(where, epsg, 1)
        dsm, dtm = r.together(
            *(lambda k=k: r.image_server(_URL.format(k, epsg), box, 1, epsg) for k in ("DOM", "DTM"))
        )
        return r.survey(
            dsm,
            dtm,
            source=self.id,
            source_id=f"NHM_DOM_{epsg}, NHM_DTM_{epsg}",
            url="https://hoydedata.no",
            license=_LICENSE,
            # FKB-Laser 3.0, chapter 7.2, allows 4 cm random and 10 cm systematic at the density of the national
            # scan; both together are 11 cm.
            error=0.11,
            vertical="EPSG:5941",
        )


SOURCE = _Norway()
