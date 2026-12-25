"""Flanders and Brussels: Digitaal Hoogtemodel Vlaanderen II, 1 m, flown 2013 to 2015."""

from __future__ import annotations

from agentmap.core import License

from ..grid import Bounds, Survey
from . import _raster as r

_URL = "https://geo.api.vlaanderen.be/DHMV/wcs"
_EPSG = 31370

_LICENSE = License(
    id="Modellicentie-Gratis-Hergebruik-1.0",
    url="https://data.vlaanderen.be/id/licentie/modellicentie-gratis-hergebruik/v1.0",
    attribution="Bron: Digitaal Hoogtemodel Vlaanderen II, agentschap Digitaal Vlaanderen",
    commercial=True,
    derivatives=True,
)


class _Flanders:
    id = "flanders-dhmv"
    rank = 10
    bounds = Bounds(50.67, 2.53, 51.52, 5.92)

    def fetch(self, where: Bounds) -> Survey | None:
        box = r.project(where, _EPSG, 1)
        # The service refuses a box that leaves its extent.
        inside = max(box[0], 17000), max(box[1], 148000), min(box[2], 264000), min(box[3], 250000)
        if inside[0] >= inside[2] or inside[1] >= inside[3]:
            return None
        dsm, dtm = r.together(
            *(
                lambda c=c: r.wcs(_URL, c, inside, ("x", "y"), _EPSG)
                for c in ("DHMVII_DSM_1m", "DHMVII_DTM_1m")
            )
        )
        return r.survey(
            r.paste([dsm], box, 1, _EPSG),
            r.paste([dtm], box, 1, _EPSG),
            source=self.id,
            source_id="DHMVII",
            url="https://www.vlaanderen.be/datavindplaats/catalogus/digitaal-hoogtemodel-vlaanderen-ii-dsm-raster-1-m",
            license=_LICENSE,
            # The metadata record states RMSEz of 5 cm or better for the processed point cloud.
            error=0.05,
            vertical="EPSG:5710",
        )


SOURCE = _Flanders()
