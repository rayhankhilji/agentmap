"""Switzerland and Liechtenstein: swissSURFACE3D Raster and swissALTI3D, 0.5 m, newest year per sheet."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from agentmap.core import License

from .. import net
from ..grid import Bounds, Survey
from . import _raster as r

_API = "https://data.geo.admin.ch/api/stac/v1/collections"
_EPSG = 2056

_LICENSE = License(
    id="swisstopo-OGD",
    url="https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices",
    attribution="©swisstopo",
    commercial=True,
    derivatives=True,
)


def _newest(collection: dict) -> dict[str, tuple[int, str]]:
    """Sheet -> (year, address of the 0.5 m GeoTIFF). Item ids look like swissalti3d_2019_2600-1199."""
    out: dict[str, tuple[int, str]] = {}
    for item in collection["features"]:
        _, year, sheet = item["id"].rsplit("_", 2)
        for name, asset in item["assets"].items():
            if "_0.5_" in name and name.endswith(".tif") and (sheet not in out or int(year) > out[sheet][0]):
                out[sheet] = int(year), asset["href"]
    return out


def _sheets(product: str, where: Bounds) -> dict[str, tuple[int, str]]:
    bbox = f"{where.west:.6f},{where.south:.6f},{where.east:.6f},{where.north:.6f}"
    return _newest(json.loads(net.fetch(f"{_API}/{product}/items", {"bbox": bbox, "limit": 100})))


class _Swisstopo:
    id = "swisstopo"
    rank = 10
    bounds = Bounds(45.8, 5.95, 47.82, 10.5)

    def fetch(self, where: Bounds) -> Survey | None:
        surface, ground = r.together(
            lambda: _sheets("ch.swisstopo.swisssurface3d-raster", where),
            lambda: _sheets("ch.swisstopo.swissalti3d", where),
        )
        if not surface and not ground:
            return None
        box = r.project(where, _EPSG, 0.5)
        hrefs = [h for _, h in surface.values()] + [h for _, h in ground.values()]
        parts = r.together(*(lambda h=h: r.cog_window(h, box, _EPSG) for h in hrefs))
        n = len(surface)
        years = {y for y, _ in surface.values()}
        return r.survey(
            r.paste(parts[:n], box, 0.5, _EPSG),
            r.paste(parts[n:], box, 0.5, _EPSG),
            source=self.id,
            source_id=", ".join(h.rsplit("/", 1)[1].split("_0.5_")[0] for h in hrefs),
            url="https://www.swisstopo.admin.ch/en/height-model-swisssurface3d-raster",
            license=_LICENSE,
            # Only the year is published; the catalogue itself writes it as 1 January.
            captured_at=datetime(min(years), 1, 1, tzinfo=UTC) if len(years) == 1 else None,
            # The product page of swissSURFACE3D Raster states 10 cm vertical, one sigma.
            error=0.10,
            vertical="EPSG:5728",
        )


SOURCE = _Swisstopo()
