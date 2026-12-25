"""Canada: HRDEM mosaic of Natural Resources Canada, 1 m, the most recent laser scan in each place."""

from __future__ import annotations

import json
from datetime import datetime

from agentmap.core import License

from .. import net
from ..grid import Bounds, Survey
from . import _raster as r

_API = "https://datacube.services.geo.ca/stac/api/search"
_EPSG = 3979

_LICENSE = License(
    id="OGL-Canada-2.0",
    url="https://open.canada.ca/en/open-government-licence-canada",
    attribution="Contains information licensed under the Open Government Licence - Canada",
    commercial=True,
    derivatives=True,
)


def _search(collection: str, where: Bounds) -> list[dict]:
    bbox = f"{where.west:.6f},{where.south:.6f},{where.east:.6f},{where.north:.6f}"
    return json.loads(net.fetch(_API, {"collections": collection, "bbox": bbox, "limit": 100}))["features"]


def _newest(projects: list[dict], where: Bounds) -> dict | None:
    """The survey the mosaic shows: the most recent one, if its outline holds the whole box."""
    from shapely.geometry import box, shape

    asked = box(where.west, where.south, where.east, where.north)
    here = [p for p in projects if shape(p["geometry"]).buffer(0).intersects(asked)]
    last = max(here, key=lambda p: p["properties"]["datetime"], default=None)
    return last if last and shape(last["geometry"]).buffer(0).contains(asked) else None


class _Canada:
    id = "canada-hrdem"
    rank = 10
    bounds = Bounds(41.6, -141.1, 83.2, -52.5)

    def fetch(self, where: Bounds) -> Survey | None:
        items = _search("hrdem-mosaic-1m", where)
        if not items:
            return None
        box = r.project(where, _EPSG, 1)
        hrefs = [i["assets"][k]["href"] for k in ("dsm", "dtm") for i in items]
        parts = r.together(*(lambda h=h: r.cog_window(h, box, _EPSG) for h in hrefs))
        n = len(items)
        made_from = _newest(_search("hrdem-lidar", where), where)
        return r.survey(
            r.paste(parts[:n], box, 1, _EPSG),
            r.paste(parts[n:], box, 1, _EPSG),
            source=self.id,
            source_id=", ".join([i["id"] for i in items] + ([made_from["id"]] if made_from else [])),
            url="https://open.canada.ca/data/en/dataset/0fe65119-e96e-4a57-8bfe-9d9245fba06b",
            license=_LICENSE,
            captured_at=datetime.fromisoformat(made_from["properties"]["datetime"]) if made_from else None,
            # Our estimate: the specification only promises "better than 1 m". Single surveys reach about 10 cm;
            # the rest allows for the conversion to CGVD2013 and the resampling to the national grid.
            error=0.20,
            vertical="EPSG:6647",
        )


SOURCE = _Canada()
