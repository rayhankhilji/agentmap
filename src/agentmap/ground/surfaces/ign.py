"""France: IGN LiDAR HD, 0.5 m surface and terrain models made from at least 10 laser pulses per square metre."""

from __future__ import annotations

import io
import json

import numpy as np

from agentmap.core import AgentMapError, Provenance

from ..grid import Bounds, Grid, Survey
from ..licenses import ETALAB_IGN, now
from ..local import transformer
from ..net import fetch

WMS = "https://data.geopf.fr/wms-r/wms"
WFS = "https://data.geopf.fr/wfs/ows"
STEP = 0.5
FINE = 1200.0  # metres; a scene wider than this is kept in cells of 1 m, so nothing finer is fetched for it
MAX_PIXELS = 4000  # in one request


class _Source:
    id = "ign-lidar-hd"
    rank = 10
    bounds = Bounds(41.2, -5.3, 51.2, 9.7)

    def fetch(self, where: Bounds) -> Survey | None:
        to = transformer(4326, 2154)
        xs, ys = to.transform(
            [where.west, where.east, where.west, where.east],
            [where.south, where.south, where.north, where.north],
        )
        left, right = np.floor(min(xs)), np.ceil(max(xs))
        bottom, top = np.floor(min(ys)), np.ceil(max(ys))
        step = STEP if max(right - left, top - bottom) <= FINE else 2 * STEP
        # Cell centres of the original tiles lie on whole and half metres; asking for them avoids resampling.
        left, bottom = left - step / 2, bottom - step / 2
        nx, ny = int((right - left) / step), int((top - bottom) / step)
        if max(nx, ny) > MAX_PIXELS:
            raise AgentMapError(f"IGN LiDAR HD is read in boxes of up to {MAX_PIXELS * step:.0f} m")
        right, top = left + nx * step, bottom + ny * step

        def layer(name: str) -> Grid | None:
            import rasterio

            raw = fetch(
                WMS,
                {
                    "SERVICE": "WMS",
                    "VERSION": "1.3.0",
                    "REQUEST": "GetMap",
                    "LAYERS": f"IGNF_LIDAR-HD_{name}_ELEVATION.ELEVATIONGRIDCOVERAGE.LAMB93",
                    "STYLES": "",
                    "CRS": "EPSG:2154",
                    "BBOX": f"{left},{bottom},{right},{top}",
                    "WIDTH": nx,
                    "HEIGHT": ny,
                    "FORMAT": "image/geotiff",
                },
                timeout=90,
            )
            try:
                with rasterio.open(io.BytesIO(raw)) as r:
                    z = r.read(1).astype(np.float32)
            except rasterio.errors.RasterioError as e:
                raise AgentMapError(f"IGN returned no elevation grid: {raw[:200]!r}") from e
            z[z < -500] = np.nan
            return None if np.isnan(z).mean() > 0.95 else Grid(z, left, top, step, 2154)

        dsm = layer("MNS")
        if dsm is None:
            return None
        dtm = layer("MNT")
        flown, tile = self._flight(left, bottom, right, top)
        return Survey(
            dsm=dsm,
            dtm=dtm,
            provenance=Provenance(
                source=self.id,
                source_id=tile,
                url="https://geoservices.ign.fr/lidarhd",
                license=ETALAB_IGN,
                captured_at=flown,
                retrieved_at=now(),
            ),
            # IGN specifies 10 cm RMS for the points; gridding a hard, level surface adds little.
            error=0.15,
            vertical="EPSG:5720",
            native_step=step,
        )

    def _flight(self, left, bottom, right, top):
        try:
            raw = fetch(
                WFS,
                {
                    "SERVICE": "WFS",
                    "VERSION": "2.0.0",
                    "REQUEST": "GetFeature",
                    "TYPENAMES": "IGNF_LIDAR-HD_METADONNEE:metadata",
                    "SRSNAME": "EPSG:2154",
                    "BBOX": f"{left},{bottom},{right},{top},EPSG:2154",
                    "OUTPUTFORMAT": "application/json",
                    "COUNT": 9,
                },
                tries=2,
            )
            found = [f["properties"] for f in json.loads(raw)["features"]]
        except (AgentMapError, json.JSONDecodeError):
            return None, None
        dates = sorted(p["date_fin_acquisition"] for p in found if p.get("date_fin_acquisition"))
        tiles = ",".join(sorted(p["coordonnees_nw"] for p in found if p.get("coordonnees_nw")))
        return (f"{dates[0][:10]}T00:00:00Z" if dates else None), tiles or None


SOURCE = _Source()
