"""The whole world: Copernicus GLO-30, a 30 m radar surface model from 2010 to 2015.

It is a surface model: in a town it floats somewhere between streets and roofs. `bare` estimates the ground
beneath by a wide morphological opening, which is right on flat land and too low on slopes.
"""

from __future__ import annotations

import math

import numpy as np

from agentmap.core import AgentMapError, Provenance

from ..grid import Bounds, Grid, Survey
from ..licenses import COPERNICUS_DEM, now
from ..net import cache_dir

PAD = 0.012  # degrees around the place, so that filters see the surroundings


def _tile(lat: int, lon: int) -> str:
    ns, ew = "N" if lat >= 0 else "S", "E" if lon >= 0 else "W"
    name = f"Copernicus_DSM_COG_10_{ns}{abs(lat):02d}_00_{ew}{abs(lon):03d}_00_DEM"
    return f"https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif"


def window(url: str, where: Bounds) -> tuple[np.ndarray, float, float, float, float] | None:
    """Read a box of a remote cloud-optimised GeoTIFF in degrees: (z, left, top, step_x, step_y)."""
    import rasterio
    from rasterio.windows import Window

    options = {
        "AWS_NO_SIGN_REQUEST": "YES",
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "GDAL_HTTP_TIMEOUT": "40",
        "GDAL_HTTP_MAX_RETRY": "3",
        "GDAL_HTTP_RETRY_DELAY": "2",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
    }
    with rasterio.Env(**options):
        try:
            with rasterio.open(url) as r:
                t = r.transform
                c0 = max(0, math.floor((where.west - t.c) / t.a))
                r0 = max(0, math.floor((where.north - t.f) / t.e))
                c1 = min(r.width, math.ceil((where.east - t.c) / t.a))
                r1 = min(r.height, math.ceil((where.south - t.f) / t.e))
                if c1 <= c0 or r1 <= r0:
                    return None
                z = r.read(1, window=Window(c0, r0, c1 - c0, r1 - r0), masked=True)
                z = z.astype(np.float32).filled(np.nan)
        except rasterio.errors.RasterioIOError as e:
            if "404" in str(e):
                return None
            raise AgentMapError(f"could not read {url}: {e}") from e
    return z, t.c + c0 * t.a, t.f + r0 * t.e, t.a, -t.e


class _Source:
    id = "copernicus-glo30"
    rank = 1000
    bounds = Bounds(-90, -180, 90, 180)

    def fetch(self, where: Bounds) -> Survey | None:
        box = Bounds(where.south - PAD, where.west - PAD, where.north + PAD, where.east + PAD)
        stored = (
            cache_dir() / "copernicus" / f"{box.south:.5f}_{box.west:.5f}_{box.north:.5f}_{box.east:.5f}.npz"
        )
        if stored.exists():
            f = np.load(stored)
            z, (left, top, sx, sy) = f["z"], f["t"]
        else:
            mosaic = self._mosaic(box)
            if mosaic is None:
                return None
            z, left, top, sx, sy = mosaic
            stored.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(stored, z=z, t=[left, top, sx, sy])
        dsm = Grid(z, float(left), float(top), float(sx), 4326, step_y=float(sy))
        return Survey(
            dsm=dsm,
            dtm=Grid(bare(z), dsm.left, dsm.top, dsm.step, 4326, step_y=dsm.step_y),
            provenance=Provenance(
                source=self.id,
                url="https://registry.opendata.aws/copernicus-dem/",
                license=COPERNICUS_DEM,
                retrieved_at=now(),
            ),
            # The product specifies under 4 m (90 %) absolute, 2 m relative on gentle slopes. In a town the
            # ground estimate is worse than the surface it comes from.
            error=2.5,
            vertical="EPSG:3855",
            native_step=30.0,
            dsm_is_laser=False,
        )

    def _mosaic(self, box: Bounds):
        parts = []
        for lat in range(math.floor(box.south), math.floor(box.north) + 1):
            for lon in range(math.floor(box.west), math.floor(box.east) + 1):
                part = window(_tile(lat, lon), box)
                if part is not None and part[0].size:
                    parts.append(part)
        if not parts:
            return None  # open sea has no tile
        sx, sy = parts[0][3], parts[0][4]
        left, top = min(p[1] for p in parts), max(p[2] for p in parts)
        right = max(p[1] + p[0].shape[1] * p[3] for p in parts)
        bottom = min(p[2] - p[0].shape[0] * p[4] for p in parts)
        z = np.full((round((top - bottom) / sy), round((right - left) / sx)), np.nan, np.float32)
        for part, pl, pt, px, py in parts:
            if abs(px - sx) > 1e-9:  # the grid widens in steps towards the poles
                raise AgentMapError(
                    "Copernicus tiles of different resolution meet here; choose a smaller box"
                )
            r, c = round((top - pt) / py), round((pl - left) / px)
            z[r : r + part.shape[0], c : c + part.shape[1]] = part
        return z, left, top, sx, sy


def bare(z: np.ndarray, cells: int = 9) -> np.ndarray:
    """Ground under a coarse surface model: a wide low-percentile filter, then smoothing."""
    from scipy.ndimage import gaussian_filter, percentile_filter

    filled = np.where(np.isnan(z), np.nanmedian(z), z)
    low = percentile_filter(filled, 15, size=cells, mode="nearest")
    return np.minimum(gaussian_filter(low, cells / 4, mode="nearest"), filled + 1.0).astype(np.float32)


SOURCE = _Source()
