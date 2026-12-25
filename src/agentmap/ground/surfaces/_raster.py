"""What the survey sources share: boxes in a survey's projection, GeoTIFFs over HTTP, and pasting tiles.

Not a source itself; it has no SOURCE.
"""

from __future__ import annotations

import hashlib
import io
import math
import re
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from agentmap.core import AgentMapError, License, Provenance

from .. import net
from ..grid import Bounds, Grid, Survey

Box = tuple[float, float, float, float]  # left, bottom, right, top in the survey's projection


def project(where: Bounds, epsg: int, step: float) -> Box:
    """The box in a projection, grown outwards to whole cells."""
    from pyproj import Transformer

    to = Transformer.from_crs(4326, epsg, always_xy=True)
    box = to.transform_bounds(where.west, where.south, where.east, where.north, densify_pts=21)
    if not all(map(math.isfinite, box)):
        raise AgentMapError(f"the box cannot be expressed in EPSG:{epsg}")
    left, bottom, right, top = (v / step for v in box)
    return math.floor(left) * step, math.floor(bottom) * step, math.ceil(right) * step, math.ceil(top) * step


def clean(z: np.ndarray, nodata: float | None = None) -> np.ndarray:
    """float32 with NaN for everything that is not a height on Earth."""
    z = np.array(z, dtype=np.float32)
    bad = ~np.isfinite(z) | (z < -500) | (z > 9000)
    if nodata is not None and math.isfinite(nodata):
        bad |= z == np.float32(nodata)
    z[bad] = np.nan
    return z


def has_data(grid: Grid | None) -> bool:
    return grid is not None and bool(np.isfinite(grid.z).any())


def paste(parts: Iterable[Grid | None], box: Box, step: float, epsg: int) -> Grid | None:
    """Tiles on one common cell lattice, joined and cut to the box. Earlier tiles win. None when all empty."""
    left, bottom, right, top = box
    rows, cols = round((top - bottom) / step), round((right - left) / step)
    out = np.full((rows, cols), np.nan, np.float32)
    for g in parts:
        if g is None:
            continue
        r, c = round((top - g.top) / step), round((g.left - left) / step)
        r0, r1 = max(r, 0), min(r + g.z.shape[0], rows)
        c0, c1 = max(c, 0), min(c + g.z.shape[1], cols)
        if r0 >= r1 or c0 >= c1:
            continue
        there, new = out[r0:r1, c0:c1], g.z[r0 - r : r1 - r, c0 - c : c1 - c]
        np.copyto(there, new, where=np.isnan(there))
    return Grid(out, left, top, step, epsg) if np.isfinite(out).any() else None


def _tiff_part(body: bytes) -> bytes | None:
    """The TIFF in a response: the body itself, or one part of a multipart answer."""
    magic = (b"II*\0", b"MM\0*", b"II+\0", b"MM\0+")
    if body[:4] in magic:
        return body
    if body.lstrip()[:2] == b"--":
        boundary = body.lstrip().split(b"\n", 1)[0].strip()
        for part in body.split(boundary):
            pieces = re.split(rb"\r?\n\r?\n", part, maxsplit=1)
            if pieces[-1][:4] in magic:
                return pieces[-1]
    return None


def read_tiff(data: bytes, epsg: int) -> Grid:
    import rasterio

    with rasterio.open(io.BytesIO(data)) as d:
        t = d.transform
        return Grid(clean(d.read(1), d.nodata), t.c, t.f, t.a, epsg)


def fetch_tiff(url: str, params: dict | None, epsg: int, timeout: float = 100, tries: int = 3) -> Grid:
    """A GeoTIFF from a coverage service. An error page raises with what the service said."""
    body = b""
    # Services answer errors with status 200, and the cache would keep those for a month: ask past it once.
    for age in (30, 0):
        body = net.fetch(url, params, max_age_days=age, timeout=timeout, tries=tries)
        if tiff := _tiff_part(body):
            return read_tiff(tiff, epsg)
    said = re.sub(r"<[^>]*>|\s+", " ", body[:2000].decode("utf-8", "replace")).strip()[:200]
    raise AgentMapError(f"{url.split('/')[2]} returned no raster: {said}")


def fetch_optional(url: str, missing: tuple[int, ...] = (404,), **kw) -> bytes | None:
    """Like net.fetch, but None when the server says that there is no such file."""
    try:
        return net.fetch(url, **kw)
    except AgentMapError as e:
        if any(f"answered {code} " in str(e) for code in missing):
            return None
        raise


def wcs(url: str, coverage: str, box: Box, axes: tuple[str, str], epsg: int, **kw) -> Grid:
    """WCS 2.0 GetCoverage in the coverage's own projection and cells."""
    left, bottom, right, top = box
    params = {
        "service": "WCS",
        "version": "2.0.1",
        "request": "GetCoverage",
        "coverageId": coverage,
        "format": "image/tiff",
        "subset": [f"{axes[0]}({left:.10g},{right:.10g})", f"{axes[1]}({bottom:.10g},{top:.10g})"],
    }
    return fetch_tiff(url, params, epsg, **kw)


def image_server(url: str, box: Box, step: float, epsg: int, **kw) -> Grid:
    """ArcGIS ImageServer exportImage with nearest cells, so that native cells pass through unchanged."""
    left, bottom, right, top = box
    params = {
        "bbox": f"{left:.10g},{bottom:.10g},{right:.10g},{top:.10g}",
        "bboxSR": epsg,
        "imageSR": epsg,
        "size": f"{round((right - left) / step)},{round((top - bottom) / step)}",
        "format": "tiff",
        "pixelType": "F32",
        "noData": -9999,
        "interpolation": "RSP_NearestNeighbor",
        "f": "image",
    }
    g = fetch_tiff(url + "/exportImage", params, epsg, **kw)
    if abs(g.step - step) > 1e-3 or abs(g.left - left) > step or abs(g.top - top) > step:
        raise AgentMapError(f"{url.split('/')[2]} returned another area than the one asked for")
    return g


def cog_window(url: str, box: Box, epsg: int, max_age_days: float = 30) -> Grid | None:
    """The part of a remote cloud-optimized GeoTIFF inside the box, read by HTTP ranges and cached.

    None when the file does not reach into the box.
    """
    import rasterio
    from rasterio.errors import RasterioError
    from rasterio.windows import Window

    name = hashlib.sha256(repr((url, tuple(round(v, 3) for v in box))).encode()).hexdigest()[:40]
    path = net.cache_dir() / "cog" / f"{name}.npz"
    if path.exists() and time.time() - path.stat().st_mtime < max_age_days * 86400:
        with np.load(path) as f:
            left, top, step = f["at"]
            return Grid(f["z"], float(left), float(top), float(step), epsg) if f["z"].size else None
    options = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "GDAL_HTTP_MAX_RETRY": "3",
        "GDAL_HTTP_RETRY_DELAY": "2",
        "GDAL_HTTP_TIMEOUT": "60",
        "GDAL_HTTP_USERAGENT": "agentmap/0.0 (open source mapping library)",
    }
    try:
        with rasterio.Env(**options), rasterio.open(f"/vsicurl/{url}") as d:
            t = d.transform
            left, bottom, right, top = box
            c0, c1 = max(round((left - t.c) / t.a), 0), min(round((right - t.c) / t.a), d.width)
            r0, r1 = max(round((t.f - top) / t.a), 0), min(round((t.f - bottom) / t.a), d.height)
            at = t.c + c0 * t.a, t.f - r0 * t.a, t.a
            if c0 < c1 and r0 < r1:
                z = clean(d.read(1, window=Window(c0, r0, c1 - c0, r1 - r0)), d.nodata)
            else:
                z = np.empty((0, 0), np.float32)
    except RasterioError as e:
        raise AgentMapError(f"{url.split('/')[2]} did not deliver {url.rsplit('/', 1)[1]} ({e})") from e
    buf = io.BytesIO()
    np.savez_compressed(buf, z=z, at=np.array(at))
    net.put_atomic(path, buf.getvalue())
    return Grid(z, *at, epsg) if z.size else None


def together(*jobs: Callable, workers: int = 4) -> list:
    """Run a few requests side by side; the first failure is raised."""
    with ThreadPoolExecutor(workers) as pool:
        return [f.result() for f in [pool.submit(j) for j in jobs]]


def survey(
    dsm: Grid | None,
    dtm: Grid | None,
    *,
    source: str,
    license: License,
    error: float,
    vertical: str,
    **about,
) -> Survey | None:
    """Wrap up; None when neither grid holds a single height."""
    from datetime import UTC, datetime

    dsm, dtm = (g if has_data(g) else None for g in (dsm, dtm))
    if dsm is None and dtm is None:
        return None
    native = about.pop("native_step", None) or (dsm or dtm).step
    seen = Provenance(source=source, license=license, retrieved_at=datetime.now(UTC), **about)
    return Survey(dsm, dtm, seen, error, vertical, native)
