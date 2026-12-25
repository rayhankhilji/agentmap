"""Global, open, modelled building heights: what satellites and machine learning say where nobody measured.

These are weak witnesses, checked against laser in three places (see CHECKED). They tell a district of towers
from one of villas. For a single building none was reliably better than the median height of the area, so none
should overrule a tagged height, a floor count or a laser. `error` is only what a source states about a record;
none of these three states one. `checked_error` is what we measured.

globfp   one height per outline, 2020 (3D-GloBFP). Whole grid tiles are downloaded, 0.1 to 250 MB, then cached.
wsf3d    mean building height in 90 m cells, radar of 2011 to 2013 (DLR WSF3D). Newer buildings are missing.
tempo    building height in 76 m cells, end of 2023 (Microsoft, from PlanetScope).

Looked at and left out: GlobalBuildingAtlas heights (CC BY-NC), Google Open Buildings 2.5D Temporal (only part
of the global south), UT-GLOBUS (archives of 5 to 16 GB per continent), GHSL (service down when this was written).
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import struct
import time
import uuid
import zipfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np

from agentmap.core import AgentMapError, License, Provenance, http
from agentmap.ground.grid import Bounds

ROOF_TOP = "roof top"
CELL_MEAN = "mean over the buildings in the cell"

# (bias, RMSE, correlation, RMSE of guessing the area's median height) per building, metres, December 2026:
# Sharjah, 10 x 13 km, against ICESat-2; La Defense and the Louvre, 2 x 2 km each, against airborne lidar.
CHECKED = {
    "globfp": {
        "sharjah": (10.0, 13.2, 0.67, 10.1),
        "la_defense": (4.7, 15.5, 0.62, 19.5),
        "louvre": (3.6, 9.6, 0.04, 4.1),
    },
    "wsf3d": {
        "sharjah": (-2.3, 12.0, 0.58, 13.6),
        "la_defense": (0.9, 18.5, 0.58, 22.2),
        "louvre": (-7.6, 9.9, 0.26, 4.3),
    },
    "tempo": {
        "sharjah": (-4.7, 12.0, 0.57, 12.6),
        "la_defense": (-10.2, 21.3, 0.57, 22.2),
        "louvre": (-5.3, 7.3, 0.27, 4.3),
    },
}


@dataclass
class HeightRecord:
    footprint: Any  # shapely geometry in degrees (lon, lat): the outline, or the raster cell
    height: float  # metres above ground
    error: float | None  # one-sigma error in metres stated by the source for its product, None if unstated
    meaning: str  # what the height refers to: ROOF_TOP or CELL_MEAN
    year: int | None  # when the source looked at the place
    provenance: Provenance
    per_building: bool = True  # False when `footprint` is a raster cell shared by several buildings

    @property
    def checked_error(self) -> float | None:
        """The largest RMSE found for this source in the places of CHECKED, metres. None if never checked."""
        found = CHECKED.get(self.provenance.source)
        return max(rmse for _, rmse, _, _ in found.values()) if found else None


# --------------------------------------------------------------------------------------------- 3D-GloBFP

_FIGSHARE = "https://api.figshare.com/v2/articles/{}"
_GLOBFP_PARTS = (
    28879733, 28881749, 28882700, 28889813, 28890593, 28891631, 28903454, 28903853, 28904453, 28906499
)  # fmt: skip
_GLOBFP_NAME = re.compile(r"(\d+)_(-?[\d.]+)_(-?[\d.]+)_(-?[\d.]+)_(-?[\d.]+)_")
GLOBFP_LICENSE = License(
    id="CC-BY-4.0",
    url="https://zenodo.org/records/15459025",
    attribution="3D-GloBFP, Che et al. 2024, Earth Syst. Sci. Data 16, 5357-5374",
    commercial=True,
    derivatives=True,
)


def globfp(where: Bounds, max_mb: float = 250) -> list[HeightRecord]:
    """3D-GloBFP outlines with modelled heights. Tiles above `max_mb` raise instead of downloading."""
    out: list[HeightRecord] = []
    for part in _GLOBFP_PARTS:
        listing = http.get_json(_FIGSHARE.format(part), max_age_s=90 * http.DAY)
        for f in listing.get("files", []):
            m = _GLOBFP_NAME.match(f["name"])
            if not m:
                continue
            w, s, e, n = (float(v) for v in m.groups()[1:])
            if not Bounds(s, w, n, e).intersects(where):
                continue
            path = http.cache_dir() / "ground" / "globfp" / f["name"]
            if not path.exists():
                if f["size"] > max_mb * 1e6:
                    raise AgentMapError(
                        f"3D-GloBFP tile {f['name']} is {f['size'] / 1e6:.0f} MB, above the limit of {max_mb:.0f}"
                    )
                http.download(f["download_url"], path)
            prov = partial(
                Provenance,
                source="globfp",
                url="https://zenodo.org/records/15459025",
                license=GLOBFP_LICENSE,
            )
            for geometry, row in read_shapes(path, where):
                height = float(row.get("Height") or 0)
                if height > 0 and not geometry.is_empty:
                    ident = str(row.get("FID", row.get("fid", ""))).split(".")[0]
                    out.append(
                        HeightRecord(
                            geometry, height, None, ROOF_TOP, 2020, prov(source_id=f"{m.group(1)}/{ident}")
                        )
                    )
    return out


def read_shapes(archive, where: Bounds) -> Iterator[tuple[Any, dict[str, str]]]:
    """Polygons of a zipped shapefile that touch `where`, with their attributes. Reads headers only for the rest."""
    import shapely

    with zipfile.ZipFile(archive) as z:
        shp_name = next(n for n in z.namelist() if n.endswith(".shp"))
        shp, dbf = z.read(shp_name), z.read(shp_name[:-3] + "dbf")
    count, head, size = struct.unpack("<IHH", dbf[4:12])
    fields, at = [], 32
    while dbf[at] != 13:
        fields.append((dbf[at : at + 11].split(b"\0")[0].decode(), dbf[at + 16]))
        at += 32
    pos, i = 100, 0
    while pos < len(shp) and i < count:
        length = struct.unpack(">i", shp[pos + 4 : pos + 8])[0] * 2
        body = pos + 8
        if struct.unpack("<i", shp[body : body + 4])[0] in (5, 15, 25):
            w, s, e, n = struct.unpack("<4d", shp[body + 4 : body + 36])
            if w <= where.east and e >= where.west and s <= where.north and n >= where.south:
                parts, points = struct.unpack("<2i", shp[body + 36 : body + 44])
                starts = [*struct.unpack(f"<{parts}i", shp[body + 44 : body + 44 + 4 * parts]), points]
                xy = np.frombuffer(shp, "<f8", 2 * points, body + 44 + 4 * parts).reshape(-1, 2)
                rings = [xy[a:b] for a, b in zip(starts, starts[1:], strict=False) if b - a >= 4]
                geometry = shapely.Polygon()
                for ring in rings:  # even-odd, so holes come out whichever way they run
                    geometry = geometry.symmetric_difference(shapely.Polygon(ring).buffer(0))
                row, k = {}, head + i * size + 1
                for name, width in fields:
                    row[name] = dbf[k : k + width].decode("latin-1").strip()
                    k += width
                yield geometry, row
        pos = body + length
        i += 1


# ---------------------------------------------------------------------------------------------- rasters


def window(url: str, where: Bounds, max_age_days: float = 90) -> tuple[np.ndarray, tuple, int] | None:
    """The cells of a remote GeoTIFF that cover the box: values [band, row, col] with NaN for no data, the
    affine transform and the EPSG code. Range requests only, cached. None when the file or the place is absent."""
    key = hashlib.sha256(repr((url, where)).encode()).hexdigest()[:40]
    path = http.cache_dir() / "ground" / "windows" / f"{key}.npz"
    if path.exists() and time.time() - path.stat().st_mtime < max_age_days * 86400:
        with np.load(path) as f:
            return f["a"], tuple(f["t"]), int(f["epsg"])
    import rasterio
    from rasterio.warp import transform_bounds
    from rasterio.windows import Window, from_bounds

    options = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "GDAL_HTTP_TIMEOUT": "60",
        "GDAL_HTTP_MAX_RETRY": "2",
    }
    try:
        with rasterio.Env(**options), rasterio.open(f"/vsicurl/{url}") as d:
            epsg = d.crs.to_epsg() or 4326
            box = transform_bounds(4326, epsg, where.west, where.south, where.east, where.north)
            w = from_bounds(*box, d.transform)
            c0, r0 = max(0, math.floor(w.col_off)), max(0, math.floor(w.row_off))
            c1 = min(d.width, math.ceil(w.col_off + w.width))
            r1 = min(d.height, math.ceil(w.row_off + w.height))
            if c1 <= c0 or r1 <= r0:
                return None
            win = Window(c0, r0, c1 - c0, r1 - r0)
            a = d.read(window=win).astype(np.float32)
            if d.nodata is not None:
                a[a == np.float32(d.nodata)] = np.nan
            t = tuple(d.window_transform(win))[:6]
    except rasterio.errors.RasterioIOError as e:
        if "404" in str(e) or "does not exist" in str(e):
            return None
        raise AgentMapError(f"{url.split('/')[2]} did not answer the request ({e})") from e
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.stem}.{uuid.uuid4().hex}.npz")
    np.savez_compressed(part, a=a, t=np.array(t), epsg=epsg)
    os.replace(part, path)
    return a, t, epsg


def _cells(height: np.ndarray, t: tuple, epsg: int) -> Iterator[tuple[Any, float]]:
    import shapely
    from pyproj import Transformer

    back = Transformer.from_crs(epsg, 4326, always_xy=True).transform
    for r, c in zip(*np.nonzero(height > 0), strict=True):
        x0, y0 = t[2] + c * t[0], t[5] + r * t[4]
        w, n = back(x0, y0)
        e, s = back(x0 + t[0], y0 + t[4])
        yield shapely.box(w, s, e, n), float(height[r, c])


_WSF3D = "https://download.geoservice.dlr.de/WSF3D/files/global/WSF3D_V02_BuildingHeight.tif"


def wsf3d(where: Bounds) -> list[HeightRecord]:
    got = window(_WSF3D, where)
    if got is None:
        return []
    prov = Provenance(
        source="wsf3d",
        url="https://download.geoservice.dlr.de/WSF3D/files/",
        license=License(
            id="CC-BY-4.0",
            url="https://download.geoservice.dlr.de/WSF3D/files/READMEs/README_BuildingHeight.txt",
            attribution="WSF3D, DLR, Esch et al. 2022",
            commercial=True,
            derivatives=True,
        ),
    )
    a, t, epsg = got
    return [HeightRecord(g, h, None, CELL_MEAN, 2012, prov, False) for g, h in _cells(a[0] * 0.1, t, epsg)]


_TEMPO = (
    "https://opendata.aiforgood.ai/building-density/v1/2023q4/12-39-p3_ensemble_downsampled/"
    "L15-{x:04d}E-{y:04d}N.tif"
)


def tempo_tiles(where: Bounds) -> list[str]:
    """Tiles are web mercator squares of zoom 11, with rows counted from the south."""

    def at(lat: float, lon: float) -> tuple[int, int]:
        y = 0.5 + math.asinh(math.tan(math.radians(lat))) / (2 * math.pi)
        return int((lon + 180) / 360 * 2048), int(y * 2048)

    (x0, y0), (x1, y1) = at(where.south, where.west), at(where.north, where.east)
    return [_TEMPO.format(x=x, y=y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]


def tempo(where: Bounds) -> list[HeightRecord]:
    prov = Provenance(
        source="tempo",
        url="https://github.com/microsoft/buildings",
        license=License(
            id="CDLA-Permissive-2.0",
            url="https://cdla.dev/permissive-2-0/",
            attribution="Microsoft Building Density & Height Dataset (TEMPO), from Planet imagery",
            commercial=True,
            derivatives=True,
        ),
    )
    out = []
    for url in tempo_tiles(where):
        got = window(url, where)
        if got is not None:
            a, t, epsg = got
            out += [
                HeightRecord(g, h, None, CELL_MEAN, 2023, prov, False) for g, h in _cells(a[1] * 100, t, epsg)
            ]
    return out


SOURCES = {"globfp": globfp, "wsf3d": wsf3d, "tempo": tempo}


def height_claims(where: Bounds, sources: Iterable[str] = ("globfp", "wsf3d", "tempo")) -> list[HeightRecord]:
    """Everything the named sources say about the box. Raises when a service fails, so absent and unreachable
    stay distinct."""
    return [record for name in sources for record in SOURCES[name](where)]
