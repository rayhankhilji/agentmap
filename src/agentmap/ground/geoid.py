"""Sea-level heights to ellipsoidal heights, from the geoid grids of the PROJ project (read by range request)."""

from __future__ import annotations

import numpy as np

from agentmap.core import AgentMapError

from .grid import Bounds, Grid
from .net import cache_dir

CDN = "https://cdn.proj.org/"
# height system -> (grid file, one-sigma error of the grid in metres)
GRIDS = {
    "EPSG:3855": ("us_nga_egm08_25.tif", 0.15),  # EGM2008
    "EPSG:5773": ("us_nga_egm96_15.tif", 0.5),  # EGM96
    "EPSG:5720": ("fr_ign_RAF20.tif", 0.02),  # NGF-IGN69, mainland France
    "EPSG:5709": ("nl_nsgi_nlgeo2018.tif", 0.02),  # NAP, Netherlands
    "EPSG:5703": ("us_noaa_g2018u0.tif", 0.03),  # NAVD88, contiguous United States
    "EPSG:5701": ("uk_os_OSGM15_GB.tif", 0.02),  # Newlyn, Great Britain
    "EPSG:7837": ("de_bkg_gcg2016.tif", 0.02),  # DHHN2016, Germany
    "EPSG:5728": ("ch_swisstopo_chgeo2004_ETRS89_LN02.tif", 0.05),  # LN02, Switzerland
}


def undulation(vertical: str, lat: float, lon: float) -> tuple[float, float]:
    """(ellipsoid minus sea-level height, error) at a point. Falls back to EGM2008 with a larger error."""
    from .surfaces.copernicus import window

    if vertical == "ellipsoid":
        return 0.0, 0.0
    name, error = GRIDS.get(vertical, (GRIDS["EPSG:3855"][0], 0.5))
    stored = cache_dir() / "geoid" / f"{name}_{lat:.2f}_{lon:.2f}.npz"
    if stored.exists():
        f = np.load(stored)
        z, t = f["z"], f["t"]
    else:
        d = 0.15
        part = window(CDN + name, Bounds(lat - d, lon - d, lat + d, lon + d))
        if part is None and lon < 0:  # some grids count longitude from 0 to 360
            part = window(CDN + name, Bounds(lat - d, lon + 360 - d, lat + d, lon + 360 + d))
            part = part and (part[0], part[1] - 360, *part[2:])
        if part is None or np.isnan(part[0]).all():
            if vertical == "EPSG:3855":
                raise AgentMapError(f"no geoid height at {lat}, {lon}")
            return undulation("EPSG:3855", lat, lon)[0], 0.5
        z, t = part[0], np.array(part[1:])
        stored.parent.mkdir(parents=True, exist_ok=True)
        np.savez(stored, z=z, t=t)
    grid = Grid(z, t[0], t[1], t[2], 4326, step_y=t[3])
    return float(grid.sample(np.array([lon]), np.array([lat]))[0]), error
