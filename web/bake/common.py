"""Coordinates and readers shared by the bake. Local frame: x east, y north in metres around CENTRE; z is the
IGN69 height above sea level, which is what the laser scan uses."""

import json
import math
from pathlib import Path

import numpy as np
from pyproj import Transformer

CENTRE = (48.8600, 2.3410)
GEOID = 44.0  # metres between the ellipsoid and IGN69 in central Paris, to the nearest decimetre or so
A, E2 = 6378137.0, 0.00669437999014


def enu(lon, lat) -> np.ndarray:
    def ecef(lat, lon):
        p, q = np.radians(lat), np.radians(lon)
        n = A / np.sqrt(1 - E2 * np.sin(p) ** 2)
        return np.stack([n * np.cos(p) * np.cos(q), n * np.cos(p) * np.sin(q), n * (1 - E2) * np.sin(p)], -1)

    d = ecef(np.asarray(lat, float), np.asarray(lon, float)) - ecef(*map(np.float64, CENTRE))
    p, q = map(math.radians, CENTRE)
    sp, cp, sq, cq = math.sin(p), math.cos(p), math.sin(q), math.cos(q)
    return np.stack([d @ [-sq, cq, 0], d @ [-sp * cq, -sp * sq, cp]], -1)


def laser(cache: Path):
    """Points (n, 3) in the local frame and their LAS class: 1 other, 2 ground, 3-5 vegetation, 6 building."""
    f = np.load(cache / "laser.npz")
    lon, lat = Transformer.from_crs(2154, 4326, always_xy=True).transform(f["x"], f["y"])
    return np.column_stack([enu(lon, lat), f["z"]]), f["c"]


def _fraction(s) -> float:
    a, b = (str(s).split("/") + ["1"])[:2]
    return float(a) / float(b)


def viewpoints(cache: Path) -> list[dict]:
    out = []
    for f in json.loads((cache / "photos.json").read_text())["features"]:
        p, exif = f["properties"], f["properties"]["exif"]
        optics = p.get("pers:interior_orientation", {})
        lon, lat = f["geometry"]["coordinates"]
        x, y = enu(lon, lat)
        licence = next((link["href"] for link in f["links"] if link["rel"] == "license"), None)
        page = next((link["href"] for link in f["links"] if link["rel"] == "self"), None)
        out.append(
            dict(
                id=f["id"], x=float(x), y=float(y), z=_fraction(exif.get("Exif.GPSInfo.GPSAltitude", "80")) - GEOID,
                h=_fraction(exif.get("Exif.GPSInfo.GPSImgDirection", p.get("view:azimuth", 0))),
                lat=lat, lon=lon, taken=p["datetime"], fov=optics.get("field_of_view"),
                size=optics.get("sensor_array_dimensions"), error=p.get("quality:horizontal_accuracy"),
                licence=p["license"], licence_url=licence, page=page,
                by=(f.get("providers") or [{}])[-1].get("name"),
                sd=f["assets"]["sd"]["href"], hd=f["assets"]["hd"]["href"],
            )
        )  # fmt: skip
    return out
