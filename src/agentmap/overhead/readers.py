"""From a `Source` to pixels: one reader per kind of service, all returning a north-up picture in metres."""

from __future__ import annotations

import io
import math
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image

from agentmap.core import AgentMapError, LatLon

from . import proj
from .cog import Cog
from .model import Access, Source
from .net import get

Image.MAX_IMAGE_PIXELS = 200_000_000

# Projections whose authority puts north first; WMS 1.3.0 follows it, everything else is east first.
_NORTH_FIRST = {4326, 4258, 2180, 3035, 3059, 3346, 3301, 31466, 31467, 31468, 31469, 5514, 3844, 2193, 3879}


@dataclass
class Raster:
    """Pixels as a service gave them. `left`, `top` is the outer corner of the first one."""

    rgb: np.ndarray  # [h, w, 3] uint8
    valid: np.ndarray  # [h, w] bool
    epsg: int
    left: float
    top: float
    step_x: float
    step_y: float


@dataclass
class Window:
    """A rectangle on the ground: `width` x `height` metres around a point, its top edge towards `heading`."""

    center: LatLon
    width: float
    height: float
    step: float  # metres per pixel
    heading: float = 0.0

    @property
    def shape(self) -> tuple[int, int]:
        return max(1, round(self.height / self.step)), max(1, round(self.width / self.step))

    def grid(self) -> tuple[np.ndarray, np.ndarray]:
        """Metres east and north of the centre, for every pixel centre."""
        h, w = self.shape
        return self._turned(
            *np.meshgrid(
                ((np.arange(w) + 0.5) / w - 0.5) * self.width, (0.5 - (np.arange(h) + 0.5) / h) * self.height
            )
        )

    def _turned(self, right: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s, c = math.sin(math.radians(self.heading)), math.cos(math.radians(self.heading))
        return right * c + up * s, up * c - right * s

    def box(self, epsg: int) -> tuple[float, float, float, float]:
        """left, bottom, right, top in a projection, large enough to hold the rectangle."""
        t = np.linspace(-0.5, 0.5, 9)
        x, y = self._turned(*np.meshgrid(t * self.width, t * self.height))
        lat, lon = proj.from_local(self.center, x, y)
        px, py = proj.project(epsg, lat, lon)
        return float(px.min()), float(py.min()), float(px.max()), float(py.max())

    def direct(self, epsg: int) -> bool:
        """Whether this projection's own pixels are the ones asked for, to a tenth of a pixel or so."""
        return (
            epsg in proj.MERCATOR
            and not self.heading
            and max(self.width, self.height) < 5000
            and abs(self.center.lat) < 75
        )


def _image(data: bytes, host: str) -> tuple[np.ndarray, np.ndarray]:
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except Exception as e:
        text = re.sub(r"<[^>]+>|\s+", " ", data[:3000].decode("utf-8", "replace"))
        raise AgentMapError(f"{host} sent no picture: {re.sub(' +', ' ', text).strip()[:200]!r}") from e
    if im.mode in ("I;16", "I", "F"):
        raise AgentMapError(f"{host} sent a picture with {im.mode} samples")
    alpha = "A" in im.mode or "transparency" in im.info
    a = np.asarray(im.convert("RGBA"))
    return a[..., :3], a[..., 3] > 127 if alpha else np.ones(a.shape[:2], bool)


def _host(url: str) -> str:
    return url.split("/")[2]


def _exported(a: Access, w: Window, ask: Callable[[tuple, int, int], bytes]) -> Raster:
    """Services that draw any box at any size: asked for exactly the pixels wanted, in parts if too many."""
    if w.direct(a.epsg):
        x, y = proj.project(a.epsg, w.center.lat, w.center.lon)
        k = proj.units_per_metre(a.epsg, w.center.lat, w.center.lon)
        box = (x - w.width / 2 * k, y - w.height / 2 * k, x + w.width / 2 * k, y + w.height / 2 * k)
        ny, nx = w.shape
    else:
        box = w.box(a.epsg)
        k = proj.units_per_metre(a.epsg, w.center.lat, w.center.lon)
        ky = 1 / 111_200 if a.epsg in proj.DEGREES else k
        nx, ny = math.ceil((box[2] - box[0]) / (w.step * k)), math.ceil((box[3] - box[1]) / (w.step * ky))
    left, bottom, right, top = map(float, box)
    sx, sy = (right - left) / nx, (top - bottom) / ny
    rgb, valid = np.zeros((ny, nx, 3), np.uint8), np.zeros((ny, nx), bool)
    parts = [(r, c) for r in range(0, ny, a.max_px) for c in range(0, nx, a.max_px)]

    def load(part):
        r, c = part
        h, v = min(a.max_px, ny - r), min(a.max_px, nx - c)
        data = ask((left + c * sx, top - (r + h) * sy, left + (c + v) * sx, top - r * sy), v, h)
        pixels, ok = _image(data, _host(a.url))
        if pixels.shape[:2] != (h, v):
            raise AgentMapError(
                f"{_host(a.url)} sent {pixels.shape[1]} x {pixels.shape[0]} pixels, not {v} x {h}"
            )
        rgb[r : r + h, c : c + v], valid[r : r + h, c : c + v] = pixels, ok

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(load, parts))
    return Raster(rgb, valid, a.epsg, left, top, sx, sy)


def _wms(a: Access, w: Window) -> Raster:
    def ask(box, nx, ny):
        flip = a.version == "1.3.0" and a.epsg in _NORTH_FIRST
        b = (box[1], box[0], box[3], box[2]) if flip else box
        return get(
            a.url,
            {
                "SERVICE": "WMS",
                "VERSION": a.version,
                "REQUEST": "GetMap",
                "LAYERS": a.layer or "",
                "STYLES": a.style,
                "CRS" if a.version == "1.3.0" else "SRS": f"EPSG:{a.epsg}",
                "BBOX": ",".join(f"{v:.9g}" if a.epsg in proj.DEGREES else f"{v:.4f}" for v in b),
                "WIDTH": nx,
                "HEIGHT": ny,
                "FORMAT": a.format,
                **a.params,
            },
            a.headers,
        )

    return _exported(a, w, ask)


def _arcgis(a: Access, w: Window) -> Raster:
    def ask(box, nx, ny):
        params = {
            "bbox": ",".join(f"{v:.9g}" if a.epsg in proj.DEGREES else f"{v:.4f}" for v in box),
            "bboxSR": a.epsg,
            "imageSR": a.epsg,
            "size": f"{nx},{ny}",
            "format": a.format.split("/")[-1].replace("jpeg", "jpgpng"),
            "f": "image",
        }
        if a.layer:
            params["layers"] = a.layer
        if a.kind == "arcgis_map":
            params["transparent"] = "true"
        end = "exportImage" if a.kind == "arcgis_image" else "export"
        return get(f"{a.url.rstrip('/')}/{end}", params | a.params, a.headers)

    return _exported(a, w, ask)


def _tiles(a: Access, w: Window) -> Raster:
    g, k = a.grid, proj.units_per_metre(a.grid.epsg if a.grid else 3857, w.center.lat, w.center.lon)
    if g:
        epsg, size, (x0, y0), steps = g.epsg, g.tile, g.origin, g.resolutions
        first = 0
    else:
        epsg, size, half = 3857, a.tile, math.pi * proj.A
        x0, y0, first = -half, half, a.min_zoom
        deepest = 22 if a.max_zoom is None else a.max_zoom
        steps = [2 * half / size / 2**z for z in range(first, deepest + 1)]
    # The coarsest level that still has the detail asked for; a quarter coarser is not worth four times the tiles.
    level = next((i for i, s in enumerate(steps) if s <= w.step * k * 1.25), len(steps) - 1)
    step = steps[level]
    left, bottom, right, top = w.box(epsg)
    c0, c1 = math.floor((left - x0) / step / size), math.floor((right - x0) / step / size)
    r0, r1 = math.floor((y0 - top) / step / size), math.floor((y0 - bottom) / step / size)
    if (c1 - c0 + 1) * (r1 - r0 + 1) > 400:
        raise AgentMapError(f"{a.url} would need more than 400 tiles for this picture")
    name = g.levels[level] if g and g.levels else str(level + first)
    rgb = np.zeros(((r1 - r0 + 1) * size, (c1 - c0 + 1) * size, 3), np.uint8)
    valid = np.zeros(rgb.shape[:2], bool)
    errors = []

    def load(rc):
        r, c = rc
        x = c % 2 ** int(name) if not g else c
        url = a.url.replace("{z}", name).replace("{x}", str(x)).replace("{y}", str(r))
        if "{-y}" in url:
            url = url.replace("{-y}", str(2 ** int(name) - 1 - r))
        try:
            pixels, ok = _image(get(url, a.params, a.headers), _host(url))
        except AgentMapError as e:  # a missing tile is an ordinary way of saying "no picture here"
            errors.append(e)
            return
        if pixels.shape[0] != size:
            raise AgentMapError(f"{_host(url)} sends tiles of {pixels.shape[0]} pixels, not {size}")
        at = slice((r - r0) * size, (r - r0 + 1) * size), slice((c - c0) * size, (c - c0 + 1) * size)
        rgb[at], valid[at] = pixels, ok

    jobs = [(r, c) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]
    rows, cols = r1 - r0 + 1, c1 - c0 + 1
    first = {(r0 + rows * i // 4, c0 + cols * j // 4) for i, j in ((2, 2), (1, 1), (1, 3), (3, 1), (3, 3))}
    first = first if len(jobs) > 12 else set(jobs)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(load, first))
        if len(errors) < len(first):  # where five tiles far apart are missing, the others are not asked for
            list(pool.map(load, [j for j in jobs if j not in first]))
            first = jobs
    if len(errors) == len(first):
        raise errors[0]
    return Raster(rgb, valid, epsg, x0 + c0 * step * size, y0 - r0 * step * size, step, step)


def cog(url: str, w: Window) -> Raster:
    f = Cog(url)
    k = proj.units_per_metre(f.epsg, w.center.lat, w.center.lon)
    found = f.window(*w.box(f.epsg), w.step * k)
    if found is None:
        raise AgentMapError("the file does not reach this place")
    pixels, valid, left, top, sx, sy = found
    if pixels.shape[2] < 3:
        pixels = np.repeat(pixels[..., :1], 3, 2)
    pixels = pixels[..., :3]
    if pixels.dtype != np.uint8:
        seen = pixels[valid]
        lo, hi = np.percentile(seen, (1, 99)) if seen.size else (0, 1)
        pixels = np.clip((pixels.astype(np.float32) - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    return Raster(pixels, valid, f.epsg, left, top, sx, sy)


READERS: dict[str, Callable[[Access, Window], Raster]] = {
    "wms": _wms,
    "arcgis_image": _arcgis,
    "arcgis_map": _arcgis,
    "tiles": _tiles,
    "cog": lambda a, w: cog(a.url, w),
}


def read(source: Source, w: Window) -> tuple[np.ndarray, np.ndarray]:
    """(rgb, valid) on the window's own pixels. Raises AgentMapError if the source has nothing here."""
    a = source.access
    if source.shift_m and any(source.shift_m):  # what stands at a point is drawn beside it: read it there
        lat, lon = proj.from_local(w.center, *source.shift_m)
        w = replace(w, center=LatLon(lat=float(lat), lon=float(lon)))
    if a.kind == "stac":
        from .stac import read as reader
    elif a.kind == "custom":
        from . import dynamic

        reader = getattr(dynamic, a.reader)
    else:
        reader = READERS[a.kind]
    raster = reader(a, w)
    if w.direct(raster.epsg) and raster.rgb.shape[:2] == w.shape and a.kind != "tiles":
        rgb, valid = raster.rgb, raster.valid
    else:
        rgb, valid = warp(raster, w)
    if a.paints_gaps and a.kind != "custom":  # the others say themselves where they hold nothing
        valid = valid & ~blank(rgb)
    if a.clip:
        valid = valid & _within(source.area, w)
    rgb = np.where(valid[..., None], rgb, 0).astype(np.uint8)
    large = w.width > 5 * source.gsd_m
    if valid.mean() < 0.02 or (large and (rgb[valid].reshape(-1, 3).std(0) < 1.0).all()):
        raise AgentMapError(f"{source.name} has no picture here, only an empty one")
    return rgb, valid


def _within(area: dict, w: Window) -> np.ndarray:
    from shapely import contains_xy
    from shapely.geometry import shape

    x, y = w.grid()
    lat, lon = proj.from_local(w.center, x, y)
    return contains_xy(shape(area), lon, lat)


def warp(raster: Raster, w: Window) -> tuple[np.ndarray, np.ndarray]:
    """Resample to the window: averaged where the source is finer, cubic elsewhere."""
    from agentmap.street.optics import sample

    x, y = w.grid()

    def place(rows: slice) -> tuple[np.ndarray, np.ndarray]:
        lat, lon = proj.from_local(w.center, x[rows], y[rows])
        px, py = proj.project(raster.epsg, lat, lon)
        return (px - raster.left) / raster.step_x, (raster.top - py) / raster.step_y

    rgb, valid, n = raster.rgb, raster.valid, len(x)
    u, _ = place(slice(n // 2, n // 2 + 1))
    shrink = int(abs(u[0, -1] - u[0, 0]) / max(u.shape[1] - 1, 1) + 0.3)
    if shrink > 1:
        h, c = rgb.shape[0] // shrink * shrink, rgb.shape[1] // shrink * shrink
        rgb = rgb[:h, :c].reshape(h // shrink, shrink, c // shrink, shrink, 3).mean((1, 3)).astype(np.uint8)
        valid = valid[:h, :c].reshape(h // shrink, shrink, c // shrink, shrink).all((1, 3))
    out, ok = np.empty((*x.shape, 3), np.uint8), np.empty(x.shape, bool)
    for top in range(0, n, 256):  # in strips: a large picture whole would take a gigabyte of coordinates
        rows = slice(top, top + 256)
        u, v = (c / max(shrink, 1) for c in place(rows))
        inside = (u >= 0) & (v >= 0) & (u < rgb.shape[1]) & (v < rgb.shape[0])
        ui, vi = np.clip(u.astype(int), 0, rgb.shape[1] - 1), np.clip(v.astype(int), 0, rgb.shape[0] - 1)
        found = sample(rgb, np.clip(u, 0, rgb.shape[1]), np.clip(v, 0, rgb.shape[0]), wrap=False)
        out[rows], ok[rows] = np.clip(np.asarray(found), 0, 255), inside & valid[vi, ui]
    return out, ok


def clouded(rgb: np.ndarray, block: int = 16) -> float:
    """Share of a picture that is bright, colourless and without any detail."""
    h, w = rgb.shape[0] // block, rgb.shape[1] // block
    if not h or not w:
        return 0.0
    b = rgb[: h * block, : w * block].reshape(h, block, w, block, 3).astype(np.float32)
    mean = b.mean((1, 3))
    white = (mean.min(-1) > 150) & (np.ptp(mean, axis=-1) < 30) & (b.mean(-1).std((1, 3)) < 8)
    return float(white.mean())


def blank(rgb: np.ndarray, block: int = 8) -> np.ndarray:
    """Pixels in flat white or black areas that reach the edge: how services paint 'nothing here'."""
    h, w = rgb.shape[0] // block, rgb.shape[1] // block
    if not h or not w:
        return np.zeros(rgb.shape[:2], bool)
    b = rgb[: h * block, : w * block].reshape(h, block, w, block, 3)
    flat = (b.min((1, 3, 4)) >= 253) | (b.max((1, 3, 4)) <= 3)
    if not flat.any():
        return np.zeros(rgb.shape[:2], bool)
    seen = np.zeros_like(flat)
    seen[[0, -1]], seen[:, [0, -1]] = flat[[0, -1]], flat[:, [0, -1]]
    while True:
        grown = seen.copy()
        grown[1:] |= seen[:-1]
        grown[:-1] |= seen[1:]
        grown[:, 1:] |= seen[:, :-1]
        grown[:, :-1] |= seen[:, 1:]
        grown &= flat
        if (grown == seen).all():
            break
        seen = grown
    if seen.mean() < 0.02:
        return np.zeros(rgb.shape[:2], bool)
    full = np.repeat(np.repeat(seen, block, 0), block, 1)
    return np.pad(full, ((0, rgb.shape[0] - h * block), (0, rgb.shape[1] - w * block)), mode="edge")
