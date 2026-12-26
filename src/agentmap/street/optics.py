"""Exact image geometry: from any picture with a known pose to any view of the same rays.

World axes are east, north, up. Camera axes are right, up, forward.
Heading is clockwise from north, pitch is up, roll is the camera turned clockwise as seen from behind it.
Pixel centres are at half-integers: pixel 0 covers [0, 1).
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

from agentmap.core import AgentMapError, Camera, Projection

STRIP = 256  # rows


def rotation(heading: float, pitch: float = 0.0, roll: float = 0.0) -> np.ndarray:
    """World to camera: the rows are the camera's right, up and forward axes in the world."""
    h, p, r = (math.radians(a) for a in (heading, pitch, roll))
    forward = np.array([math.sin(h) * math.cos(p), math.cos(h) * math.cos(p), math.sin(p)])
    right = np.array([math.cos(h), -math.sin(h), 0.0])
    up = np.cross(right, forward)
    return np.stack([right * math.cos(r) - up * math.sin(r), right * math.sin(r) + up * math.cos(r), forward])


def angles(matrix: np.ndarray) -> tuple[float, float, float]:
    """Heading, pitch and roll of a world-to-camera matrix; the inverse of `rotation`."""
    right, up, forward = matrix
    pitch = math.asin(float(np.clip(forward[2], -1, 1)))
    heading = math.atan2(forward[0], forward[1])
    level_right = np.array([math.cos(heading), -math.sin(heading), 0.0])
    level_up = np.cross(level_right, forward)
    roll = math.atan2(float(up @ level_right), float(up @ level_up))
    return math.degrees(heading) % 360, math.degrees(pitch), math.degrees(roll)


def camera_rotation(camera: Camera) -> np.ndarray:
    if camera.heading is None:
        raise AgentMapError("this picture has no recorded heading, so it cannot be turned towards a target")
    return rotation(camera.heading, camera.pitch or 0.0, camera.roll or 0.0)


def view_rays(
    heading: float, pitch: float, hfov: float, width: int, height: int, roll: float = 0.0
) -> np.ndarray:
    """World directions through every pixel of a perspective view; shape (height, width, 3)."""
    f = width / 2 / math.tan(math.radians(hfov) / 2)
    x = (np.arange(width, dtype=np.float32) + 0.5 - width / 2) / f
    y = (height / 2 - np.arange(height, dtype=np.float32) - 0.5) / f
    m = rotation(heading, pitch, roll).astype(np.float32)
    return x[None, :, None] * m[0] + y[:, None, None] * m[1] + m[2]


def plane_rays(
    eye: np.ndarray, corner: np.ndarray, along: np.ndarray, up: np.ndarray, width: int, height: int, px: float
) -> np.ndarray:
    """World directions from `eye` to a grid on a flat surface, `px` metres per pixel.

    `corner` is the top left of the output, `along` the unit vector towards its right, `up` its up.
    """
    a = (np.arange(width, dtype=np.float32) + 0.5) * px
    b = (np.arange(height, dtype=np.float32) + 0.5) * px
    start = (np.asarray(corner) - np.asarray(eye)).astype(np.float32)
    along, up = np.asarray(along, np.float32), np.asarray(up, np.float32)
    return start + a[None, :, None] * along - b[:, None, None] * up


def pixels_of(rays: np.ndarray, camera: Camera, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Where world directions land in a picture of `size` (width, height); NaN where it does not look."""
    if rays.ndim == 3 and rays.shape[0] > STRIP:  # turning all at once takes several times their memory
        out = np.empty((2, *rays.shape[:2]), np.float32)
        for k in range(0, rays.shape[0], STRIP):
            out[:, k : k + STRIP] = pixels_of(rays[k : k + STRIP], camera, size)
        return out[0], out[1]
    w, h = size
    m = camera_rotation(camera).astype(np.float32)
    x, y, z = np.moveaxis(rays @ m.T, -1, 0)
    if camera.projection == Projection.EQUIRECTANGULAR:
        u = (np.arctan2(x, z) / (2 * np.pi) + 0.5) * w
        v = (0.5 - np.arctan2(y, np.hypot(x, z)) / np.pi) * h
        return u, v
    if camera.projection == Projection.PERSPECTIVE:
        if not camera.hfov:
            raise AgentMapError("this picture has no known field of view, so it cannot be reprojected")
        f = w / 2 / math.tan(math.radians(camera.hfov) / 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            u = np.where(z > 1e-6, w / 2 + f * x / z, np.nan)
            v = np.where(z > 1e-6, h / 2 - f * y / z, np.nan)
        outside = ~((u >= 0) & (u <= w) & (v >= 0) & (v <= h))
        u[outside] = np.nan
        return u, v
    raise AgentMapError(f"{camera.projection} pictures cannot be reprojected yet")


def density(camera: Camera, width: int) -> float:
    """Pixels per degree at the centre of a picture."""
    if camera.projection == Projection.EQUIRECTANGULAR:
        return width / 360
    return width / 2 / math.tan(math.radians(camera.hfov or 60) / 2) * math.pi / 180


def sample(image: np.ndarray, u: np.ndarray, v: np.ndarray, *, wrap: bool) -> np.ndarray:
    """Cubic interpolation of an RGB uint8 image at pixel positions; black where NaN.

    `wrap` joins the left and right edge, as a full panorama does. Without OpenCV it is the same but slow.
    """
    h, w = image.shape[:2]
    try:
        import cv2
    except ImportError:
        cv2 = None
    if cv2 is not None and max(h, w) < 32_000:
        if wrap:
            image = np.concatenate([image[:, -4:], image, image[:, :4]], axis=1)
            u = u % w + 4
        ok = np.isfinite(u) & np.isfinite(v)
        x, y = (np.where(ok, m, 0).astype(np.float32) - 0.5 for m in (u, v))
        out = cv2.remap(image, x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        out[~ok] = 0
        return out
    out = np.zeros((*u.shape, 3), np.uint8)
    flat = image.reshape(-1, 3)
    for row in range(0, u.shape[0], 64):
        uu, vv = u[row : row + 64] - 0.5, v[row : row + 64] - 0.5
        ok = np.isfinite(uu)
        uu, vv = np.where(ok, uu, 0), np.where(ok, vv, 0)
        x0, y0 = np.floor(uu).astype(np.int32), np.floor(vv).astype(np.int32)
        wx, wy = _cubic(uu - x0), _cubic(vv - y0)
        xs = [(x0 + i) % w if wrap else np.clip(x0 + i, 0, w - 1) for i in (-1, 0, 1, 2)]
        acc = np.zeros((*uu.shape, 3), np.float32)
        for j in range(4):
            line = np.clip(y0 + j - 1, 0, h - 1) * w
            part = np.zeros_like(acc)
            for i in range(4):
                part += np.take(flat, line + xs[i], axis=0) * wx[i][..., None]
            acc += part * wy[j][..., None]
        acc[~ok] = 0
        out[row : row + 64] = np.clip(acc + 0.5, 0, 255).astype(np.uint8)
    return out


def _cubic(t: np.ndarray) -> list[np.ndarray]:
    t = t.astype(np.float32)
    t2, t3 = t * t, t * t * t
    return [
        0.5 * (-t3 + 2 * t2 - t),
        0.5 * (3 * t3 - 5 * t2 + 2),
        0.5 * (-3 * t3 + 4 * t2 + t),
        0.5 * (t3 - t2),
    ]


def reproject(image: Image.Image, camera: Camera, rays: np.ndarray, out_density: float) -> Image.Image:
    """Look along `rays` in a picture. `out_density` is the output's pixels per degree at its centre.

    A source much finer than the output is reduced first, so that fine railings and shutters do not alias.
    Only the part of the source that is looked at is touched.
    """
    width, height = image.size
    u, v = pixels_of(rays, camera, image.size)
    seen = np.isfinite(u)
    if not seen.any():
        return Image.new("RGB", (u.shape[1], u.shape[0]))
    shift = 0
    if camera.projection == Projection.EQUIRECTANGULAR:
        # Turn the panorama so that its seam lies behind the view.
        shift = int(u[u.shape[0] // 2, u.shape[1] // 2]) - width // 2
        u = (u - shift) % width
    margin = 8
    left, right = max(0, int(np.nanmin(u)) - margin), min(width, int(np.nanmax(u)) + margin)
    top, bottom = max(0, int(np.nanmin(v)) - margin), min(height, int(np.nanmax(v)) + margin)
    if shift:
        start = (left + shift) % width
        size = right - left
        part = Image.new("RGB", (size, bottom - top))
        first = min(size, width - start)
        part.paste(image.crop((start, top, start + first, bottom)), (0, 0))
        if first < size:
            part.paste(image.crop((0, top, size - first, bottom)), (first, 0))
    else:
        part = image.crop((left, top, right, bottom)).convert("RGB")
    u, v = u - left, v - top
    ratio = density(camera, width) / out_density / 1.1
    if ratio > 1.15:
        size = max(1, round(part.width / ratio)), max(1, round(part.height / ratio))
        u, v = u * (size[0] / part.width), v * (size[1] / part.height)
        part = part.resize(size, Image.Resampling.LANCZOS, reducing_gap=3.0)
    # A full turn (looking straight up or down) needs both edges joined; otherwise they are out of sight.
    wrap = camera.projection == Projection.EQUIRECTANGULAR and right - left == width
    return Image.fromarray(sample(np.asarray(part), u, v, wrap=wrap))
