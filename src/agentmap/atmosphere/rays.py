"""Pixels to directions in the world and back, for perspective and equirectangular pictures.

Directions are unit vectors east, north, up (`core.geo`). Every effect works on directions, so a phone photo
and a full panorama go through the same code.
"""

from __future__ import annotations

import cv2
import numpy as np

from agentmap.core import AgentMapError, Camera, Projection


def _axes(camera: Camera) -> np.ndarray:
    """Rows: the camera's right, forward and up axes in the world. Unknown angles count as level and north."""
    h, p, r = np.radians([camera.heading or 0.0, camera.pitch or 0.0, camera.roll or 0.0])
    forward = np.array([np.sin(h) * np.cos(p), np.cos(h) * np.cos(p), np.sin(p)])
    right = np.array([np.cos(h), -np.sin(h), 0.0])
    up = np.cross(right, forward)
    c, s = np.cos(r), np.sin(r)
    return np.stack([c * right - s * up, forward, s * right + c * up])


def focal(camera: Camera, width: int) -> float:
    if not camera.hfov or not 0 < camera.hfov < 170:
        raise AgentMapError("a perspective picture needs its horizontal field of view (camera.hfov, degrees)")
    return width / 2 / np.tan(np.radians(camera.hfov / 2))


def rays(camera: Camera, width: int, height: int) -> np.ndarray:
    """The direction seen by the centre of each pixel, (height, width, 3) float32."""
    x = np.arange(width, dtype=np.float32) + 0.5 - width / 2
    y = height / 2 - 0.5 - np.arange(height, dtype=np.float32)
    if camera.projection == Projection.EQUIRECTANGULAR:
        lon, lat = x / width * 2 * np.pi, y / height * np.pi
        c = np.cos(lat)[:, None]
        up = np.broadcast_to(np.sin(lat)[:, None], (height, width))
        local = np.stack([c * np.sin(lon), c * np.cos(lon), up], -1)
    elif camera.projection == Projection.PERSPECTIVE:
        f = focal(camera, width)
        gx, gy = np.meshgrid(x / f, y / f)
        local = np.stack([gx, np.ones_like(gx), gy], -1)
        local /= np.linalg.norm(local, axis=-1, keepdims=True)
    else:
        raise AgentMapError(f"{camera.projection} pictures are not supported yet")
    return (local @ _axes(camera)).astype(np.float32)


def project(camera: Camera, width: int, height: int, dirs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pixel coordinates (x, y) of directions; NaN where a perspective camera cannot see them."""
    r, f, u = np.moveaxis(dirs @ _axes(camera).T.astype(dirs.dtype), -1, 0)
    if camera.projection == Projection.EQUIRECTANGULAR:
        x = np.arctan2(r, f) / (2 * np.pi) * width
        y = -np.arctan2(u, np.hypot(r, f)) / np.pi * height
    else:
        k = focal(camera, width)
        with np.errstate(divide="ignore", invalid="ignore"):
            x, y = np.where(f > 1e-6, k * r / f, np.nan), np.where(f > 1e-6, -k * u / f, np.nan)
    return x + width / 2 - 0.5, y + height / 2 - 0.5


def sample(image: np.ndarray, x, y, *, wrap: bool = False, how: int = cv2.INTER_LINEAR) -> np.ndarray:
    """Read an image at fractional pixel coordinates. `wrap` joins the left and right edge of a panorama."""
    pad = 8 if wrap else 0
    if wrap:
        width = image.shape[1]
        image = np.concatenate([image[:, -pad:], image, image[:, :pad]], 1)
        x = np.mod(x + 0.5, width) - 0.5 + pad
    # OpenCV stops at 32767 in either direction; long point lists are folded into a block.
    shape = np.shape(x)
    x, y = np.asarray(x, np.float32).ravel(), np.asarray(y, np.float32).ravel()
    n = 4096
    fill = -len(x) % n
    mx, my = (np.pad(a, (0, fill)).reshape(-1, n) for a in (x, y))
    parts = [
        cv2.remap(image, mx[i : i + 16384], my[i : i + 16384], how, borderMode=cv2.BORDER_REPLICATE)
        for i in range(0, len(mx), 16384)
    ]
    out = np.concatenate(parts).reshape(-1, *image.shape[2:])[: len(x)]
    return out.reshape(*shape, *image.shape[2:])


def reproject(image: np.ndarray, source: Camera, target: Camera, width: int, height: int) -> np.ndarray:
    """See the picture through another camera at the same spot. Pixels outside the source are 0."""
    x, y = project(source, image.shape[1], image.shape[0], rays(target, width, height))
    wrap = source.projection == Projection.EQUIRECTANGULAR
    out = sample(image, np.nan_to_num(x, nan=-1), np.nan_to_num(y, nan=-1), wrap=wrap, how=cv2.INTER_CUBIC)
    if not wrap:
        lost = ~((x > -0.5) & (x < image.shape[1] - 0.5) & (y > -0.5) & (y < image.shape[0] - 0.5))
        out[lost] = 0
    if image.dtype != np.uint8 and image.min() >= 0:
        out = np.maximum(out, 0)
    return out
