"""Rain-wet streets: darker porous materials, a film of water, puddles in the hollows, mirror images of the
place."""

from __future__ import annotations

import cv2
import numpy as np

from agentmap.core import Projection

from .detail import LUMA, upsample
from .place import GROUND, NORTH, Kind
from .rays import project, rays, sample
from .relight import Picture
from .trace import mirror

F0 = 0.0201  # water at normal incidence, n = 1.33
KEPT = 0.47  # share of the light inside a wet surface that total reflection sends back (Lekner and Dorf 1988)


def _noise(x: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """Smooth random relief over the ground plane, about 0 on average, features about one unit wide."""
    grid = np.random.default_rng(seed).standard_normal((256, 256)).astype(np.float32)
    grid = np.pad(grid, 2, mode="wrap")
    u, v = np.mod(x, 256) + 1.5, np.mod(y, 256) + 1.5
    return cv2.remap(grid, u.astype(np.float32), v.astype(np.float32), cv2.INTER_CUBIC)


def relief(x: np.ndarray, y: np.ndarray, seed: int = 0) -> np.ndarray:
    """How high the street lies, in units of its own unevenness, by place on the ground in metres."""
    total = np.zeros(x.shape, np.float32)
    for k, (size, weight) in enumerate(((5.0, 1.0), (2.1, 0.7), (0.9, 0.45), (0.37, 0.25), (0.15, 0.12))):
        a = 0.6 + k
        total += weight * _noise(
            (x * np.cos(a) - y * np.sin(a)) / size, (x * np.sin(a) + y * np.cos(a)) / size, seed + k
        )
    return total / 1.33


def water(picture: Picture, wetness: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(share of each pixel's surface that is wet, depth of standing water 0..1)."""
    kind, n, p = picture.kind, picture.normals, picture.points
    ground = np.isin(kind, GROUND)
    h, w = kind.shape
    height = relief(p[..., 0], p[..., 1], seed)
    # Worn, darker spots and joints lie lower: the photo's own texture decides where a puddle ends.
    luma = np.log(np.maximum(picture.own @ LUMA, 1e-4))
    blur = cv2.GaussianBlur(luma, (0, 0), w / 160)
    height = height + 0.8 * np.clip(luma - blur, -0.8, 0.8)
    # A puddle covers what lies below its level.
    level = -2.6 + 1.9 * wetness
    pool = np.clip((level - height) / 0.35, 0, 1)
    pool = np.where(ground & (n[..., 2] > 0.97), pool * pool * (3 - 2 * pool), 0)
    # Rain reaches what faces the sky; walls stay dry but for their feet and ledges.
    up = np.clip((n[..., 2] - 0.15) / 0.5, 0, 1)
    film = np.where(ground, 1.0, up * 0.85) * min(1.0, wetness * 1.4)
    film = np.where(np.isin(kind, (Kind.SKY, Kind.PERSON)), film * 0.4, film)
    return film.astype(np.float32), pool.astype(np.float32)


def darken(body: np.ndarray, film: np.ndarray) -> np.ndarray:
    soaked = body * (1 - KEPT) / (1 - KEPT * body)
    return body + (soaked - body) * film[..., None]


def sheen(picture: Picture, sky: np.ndarray, glow: np.ndarray, film, pool, drops: float, seed: int = 0):
    """(share of light the water reflects per pixel, radiance it reflects) for ground pixels, else 0."""
    h, w = picture.kind.shape
    half = (w // 2, h // 2)
    small = [cv2.resize(a, half, interpolation=cv2.INTER_NEAREST) for a in (picture.points, picture.normals)]
    kind = cv2.resize(picture.kind, half, interpolation=cv2.INTER_NEAREST)
    pool2, film2 = (cv2.resize(a, half, interpolation=cv2.INTER_AREA) for a in (pool, film))
    ground = np.isin(kind, GROUND)
    view = rays(picture.camera, *half)
    # Standing water is level and smooth but for drops; a film follows the grain of asphalt or stone.
    grain = np.where(kind == Kind.ROAD, 0.21, 0.15)
    rough = grain * (1 - pool2) ** 2 + 0.012 + 0.05 * drops * pool2
    rough = np.where(ground & (film2 > 0.02), rough, -1).astype(np.float32)
    n = small[1] * (1 - pool2)[..., None] + np.array([0, 0, 1], np.float32) * pool2[..., None]
    x, y = small[0][..., 0], small[0][..., 1]
    wave = 0.012 * (1 - pool2) + 0.006 * drops * pool2
    n[..., 0] += wave * _noise(x / 0.12, y / 0.12, seed + 31)
    n[..., 1] += wave * _noise(x / 0.12 + 57, y / 0.12, seed + 32)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    place = picture.place
    seen = mirror(small[0], n, view, rough, sky, glow, place.dist, place.thick, 32, seed)
    cos = np.clip(-(view * n).sum(-1), 0, 1)
    share = F0 + (1 - F0) * (1 - cos) ** 5
    # A rough film hides part of itself at grazing angles (Smith masking).
    a2 = np.maximum(rough, 0) ** 2
    share *= 2 * cos / (cos + np.sqrt(a2 + (1 - a2) * cos * cos) + 1e-6)
    share *= film2 * (0.75 + 0.25 * pool2) * ground
    guide_low = np.stack([ground.astype(np.float32), pool2], -1)
    guide = np.stack([np.isin(picture.kind, GROUND).astype(np.float32), pool], -1)
    both = np.concatenate([share[..., None], seen * share[..., None]], -1).astype(np.float32)
    both = upsample(both, guide_low, guide, [0.1, 0.25], reach=1)
    return both[..., :1], both[..., 1:]


def panorama_glow(picture: Picture, radiance: np.ndarray, glow: np.ndarray, width: int = 4096) -> np.ndarray:
    """The place's radiance for reflections: the picture itself where it looks, the coarse panorama
    elsewhere."""
    view = rays(NORTH, width, width // 2)
    x, y = project(picture.camera, *picture.size, view)
    w, h = picture.size
    small = cv2.resize(radiance, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    inside = (x > 1) & (x < w - 2) & (y > 1) & (y < h - 2)
    gx, gy = project(NORTH, glow.shape[1], glow.shape[0], view)
    out = sample(glow, gx, gy, wrap=NORTH.projection == Projection.EQUIRECTANGULAR)
    near = sample(small, np.where(inside, x, 0) / 2 - 0.25, np.where(inside, y, 0) / 2 - 0.25)
    return np.where(inside[..., None], near, out).astype(np.float32)
