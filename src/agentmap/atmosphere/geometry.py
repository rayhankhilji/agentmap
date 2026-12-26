"""One consistent map of distances around the camera, from depth estimates of overlapping views.

A single-image depth network gets shapes right but not the scale, and often adds a constant. Views taken from
the same point must agree where they overlap, and the street under the camera is close to level: together that
fixes scale and offset of every view up to one number, the camera's height, which gives metres.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from agentmap.core import AgentMapError, Camera, Projection

from .rays import project, rays, sample

FAR = 1e5


@dataclass
class DepthTile:
    camera: Camera
    depth: np.ndarray  # along the optical axis, any scale
    sky: np.ndarray  # bool
    ground: np.ndarray  # bool: street, pavement, floor


def _slant(camera: Camera, dirs: np.ndarray) -> np.ndarray:
    axis = rays(camera, 3, 3)[1, 1]
    return dirs @ axis


def fuse(
    tiles: list[DepthTile],
    camera: Camera,
    width: int,
    height: int,
    camera_height: float,
    first: int | None = None,
) -> np.ndarray:
    """Distances in metres from the camera, first for every pixel of `camera` (NaN where no tile looks), then
    for each tile's own pixels. The sky is `FAR`. Tile `first` is taken as it is wherever it looks: a picture
    whose own distances differ from the panorama's by a hand's breadth would throw shadows on itself."""
    # Compare the tiles on a coarse grid of directions.
    probe = Camera(projection=Projection.EQUIRECTANGULAR)
    dirs = rays(probe, 360, 180).reshape(-1, 3)
    n = len(tiles)
    values, valid, floor = [], [], []
    for tile in tiles:
        h, w = tile.depth.shape
        x, y = project(tile.camera, w, h, dirs)
        inside = (x > 4) & (x < w - 5) & (y > 4) & (y < h - 5)
        x, y = np.where(inside, x, 0), np.where(inside, y, 0)
        smooth = cv2.medianBlur(tile.depth.astype(np.float32), 5)
        # Steep places are edges, where a small misfit in direction is a large one in depth.
        edge = cv2.morphologyEx(np.log(smooth), cv2.MORPH_GRADIENT, np.ones((5, 5)))
        ok = inside & (sample(edge, x, y) < 0.15) & (sample(tile.sky.astype(np.float32), x, y) < 0.01)
        slant = np.maximum(_slant(tile.camera, dirs), 1e-3)
        values.append(np.stack([sample(smooth, x, y) / slant, 1 / slant], -1))
        valid.append(ok)
        floor.append(ok & (sample(tile.ground.astype(np.float32), x, y) > 0.99) & (dirs[:, 2] < -0.12))
    level = camera_height / np.maximum(-dirs[:, 2], 1e-3)
    if not any(f.sum() > 20 for f in floor):
        raise AgentMapError("no ground is visible in this picture, so the scale of its depth is unknown")
    # Start from the scale at which each view's own ground is where it should be; then let go of what
    # disagrees.
    start = [np.median(level[f] / values[i][f, 0]) if f.sum() > 20 else np.nan for i, f in enumerate(floor)]
    start = np.where(np.isfinite(start), start, np.nanmedian(start))
    solution = np.stack([start, np.zeros(n)], -1).ravel()
    for doubt in np.geomspace(0.5, 0.05, 12):
        rows, right = [np.diag(np.tile([1e-3, 0.5], n))], [np.zeros(2 * n)]
        right[0][::2] = 1e-3 * start
        for i in range(n):
            f = floor[i]
            if f.any():
                weight = 1 / level[f]
                miss = (values[i][f] @ solution[2 * i : 2 * i + 2]) * weight - 1
                weight = weight / (1 + (miss / doubt) ** 2)
                block = np.zeros((f.sum(), 2 * n))
                block[:, 2 * i : 2 * i + 2] = values[i][f] * weight[:, None]
                rows.append(block)
                right.append(level[f] * weight)
            for j in range(i + 1, n):
                both = valid[i] & valid[j]
                if both.sum() < 20:
                    continue
                a, b = values[i][both], values[j][both]
                da, db = a @ solution[2 * i : 2 * i + 2], b @ solution[2 * j : 2 * j + 2]
                mean = np.maximum((np.abs(da) + np.abs(db)) / 2, 0.3)
                weight = 0.5 / mean / (1 + ((da - db) / mean / doubt) ** 2)
                block = np.zeros((both.sum(), 2 * n))
                block[:, 2 * i : 2 * i + 2] = a * weight[:, None]
                block[:, 2 * j : 2 * j + 2] = -b * weight[:, None]
                rows.append(block)
                right.append(np.zeros(both.sum()))
        solution = np.linalg.lstsq(np.concatenate(rows), np.concatenate(right), rcond=None)[0]
    total = np.zeros((height, width), np.float32)
    weights = np.zeros_like(total)
    skies = np.zeros_like(total)
    out_dirs = rays(camera, width, height)
    for i, tile in enumerate(tiles):
        h, w = tile.depth.shape
        x, y = project(tile.camera, w, h, out_dirs)
        inside = (x > 0) & (x < w - 1) & (y > 0) & (y < h - 1)
        x, y = np.where(inside, x, 0), np.where(inside, y, 0)
        a, b = solution[2 * i : 2 * i + 2]
        near = sample((a * tile.depth + b).astype(np.float32), x, y, how=cv2.INTER_NEAREST)
        near = np.maximum(near, 0.2) / np.maximum(_slant(tile.camera, out_dirs), 1e-3)
        # The centre of a view counts most, and quickly: two depth edges a pixel apart should not be averaged.
        border = np.minimum(np.minimum(x, w - 1 - x) / w, np.minimum(y, h - 1 - y) / h)
        weight = np.where(inside, (border + 1e-3) ** 4, 0).astype(np.float32)
        if i == first:
            weight *= np.clip(border / 0.02, 0, 1).astype(np.float32) * 1e9
        sky = sample(tile.sky.astype(np.float32), x, y, how=cv2.INTER_NEAREST) > 0.5
        skies += weight * sky
        weight = np.where(sky, 0, weight)
        total += weight * np.log(near)
        weights += weight
    with np.errstate(divide="ignore", invalid="ignore"):
        dist = np.exp(total / weights)
    dist[skies > weights] = FAR
    own = []
    for tile, (a, b) in zip(tiles, solution.reshape(-1, 2), strict=True):
        slant = _slant(tile.camera, rays(tile.camera, tile.depth.shape[1], tile.depth.shape[0]))
        d = np.maximum(a * tile.depth + b, 0.2) / slant
        own.append(np.where(tile.sky, FAR, d).astype(np.float32))
    return dist.astype(np.float32), own


def normals(points: np.ndarray, views: np.ndarray, blur: float = 0.8) -> np.ndarray:
    """Surface directions from neighbouring points, using on each axis the side with the smaller jump in
    depth."""
    p = cv2.GaussianBlur(points, (0, 0), blur) if blur else points
    r = np.linalg.norm(p, axis=-1)

    def slope(axis: int) -> np.ndarray:
        ahead = np.roll(p, -1, axis) - p
        behind = p - np.roll(p, 1, axis)
        jump_a, jump_b = np.abs(np.roll(r, -1, axis) - r), np.abs(r - np.roll(r, 1, axis))
        return np.where((jump_a < jump_b)[..., None], ahead, behind)

    n = np.cross(slope(1), slope(0))
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    n *= -np.sign((n * views).sum(-1, keepdims=True) + 1e-12)
    return n.astype(np.float32)
