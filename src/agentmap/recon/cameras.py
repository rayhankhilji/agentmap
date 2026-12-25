"""Posed cameras: world points to pixels and pixels to rays, for full spheres and ordinary pictures alike.

World is a `core.Frame` (east, north, up, metres). Camera axes follow computer vision use: x right, y down,
z forward. Pixel coordinates put the centre of the top-left pixel at (0.5, 0.5).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class PosedCamera:
    """`rotation` takes world directions into the camera; `centre` is where the camera stood."""

    id: str
    path: str
    width: int
    height: int
    rotation: np.ndarray = field(repr=False)
    centre: np.ndarray
    model: str = "EQUIRECTANGULAR"
    params: tuple[float, ...] = ()  # for the pixel size the solver worked at
    solved_width: int = 0

    def project(self, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixels (N, 2) in the full-size picture and distance (N,); pixels are NaN where not in view."""
        xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        ray = (xyz - self.centre) @ self.rotation.T
        dist = np.linalg.norm(ray, axis=1)
        if self.model == "EQUIRECTANGULAR":
            u = self.width * (0.5 + np.arctan2(ray[:, 0], ray[:, 2]) / (2 * np.pi))
            v = self.height * (0.5 + np.arcsin(np.clip(ray[:, 1] / np.maximum(dist, 1e-9), -1, 1)) / np.pi)
            return np.stack([u, v], 1), dist
        uv = np.full((len(ray), 2), np.nan)
        front = ray[:, 2] > 0.05 * dist
        if front.any():
            cam = _colmap_camera(self.model, self.params, self.solved_width, self.height * self.solved_width)
            uv[front] = np.asarray(cam.img_from_cam(ray[front])).reshape(-1, 2) * (
                self.width / self.solved_width
            )
        out = (uv[:, 0] < 0) | (uv[:, 0] > self.width) | (uv[:, 1] < 0) | (uv[:, 1] > self.height)
        uv[out] = np.nan
        return uv, dist


@lru_cache(maxsize=256)
def _colmap_camera(model: str, params: tuple[float, ...], width: int, _: int):
    import pycolmap

    return pycolmap.Camera(model=model, width=width, height=width, params=list(params))


class Pixels:
    """Reads the part of a picture that a set of world points falls on, at any reduction, wrapping spheres."""

    def __init__(self, camera: PosedCamera, root: Path, reduce: float = 1.0):
        from PIL import Image

        self.camera = camera
        limit, Image.MAX_IMAGE_PIXELS = Image.MAX_IMAGE_PIXELS, None
        try:
            with Image.open(root / camera.path) as im:
                size = (round(camera.width / reduce), round(camera.height / reduce))
                if reduce >= 2:
                    im.draft("RGB", size)
                im = im.convert("RGB")
                self.image = np.asarray(im if im.size == size else im.resize(size, Image.LANCZOS))
        finally:
            Image.MAX_IMAGE_PIXELS = limit

    def sample(self, uv: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
        """Colours at full-size pixel coordinates, reshaped to `shape` + 3; black where outside."""
        import cv2

        h, w = self.image.shape[:2]
        s = w / self.camera.width
        mx = (uv[:, 0] * s - 0.5).astype(np.float32).reshape(shape)
        my = (uv[:, 1] * s - 0.5).astype(np.float32).reshape(shape)
        sphere = self.camera.model == "EQUIRECTANGULAR"
        mode = cv2.BORDER_WRAP if sphere else cv2.BORDER_CONSTANT
        return cv2.remap(
            self.image,
            np.nan_to_num(mx, nan=-10),
            np.nan_to_num(my, nan=-10),
            cv2.INTER_CUBIC,
            borderMode=mode,
        )
