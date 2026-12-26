"""What a panorama tells about the place around the camera: shape, materials and their own colour."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import cv2
import numpy as np

from agentmap.core import Camera, Projection

from .detail import LUMA, shrink, upsample
from .geometry import FAR, normals
from .rays import project, rays, sample
from .trace import gather

NORTH = Camera(projection=Projection.EQUIRECTANGULAR, heading=0.0)


class Kind(IntEnum):
    OTHER = 0
    SKY = 1
    ROAD = 2
    PAVING = 3
    SOIL = 4
    BUILDING = 5
    GLASS = 6
    PLANT = 7
    VEHICLE = 8
    PERSON = 9
    CLOTH = 10
    LAMP = 11
    WATER = 12
    THIN = 13


GROUND = (Kind.ROAD, Kind.PAVING, Kind.SOIL)
# How far a thing reaches behind what is seen of it, metres.
DEPTH_OF = {
    Kind.OTHER: 0.6, Kind.SKY: 0.0, Kind.ROAD: 50, Kind.PAVING: 50, Kind.SOIL: 50, Kind.BUILDING: 14,
    Kind.GLASS: 14, Kind.PLANT: 2.5, Kind.VEHICLE: 1.8, Kind.PERSON: 0.35, Kind.CLOTH: 0.15, Kind.LAMP: 0.2,
    Kind.WATER: 50, Kind.THIN: 0.12,
}  # fmt: skip
# Mean reflectance of the materials a street is mostly made of, to find the photo's unknown exposure:
# weathered limestone and render 0.35 (0.25-0.5), worn asphalt 0.13 (0.08-0.2), concrete and stone paving
# 0.25.
REFLECTS = {Kind.BUILDING: 0.33, Kind.ROAD: 0.13, Kind.PAVING: 0.24}

ADE = {
    "sky": Kind.SKY, "road": Kind.ROAD, "sidewalk": Kind.PAVING, "path": Kind.PAVING, "floor": Kind.PAVING,
    "runway": Kind.ROAD, "earth": Kind.SOIL, "grass": Kind.SOIL, "field": Kind.SOIL, "sand": Kind.SOIL,
    "dirt track": Kind.SOIL, "building": Kind.BUILDING, "wall": Kind.BUILDING, "house": Kind.BUILDING,
    "skyscraper": Kind.BUILDING, "tower": Kind.BUILDING, "column": Kind.BUILDING, "door": Kind.BUILDING,
    "stairs": Kind.PAVING, "bridge": Kind.BUILDING, "windowpane": Kind.GLASS, "tree": Kind.PLANT,
    "plant": Kind.PLANT, "palm": Kind.PLANT, "flower": Kind.PLANT, "car": Kind.VEHICLE, "bus": Kind.VEHICLE,
    "truck": Kind.VEHICLE, "van": Kind.VEHICLE, "person": Kind.PERSON, "awning": Kind.CLOTH,
    "flag": Kind.CLOTH, "signboard": Kind.CLOTH, "streetlight": Kind.LAMP, "water": Kind.WATER,
    "sea": Kind.WATER, "river": Kind.WATER, "fence": Kind.THIN, "railing": Kind.THIN, "pole": Kind.THIN,
    "bicycle": Kind.THIN, "minibike": Kind.THIN, "chair": Kind.THIN, "table": Kind.THIN,
}  # fmt: skip


def overcast(height: int = 64) -> np.ndarray:
    """The even white sky of a dull day (CIE overcast), scaled to an illuminance of 1 on open ground."""
    up = rays(NORTH, 2 * height, height)[..., 2]
    zenith = 9 / (7 * np.pi)
    sky = np.where(up > 0, zenith * (1 + 2 * up) / 3, 0)
    return np.repeat(sky[..., None], 3, -1).astype(np.float32)


@dataclass
class Place:
    """Everything as north-centred panoramas; distances in metres from the camera."""

    dist: np.ndarray
    thick: np.ndarray
    far: tuple[np.ndarray, np.ndarray]  # both again, coarser: enough for soft light, and many times faster
    blocks: np.ndarray  # thickness for shadows: the ground is left out, it cannot shade itself from above
    kind: np.ndarray
    photo: np.ndarray  # linear, exposure as taken
    exposure: float  # photo value per unit of radiance under a sky that lights open ground with 1
    points: np.ndarray  # on the coarser grid that light is computed on
    normals: np.ndarray
    before: np.ndarray  # light on each point when the photo was taken
    albedo: np.ndarray

    def lit(self, points: np.ndarray, normal: np.ndarray, sky, glow, count: int, seed: int = 0) -> np.ndarray:
        return gather(points, normal, sky, glow, *self.far, count, seed)[0]


def _smooth(light: np.ndarray, dist: np.ndarray, normal: np.ndarray) -> np.ndarray:
    guide = np.concatenate([np.log(np.minimum(dist, 1e4))[..., None], normal], -1)
    return upsample(light, guide, guide, [0.05, 0.25, 0.25, 0.25], reach=3)


def understand(
    photo: np.ndarray, camera: Camera, dist: np.ndarray, kind: np.ndarray, camera_height: float
) -> Place:
    """`photo` linear, `dist` and `kind` panoramas of any size as seen by `camera` (equirectangular)."""
    height, width = dist.shape
    out = rays(NORTH, width, height)
    x, y = project(camera, width, height, out)
    # What no one looked at, straight down and under the vehicle, is taken to be level ground.
    level = camera_height / np.maximum(-out[..., 2], 1e-6)
    d = sample(dist, x, y, wrap=True, how=cv2.INTER_NEAREST)
    k = sample(kind.astype(np.float32), x, y, wrap=True, how=cv2.INTER_NEAREST).astype(np.uint8)
    blind = np.isnan(d)
    d = np.where(blind, np.where(out[..., 2] < -0.05, level, FAR), d)
    k = np.where(blind, np.where(out[..., 2] < -0.05, Kind.ROAD, Kind.SKY), k)
    d = np.where(k == Kind.SKY, FAR, d).astype(np.float32)
    thick = np.array([DEPTH_OF[Kind(i)] for i in range(len(Kind))], np.float32)[k]

    far = tuple(cv2.resize(a, (1024, 512), interpolation=cv2.INTER_NEAREST) for a in (d, thick))
    gw, gh = 512, 256
    small = shrink(photo, 4 * gw, 4 * gh)
    turn = rays(NORTH, gw * 2, gh * 2)
    px, py = project(camera, small.shape[1], small.shape[0], turn)
    flat = shrink(sample(cv2.GaussianBlur(small, (0, 0), 1), px, py, wrap=True), gw, gh)
    grid = rays(NORTH, gw, gh)
    near = cv2.resize(d, (gw, gh), interpolation=cv2.INTER_NEAREST)
    kinds = cv2.resize(k, (gw, gh), interpolation=cv2.INTER_NEAREST)
    points = grid * near[..., None]
    normal = normals(points, grid, 0)

    # Exposure and own colour depend on each other through light bouncing between surfaces: go round a few
    # times.
    sky = overcast()
    seen = kinds != Kind.SKY
    exposure = 0.5
    for _ in range(4):
        glow = np.where(seen[..., None], flat / exposure, 0).astype(np.float32)
        light, _ = gather(points, normal, sky, glow, *far, 48, 0)
        light = _smooth(light, near, normal)
        ratios = []
        for known, value in REFLECTS.items():
            m = (
                (kinds == known)
                & (light.mean(-1) > 0.05)
                & (near < 60)
                & (flat.max(-1) > 0.004)  # black is where nothing was recorded, not a dark street
                & ~cv2.resize(blind.astype(np.uint8), (gw, gh), interpolation=cv2.INTER_NEAREST).astype(bool)
            )
            if m.sum() > 200:
                ratios.append((m.sum(), np.median(np.pi * (flat @ LUMA)[m] / (light @ LUMA)[m]) / value))
        if ratios:
            n, r = np.array(ratios).T
            exposure = float(np.exp((n * np.log(r)).sum() / n.sum()))
    albedo = np.clip(np.pi * flat / exposure / np.maximum(light, 0.02), 0.01, 0.9)
    blocks = np.where(np.isin(k, GROUND), 0, thick).astype(np.float32)
    return Place(d, thick, far, blocks, k, flat, exposure, points, normal, light, albedo.astype(np.float32))
