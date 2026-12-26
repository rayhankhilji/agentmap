"""Put a photographed place under another light.

The photo is divided by the light it was taken in and multiplied by the new one, both computed through the
shape of the place: sun with cast shadows, sky, lamps, lit rooms, and what surfaces throw on each other.
Nothing is painted: texture is the photo's own.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from agentmap.core import Camera

from .detail import cut_sky, shrink, upsample
from .geometry import normals
from .place import NORTH, Kind, Place, overcast
from .rays import project, rays, sample
from .trace import gather, mirror, shine


@dataclass
class Lamp:
    """A luminaire. `lumens` leave it downwards and to the sides, below `cutoff` degrees from straight
    down."""

    position: np.ndarray  # metres from the camera, east north up
    lumens: float
    colour: np.ndarray  # linear RGB of luminance 1
    cutoff: float = 80.0
    radius: float = 0.15

    def candela(self, down: np.ndarray) -> np.ndarray:
        """Intensity for the cosine of the angle from straight down."""
        if self.cutoff >= 180:
            return np.full_like(down, self.lumens / (4 * np.pi))
        edge = np.cos(np.radians(self.cutoff))
        soft = np.clip((down - (edge - 0.12)) / 0.24, 0, 1)
        soft = soft * soft * (3 - 2 * soft)
        # Road optics throw more sideways than straight down, up to about 65 degrees.
        shape = soft * np.clip(0.55 / np.maximum(down, 0.35), 0.55, 1.6)
        c = np.linspace(-1, 1, 721)
        s = np.clip((c - (edge - 0.12)) / 0.24, 0, 1)
        s = s * s * (3 - 2 * s) * np.clip(0.55 / np.maximum(c, 0.35), 0.55, 1.6)
        flux = 2 * np.pi * np.trapezoid(s, c)
        return shape * self.lumens / flux


@dataclass
class Light:
    """Everything that shines. Units: lux and cd/m2, linear RGB."""

    sky: np.ndarray  # north-centred radiance panorama without the sun's disc
    sun: np.ndarray | None = None  # unit vector towards it
    sunlight: np.ndarray = field(default_factory=lambda: np.zeros(3))  # lux on a surface facing it
    lamps: list[Lamp] = field(default_factory=list)


def sun_disc(sun: np.ndarray, parts: int = 8, radius: float = 0.2665) -> np.ndarray:
    side = np.cross(sun, [0, 0, 1.0])
    side /= np.linalg.norm(side)
    up = np.cross(side, sun)
    k = np.arange(parts)
    k = np.concatenate(
        [k[:: max(1, parts // 4)][:4], np.delete(k, np.arange(0, parts, max(1, parts // 4))[:4])]
    )
    r = np.radians(radius) * np.sqrt((k + 0.5) / parts)
    a = k * 2.399963
    d = sun + (r * np.cos(a))[:, None] * side + (r * np.sin(a))[:, None] * up
    return (d / np.linalg.norm(d, axis=1, keepdims=True)).astype(np.float32)


def direct(points: np.ndarray, normal: np.ndarray, light: Light, place: Place, parts: int = 8) -> np.ndarray:
    """Illuminance from sun and lamps, with shadows."""
    out = np.zeros_like(points)
    if light.sun is not None and light.sunlight.max() > 0:
        seen = shine(points, normal, sun_disc(light.sun, parts), 0.0, place.dist, place.blocks)
        out += (seen * np.maximum(normal @ light.sun, 0))[..., None] * light.sunlight
    for number, lamp in enumerate(light.lamps):
        way = lamp.position - points
        d2 = np.maximum((way**2).sum(-1), 0.05)
        way = way / np.sqrt(d2)[..., None]
        power = lamp.candela(way[..., 2]) / d2 * np.maximum((way * normal).sum(-1), 0)
        if power.max() < 0.02:
            continue
        rng = np.random.default_rng(number)
        spots = lamp.position + rng.normal(size=(parts, 3)) * lamp.radius * 0.6
        seen = shine(points, normal, spots.astype(np.float32), 0.55 + lamp.radius, place.dist, place.blocks)
        out += (seen * power)[..., None] * lamp.colour
    return out.astype(np.float32)


def settle(place: Place, light: Light, emit: np.ndarray, bounces: int = 2) -> np.ndarray:
    """Radiance of the whole place under the new light, on the coarse grid. `emit`: radiance of lit rooms."""
    first = direct(place.points, place.normals, light, place)
    seen = cv2.resize(place.kind, emit.shape[1::-1], interpolation=cv2.INTER_NEAREST) != Kind.SKY
    glow = place.albedo / np.pi * first + emit
    for bounce in range(bounces):
        more = place.lit(place.points, place.normals, light.sky, glow, 48, bounce + 1)
        glow = place.albedo / np.pi * (first + _calm(more, place)) + emit
        glow[~seen] = 0
    return glow.astype(np.float32)


def _calm(light: np.ndarray, place: Place) -> np.ndarray:
    dist = np.linalg.norm(place.points, axis=-1)
    guide = np.concatenate([np.log(np.minimum(dist, 1e4))[..., None], place.normals], -1)
    return upsample(light, guide, guide, [0.05, 0.25, 0.25, 0.25], reach=3)


@dataclass
class Picture:
    """The photo to change, taken apart once and lit as often as wanted."""

    camera: Camera
    photo: np.ndarray  # linear
    points: np.ndarray
    normals: np.ndarray
    kind: np.ndarray
    sky: np.ndarray  # share of sky per pixel
    own: np.ndarray  # colour without sky shining through
    before: np.ndarray  # light on each point when it was taken
    place: Place

    @property
    def size(self) -> tuple[int, int]:
        return self.photo.shape[1], self.photo.shape[0]


def _guides(points: np.ndarray, normal: np.ndarray) -> np.ndarray:
    d = np.minimum(np.linalg.norm(points, axis=-1), 1e4)
    return np.concatenate([np.log(d)[..., None], normal], -1)


def soft_light(points, normal, sky, glow, place: Place, count: int = 128, part: int = 10) -> np.ndarray:
    """Light from sky and surroundings, computed on every `part`-th pixel and carried along surfaces."""
    h, w = points.shape[:2]
    size = (w // part, h // part)
    p, n = (cv2.resize(a, size, interpolation=cv2.INTER_NEAREST) for a in (points, normal))
    light, _ = gather(p, n, sky, glow, *place.far, count, 5)
    low = _guides(p, n)
    light = upsample(light, low, low, [0.04, 0.2, 0.2, 0.2], reach=3)
    fine = upsample(light, low, _guides(points, normal), [0.04, 0.2, 0.2, 0.2], reach=2)
    # A post covers less than one cell of the coarse map, so rays from it land on what it stands before: thin
    # things get the calm light of their surroundings instead.
    around = np.stack([cv2.medianBlur(light[..., i], 5) for i in range(3)], -1)
    around = cv2.resize(cv2.blur(around, (5, 5)), (w, h), interpolation=cv2.INTER_LINEAR)
    share = _slim(points)[..., None]
    return fine + (around - fine) * share


def _slim(points: np.ndarray) -> np.ndarray:
    """Share 0 to 1 by which each pixel belongs to something much narrower than what lies behind it."""
    h, w = points.shape[:2]
    d = np.log(np.clip(np.linalg.norm(points, axis=-1), 0.5, 1e3)).astype(np.float32)
    small = cv2.resize(d, (w // 6, h // 6), interpolation=cv2.INTER_NEAREST)
    size = max(9, w // 6 // 28) | 1
    scaled = np.clip(small * 30, 0, 255).astype(np.uint8)
    middle = cv2.medianBlur(scaled, size).astype(np.float32) / 30
    behind = cv2.resize(middle, (w, h), interpolation=cv2.INTER_LINEAR)
    nearer = (d < behind - 0.12).astype(np.uint8)
    return cv2.GaussianBlur(cv2.dilate(nearer, np.ones((5, 5))).astype(np.float32), (0, 0), 1.5)


def take_apart(photo, camera: Camera, place: Place, dist: np.ndarray, kind: np.ndarray) -> Picture:
    """`dist` (metres from the camera) and `kind` as seen by `camera`, coarser than the photo is fine."""
    h, w = photo.shape[:2]
    view = rays(camera, w, h)
    look = shrink(photo, dist.shape[1], dist.shape[0])
    guide_low, guide = np.sqrt(look), np.sqrt(photo)
    snapped = upsample(dist, guide_low, guide, [0.04] * 3, reach=2, choose=True)
    ratio = kind.shape[1] / w
    kinds = kind
    if ratio != 1:
        kinds = cv2.resize(kind, (w, h), interpolation=cv2.INTER_NEAREST)
    # Directions come from the smooth coarse surface; fine texture already carries its own shading.
    coarse = rays(camera, dist.shape[1], dist.shape[0])
    n_low = normals(coarse * dist[..., None], coarse, 0.7)
    n_low = _flatten(n_low, cv2.resize(kind, dist.shape[1::-1], interpolation=cv2.INTER_NEAREST))
    lo = np.log(np.minimum(dist, 1e4))
    n = upsample(n_low, lo, np.log(np.minimum(snapped, 1e4)), [0.03], reach=1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    unsure = cv2.dilate((kinds == Kind.OTHER).astype(np.uint8), np.ones((9, 9))) > 0
    near_sky = cv2.dilate((kinds == Kind.SKY).astype(np.uint8), np.ones((w // 20, w // 20))) > 0
    alpha, own = cut_sky(photo, kinds == Kind.SKY, unsure & near_sky, max(4, w // 400))
    points = view * snapped[..., None]
    dull = overcast()
    before = soft_light(points, n, dull, place.albedo / np.pi * place.before, place)
    return Picture(camera, photo, points, n, kinds, alpha, own, before, place)


def _flatten(normal: np.ndarray, kind: np.ndarray) -> np.ndarray:
    """Depth noise tilts streets by degrees, which low sun turns into blotches: average the ground."""
    ground = np.isin(kind, (Kind.ROAD, Kind.PAVING)) & (normal[..., 2] > 0.9)
    weight = ground.astype(np.float32)
    s = max(2, normal.shape[1] // 60)
    mean = cv2.GaussianBlur(normal * weight[..., None], (0, 0), s)
    mean /= np.linalg.norm(mean, axis=-1, keepdims=True) + 1e-9
    return np.where(ground[..., None], mean, normal).astype(np.float32)


def relight(picture: Picture, light: Light, emit: np.ndarray, own_emit: np.ndarray | None = None) -> dict:
    """The picture's radiance under a new light, as layers in cd/m2. `emit` lies on the place's coarse grid,
    `own_emit` on the picture's pixels."""
    place = picture.place
    glow = settle(place, light, emit)
    w, h = picture.size
    half = (w // 2, h // 2)
    p2 = cv2.resize(picture.points, half, interpolation=cv2.INTER_NEAREST)
    n2 = cv2.resize(picture.normals, half, interpolation=cv2.INTER_NEAREST)
    hard = direct(p2, n2, light, place, 12)
    hard = upsample(
        hard, _guides(p2, n2), _guides(picture.points, picture.normals), [0.03, 0.3, 0.3, 0.3], reach=1
    )
    soft = soft_light(picture.points, picture.normals, light.sky, glow, place)
    body = np.clip(np.pi * picture.own / place.exposure / np.maximum(picture.before, 0.015), 0, 0.95)
    lit = body / np.pi * (hard + soft)
    if own_emit is not None:
        lit = lit + own_emit
    view = rays(picture.camera, w, h)
    x, y = project(NORTH, light.sky.shape[1], light.sky.shape[0], view)
    above = sample(light.sky, x, y, wrap=True, how=cv2.INTER_CUBIC)
    return {
        "place": lit,
        "sky": np.maximum(above, 0),
        "albedo": body,
        "hard": hard,
        "soft": soft,
        "glow": glow,
    }


def compose(picture: Picture, layers: dict) -> np.ndarray:
    a = picture.sky[..., None]
    return layers["place"] * (1 - a) + layers["sky"] * a


__all__ = ["Lamp", "Light", "Picture", "compose", "mirror", "relight", "settle", "take_apart"]
