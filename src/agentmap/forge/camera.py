"""Exact cameras: which ray every pixel saw, and where every point lands in the picture.

World is the project's local frame (metres, x east, y north, z up). Camera axes: x right, y down, z forward.
Pixel coordinates have their origin at the top left corner of the image; pixel centres are at .5.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from agentmap.core import AgentMapError, Camera, Frame, Projection, View


def rotation(heading: float, pitch: float = 0.0, roll: float = 0.0) -> np.ndarray:
    """World-to-camera rotation. Heading clockwise from north, pitch above the horizon, roll clockwise."""
    h, p, r = (math.radians(a) for a in (heading, pitch, roll))
    forward = np.array([math.sin(h) * math.cos(p), math.cos(h) * math.cos(p), math.sin(p)])
    right = np.array([math.cos(h), -math.sin(h), 0.0])
    down = np.cross(forward, right)
    return np.array(
        [math.cos(r) * right + math.sin(r) * down, math.cos(r) * down - math.sin(r) * right, forward]
    )


@dataclass(frozen=True)
class Pose:
    """A camera in the local frame. `hfov` is ignored for equirectangular images."""

    position: tuple[float, float, float]
    heading: float
    pitch: float = 0.0
    roll: float = 0.0
    width: int = 1600
    height: int = 1000
    projection: Projection = Projection.PERSPECTIVE
    hfov: float = 70.0
    k1: float = 0.0  # radial distortion of a perspective lens, on normalised image coordinates
    centre: tuple[float, float] | None = None  # principal point in pixels; the middle when None

    @classmethod
    def from_view(cls, view: View, frame: Frame, *, ground_z: float = 0.0) -> Pose:
        """Read a `View`. Raises when position, heading or size is unknown instead of inventing one."""
        return cls.from_camera(view.camera, frame, view.width, view.height, ground_z=ground_z)

    @classmethod
    def from_camera(
        cls, cam: Camera, frame: Frame, width: int | None, height: int | None, *, ground_z: float = 0.0
    ) -> Pose:
        full = cam.projection == Projection.EQUIRECTANGULAR
        known = {"position": cam.position, "heading": cam.heading, "width": width, "height": height}
        if not full:
            known["hfov"] = cam.hfov
        missing = [k for k, v in known.items() if v is None]
        if missing:
            raise AgentMapError(f"this view has no {', '.join(missing)}, so its camera cannot be reproduced")
        x, y, z = frame.to_local(cam.position)
        if cam.height_above_ground_m is not None:
            z = ground_z + cam.height_above_ground_m
        return cls(
            (float(x), float(y), float(z)),
            cam.heading,
            cam.pitch or 0.0,
            cam.roll or 0.0,
            width,
            height,
            cam.projection,
            cam.hfov or 360.0,
        )

    @classmethod
    def from_rotation(
        cls, position, rotation, width: int, height: int, projection=Projection.PERSPECTIVE, **lens
    ) -> Pose:
        """From a camera given as a matrix, world to camera with x right, y down, z forward."""
        r = np.asarray(rotation, float)
        x, y, z = r[2]
        heading = math.degrees(math.atan2(x, y)) % 360
        right = np.array([math.cos(math.radians(heading)), -math.sin(math.radians(heading)), 0])
        roll = math.degrees(math.atan2(r[0] @ np.cross(r[2], right), r[0] @ right))
        pitch = math.degrees(math.asin(np.clip(z, -1, 1)))
        return cls(tuple(map(float, position)), heading, pitch, roll, width, height, projection, **lens)

    @property
    def rotation(self) -> np.ndarray:
        return rotation(self.heading, self.pitch, self.roll)

    @property
    def focal(self) -> float:
        """Pixels per unit tangent (perspective) or per radian (equirectangular, fisheye)."""
        if self.projection == Projection.EQUIRECTANGULAR:
            return self.width / (2 * math.pi)
        half = math.radians(self.hfov) / 2
        return self.width / 2 / (half if self.projection == Projection.FISHEYE else math.tan(half))

    @property
    def _c(self) -> tuple[float, float]:
        return self.centre or (self.width / 2, self.height / 2)

    def scaled(self, width: int) -> Pose:
        """The same camera with another number of pixels."""
        s = width / self.width
        c = tuple(v * s for v in self.centre) if self.centre else None
        return replace(self, width=width, height=max(1, round(self.height * s)), centre=c)

    def look(self, target, hfov: float, width: int = 1600, height: int = 1000) -> Pose:
        """A perspective camera at the same spot turned towards a point: how to crop a panorama."""
        d = np.asarray(target, float) - self.position
        heading = math.degrees(math.atan2(d[0], d[1])) % 360
        pitch = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
        return Pose(self.position, heading, pitch, 0.0, width, height, Projection.PERSPECTIVE, hfov)

    def project(self, points) -> tuple[np.ndarray, np.ndarray]:
        """World points to pixels. Returns (n x 2 pixels, depth); depth <= 0 is not in front of the camera."""
        p = (np.atleast_2d(np.asarray(points, float)) - self.position) @ self.rotation.T
        cx, cy = self._c
        dist = np.linalg.norm(p, axis=1)
        if self.projection == Projection.EQUIRECTANGULAR:
            lon = np.arctan2(p[:, 0], p[:, 2])
            lat = np.arcsin(np.clip(-p[:, 1] / np.maximum(dist, 1e-12), -1, 1))
            f = self.focal
            return np.column_stack([cx + lon * f, cy - lat * self.height / math.pi]), dist
        if self.projection == Projection.FISHEYE:
            r = np.hypot(p[:, 0], p[:, 1])
            k = np.arctan2(r, p[:, 2]) * self.focal / np.maximum(r, 1e-12)
            return np.column_stack([cx + p[:, 0] * k, cy + p[:, 1] * k]), dist
        z = np.where(np.abs(p[:, 2]) < 1e-9, 1e-9, p[:, 2])
        x, y = p[:, 0] / z, p[:, 1] / z
        d = 1 + self.k1 * (x * x + y * y)
        return np.column_stack([cx + x * d * self.focal, cy + y * d * self.focal]), p[:, 2]

    def rays(self, pixels=None) -> np.ndarray:
        """Unit world directions for pixels (n x 2), or for every pixel centre as an (h, w, 3) array."""
        grid = pixels is None
        if grid:
            u, v = np.meshgrid(np.arange(self.width) + 0.5, np.arange(self.height) + 0.5)
        else:
            u, v = np.asarray(pixels, float).reshape(-1, 2).T
        cx, cy = self._c
        if self.projection == Projection.EQUIRECTANGULAR:
            lon, lat = (u - cx) / self.focal, (cy - v) * math.pi / self.height
            d = np.stack([np.cos(lat) * np.sin(lon), -np.sin(lat), np.cos(lat) * np.cos(lon)], -1)
        else:
            x, y = (u - cx) / self.focal, (v - cy) / self.focal
            if self.projection == Projection.FISHEYE:
                r = np.hypot(x, y)
                k = np.sinc(r / math.pi)
                d = np.stack([x * k, y * k, np.cos(r)], -1)
            else:
                if self.k1:
                    xd, yd = x, y
                    for _ in range(12):
                        s = 1 + self.k1 * (x * x + y * y)
                        x, y = xd / s, yd / s
                d = np.stack([x, y, np.ones_like(x)], -1)
                d /= np.linalg.norm(d, axis=-1, keepdims=True)
        return d @ self.rotation


@dataclass
class Shot:
    """A picture and the camera that took it. The image loads on first use and stays in memory."""

    pose: Pose
    path: Path | str | None = None
    id: str = ""
    _pixels: np.ndarray | None = field(default=None, repr=False)
    _levels: dict = field(default_factory=dict, repr=False)  # smaller copies; `replace` hands them on

    @property
    def pixels(self) -> np.ndarray:
        """The picture as h x w x 3 bytes, sRGB."""
        if self._pixels is None:
            from PIL import Image

            if self.path is None:
                raise AgentMapError(f"shot {self.id!r} has no image file")
            Image.MAX_IMAGE_PIXELS = None
            self._pixels = np.asarray(Image.open(self.path).convert("RGB"))
        return self._pixels

    def sample(self, pixels: np.ndarray, shrink: float = 1.0) -> np.ndarray:
        """Bilinear colour at pixel positions (... x 2). `shrink` > 1 prefilters for a coarser output."""
        import cv2

        img = self.pixels
        s = np.array([img.shape[1] / self.pose.width, img.shape[0] / self.pose.height])
        level = max(0, int(math.log2(max(shrink * s[0], 1))))
        if level:
            cache = self._levels
            if level not in cache:
                cache[level] = cv2.resize(
                    img, None, fx=0.5**level, fy=0.5**level, interpolation=cv2.INTER_AREA
                )
            img = cache[level]
        s = np.array([img.shape[1] / self.pose.width, img.shape[0] / self.pose.height])
        m = (np.asarray(pixels) * s - 0.5).astype(np.float32)
        shape = m.shape[:-1]
        m = m.reshape(shape[0], -1, 2) if m.ndim > 2 else m.reshape(1, -1, 2)
        full = self.pose.projection == Projection.EQUIRECTANGULAR
        border = cv2.BORDER_WRAP if full else cv2.BORDER_CONSTANT
        # OpenCV cannot address more than 32767 output rows or columns at once.
        out = [
            cv2.remap(img, m[:, i : i + 30000], None, cv2.INTER_LINEAR, borderMode=border)
            for i in range(0, m.shape[1], 30000)
        ]
        return np.concatenate(out, 1).reshape(*shape, 3)

    def seen_from(self, pose: Pose) -> np.ndarray:
        """This picture as another camera at the same spot would record it."""
        px, _ = self.pose.project(self.pose.position + pose.rays().reshape(-1, 3))
        shrink = self.pose.focal / pose.focal
        return self.sample(px.reshape(pose.height, pose.width, 2), shrink)

    def crop(self, target, hfov: float, width: int = 1600, height: int = 1000) -> Shot:
        """A perspective picture cut from this one, aimed at a world point."""
        pose = self.pose.look(target, hfov, width, height)
        return Shot(pose, None, self.id, self.seen_from(pose))


def solved(scene, ws) -> dict[str, Shot]:
    """The cameras of a scene from `agentmap.recon.solve.solve`, by view id, ready for `rectify`, `compare` and the rest.

    A scene stands in its own frame: for a model in another one, move the model, or solve with `frame=model.frame`."""
    out = {}
    for c in scene.cameras:
        lens: dict = {"projection": Projection.EQUIRECTANGULAR}
        if c.model != "EQUIRECTANGULAR":
            k = c.width / c.solved_width
            known = {"SIMPLE_PINHOLE": 0, "SIMPLE_RADIAL": 0, "PINHOLE": 1}
            if c.model not in known:
                raise AgentMapError(
                    f"camera {c.view_id} has the lens model {c.model}, which a Pose cannot hold"
                )
            f, (x, y) = c.params[0] * k, (p * k for p in c.params[1 + known[c.model] :][:2])
            bend = c.params[3] if c.model == "SIMPLE_RADIAL" else 0.0
            lens = {"hfov": math.degrees(2 * math.atan(c.width / 2 / f)), "centre": (x, y), "k1": bend}
        pose = Pose.from_rotation(c.centre, c.rotation, c.width, c.height, **lens)
        out[c.view_id] = Shot(pose, ws.path(c.path), c.view_id)
    return out
