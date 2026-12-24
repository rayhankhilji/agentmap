"""Wall planes: the shared drawing board of photos and models.

A `Plane` has u to the right as seen from outside, v up and w out of the wall, all in metres. Rectifying a
photo onto it gives an elevation in true scale, so positions read from it are building dimensions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from agentmap.core import AgentMapError

from .camera import Shot


@dataclass(frozen=True)
class Plane:
    origin: tuple[float, float, float]
    direction: tuple[float, float]  # horizontal, along +u
    length: float = 0.0

    @classmethod
    def between(cls, left, right, z: float = 0.0) -> Plane:
        """The vertical plane through two points, given left to right as seen from outside."""
        a, b = np.asarray(left, float)[:2], np.asarray(right, float)[:2]
        n = float(np.linalg.norm(b - a))
        if n < 1e-6:
            raise AgentMapError("a wall needs two different end points")
        d = (b - a) / n
        return cls((float(a[0]), float(a[1]), float(z)), (float(d[0]), float(d[1])), n)

    @property
    def matrix(self) -> np.ndarray:
        """4 x 4 transform from (u, v, w) to the local frame."""
        dx, dy = self.direction
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = (dx, dy, 0), (0, 0, 1), (dy, -dx, 0), self.origin
        return m

    def to_world(self, uvw) -> np.ndarray:
        p = np.asarray(uvw, float)
        if p.shape[-1] == 2:
            p = np.concatenate([p, np.zeros((*p.shape[:-1], 1))], -1)
        return p @ self.matrix[:3, :3].T + self.origin

    def to_plane(self, xyz) -> np.ndarray:
        return (np.asarray(xyz, float) - self.origin) @ self.matrix[:3, :3]

    def hit(self, shot: Shot, pixels, w: float = 0.0) -> np.ndarray:
        """Where the rays of pixels meet this plane (moved out by w), as (u, v) metres. NaN for a miss."""
        d = shot.pose.rays(pixels) @ self.matrix[:3, :3]
        c = self.to_plane(shot.pose.position)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (w - c[2]) / d[:, 2]
        t[~(t > 0)] = np.nan
        return c[:2] + d[:, :2] * t[:, None]


def rectify(
    shot: Shot, plane: Plane, u: tuple[float, float], v: tuple[float, float], ppm: float = 50, w: float = 0.0
) -> np.ndarray:
    """The picture as a true-scale elevation: `ppm` pixels per metre, v upwards, h x w x 3 bytes.

    Exact for whatever lies at distance `w` from the plane; relief in front or behind shifts by parallax.
    """
    nu, nv = round((u[1] - u[0]) * ppm), round((v[1] - v[0]) * ppm)
    if nu < 1 or nv < 1:
        raise AgentMapError(f"empty area: u {u}, v {v}")
    gu, gv = np.meshgrid(u[0] + (np.arange(nu) + 0.5) / ppm, v[1] - (np.arange(nv) + 0.5) / ppm)
    pts = plane.to_world(np.stack([gu, gv, np.full_like(gu, w)], -1).reshape(-1, 3))
    px, depth = shot.pose.project(pts)
    shrink = max(1.0, shot.pose.focal / (ppm * max(1e-3, float(np.median(np.abs(depth))))))
    img = shot.sample(px.reshape(nv, nu, 2), shrink)
    img[(depth <= 0).reshape(nv, nu)] = 0
    return img
