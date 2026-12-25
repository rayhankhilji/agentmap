"""Make a camera agree with the world: gravity from vertical edges, pose from known points."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from agentmap.core import AgentMapError, Projection

from .camera import Pose, Shot


@dataclass(frozen=True)
class Fit:
    """A refined camera. `error_px` is the median residual; `sigma` holds one standard deviation per parameter
    (metres, degrees); `used` counts the observations that agreed out of `offered`."""

    pose: Pose
    error_px: float
    sigma: dict[str, float]
    used: int
    offered: int


def vertical_edges(shot: Shot, views: int = 8, width: int = 1400, min_length: float = 60) -> np.ndarray:
    """Near-vertical straight edges as ray pairs (n x 2 x 3, world directions under the current pose).

    A panorama is searched all around; an ordinary photo is searched as it is.
    """
    import cv2

    pose, out = shot.pose, []
    if pose.projection == Projection.EQUIRECTANGULAR:
        fov = 360 / views * 1.15
        crops = [
            Pose(pose.position, pose.heading + i * 360 / views, 12, 0, width, width, hfov=fov)
            for i in range(views)
        ]
    else:
        crops = [pose.scaled(min(pose.width, 2400))]
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_ADV)
    for crop in crops:
        img = shot.seen_from(crop) if crop.projection == Projection.PERSPECTIVE else shot.pixels
        lines = detector.detect(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))[0]
        if lines is None:
            continue
        lines = lines.reshape(-1, 2, 2) + 0.5
        lines = lines[np.linalg.norm(lines[:, 0] - lines[:, 1], axis=1) >= min_length]
        if not len(lines):
            continue
        rays = crop.rays(lines.reshape(-1, 2)).reshape(-1, 2, 3)
        normal = np.cross(rays[:, 0], rays[:, 1])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        out.append(rays[np.abs(normal[:, 2]) < np.sin(np.radians(6))])
    return np.concatenate(out) if out else np.zeros((0, 2, 3))


def level(shot: Shot) -> Fit:
    """Correct pitch and roll so that edges which are vertical in reality are vertical in the world.

    Needs a scene with upright edges (buildings, poles). Heading and position are not changed.
    """
    from scipy.optimize import least_squares

    rays = vertical_edges(shot)
    if len(rays) < 20:
        raise AgentMapError(f"only {len(rays)} upright edges found; too few to find the horizon")
    camera = rays @ shot.pose.rotation.T
    n = np.cross(camera[:, 0], camera[:, 1])
    length = np.linalg.norm(n, axis=1)
    n /= length[:, None]
    weight = np.sqrt(np.minimum(length, 0.3) / 0.3)

    def tilt(x):
        up = replace(shot.pose, pitch=x[0], roll=x[1]).rotation[:, 2]
        return np.degrees(np.arcsin(np.clip(n @ up, -1, 1)))

    x0 = np.array([shot.pose.pitch, shot.pose.roll])
    for scale in (1.0, 0.3, 0.1):  # Cauchy with a narrowing width: leaning edges lose their say.
        fit = least_squares(lambda x, s=scale: weight * tilt(x) / s, x0, loss="cauchy")
        x0 = fit.x
    err = tilt(x0)
    good = np.abs(err) < 0.3
    spread = 1.4826 * np.median(np.abs(err[good])) if good.any() else np.inf
    cov = np.linalg.pinv(fit.jac.T @ fit.jac) * (spread / 0.1) ** 2
    s = np.sqrt(np.diag(cov))
    pose = replace(shot.pose, pitch=float(x0[0]), roll=float(x0[1]))
    px = float(np.median(np.abs(err[good]))) * np.pi / 180 * pose.focal if good.any() else np.inf
    return Fit(pose, px, {"pitch": float(s[0]), "roll": float(s[1])}, int(good.sum()), len(rays))


_FIELDS = ("x", "y", "z", "heading", "pitch", "roll", "hfov", "k1")


def resect(
    pose: Pose,
    pixels,
    points,
    *,
    position_sigma: float = 1.0,
    angle_sigma: float = 3.0,
    lens: bool = False,
) -> Fit:
    """Find the camera from pixels whose world points are known, starting from an approximate pose.

    The sigmas say how much the starting pose is trusted, so three good points can already help. `lens` also
    solves field of view and radial distortion of a perspective photo and needs six points or more. Wrong
    pairs are outvoted when most pairs are right; `used` tells how many agreed.
    """
    from scipy.optimize import least_squares

    pixels, points = np.asarray(pixels, float).reshape(-1, 2), np.asarray(points, float).reshape(-1, 3)
    if len(pixels) != len(points) or len(pixels) < (6 if lens else 3):
        raise AgentMapError(f"need {6 if lens else 3} or more pixel and point pairs, got {len(pixels)}")
    names = _FIELDS if lens else _FIELDS[:6]
    start = np.array([*pose.position, pose.heading, pose.pitch, pose.roll, pose.hfov, pose.k1])[: len(names)]
    sigma = np.array([position_sigma] * 3 + [angle_sigma] * 3 + [10.0, 0.2])[: len(names)]

    def build(x):
        kw = {"hfov": float(x[6]), "k1": float(x[7])} if lens else {}
        return replace(
            pose,
            position=tuple(map(float, x[:3])),
            heading=float(x[3]),
            pitch=float(x[4]),
            roll=float(x[5]),
            **kw,
        )

    unit = pose.width / 1000  # a thousandth of the width counts as one sigma

    def error(x):
        px, depth = build(x).project(points)
        d = px - pixels
        if pose.projection == Projection.EQUIRECTANGULAR:
            d[:, 0] = (d[:, 0] + pose.width / 2) % pose.width - pose.width / 2
        d[depth <= 0] = pose.width
        return d

    def residual(x):
        r = np.linalg.norm(error(x), axis=1) / unit
        w = 1 / np.sqrt(np.maximum(1, r / 3))
        return np.concatenate([(error(x) / unit * w[:, None]).ravel(), (x - start) / sigma])

    fit = least_squares(residual, start, x_scale=np.maximum(sigma, 1e-3))
    e = np.linalg.norm(error(fit.x), axis=1)
    s = np.sqrt(np.diag(np.linalg.pinv(fit.jac.T @ fit.jac)))
    good = e < 3 * unit
    return Fit(
        build(fit.x),
        float(np.median(e)),
        {k: float(v) for k, v in zip(names, s, strict=True)},
        int(good.sum()),
        len(e),
    )
