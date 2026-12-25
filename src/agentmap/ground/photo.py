"""Real dimensions from one photograph, for an agent that can point at pixels but cannot measure.

    shot = Photo.of(4032, 3024, hfov=(66, 2))                      # or from_view(...), from_file(...)
    shot = shot.calibrate(vertical=[(x1, y1, x2, y2), ...]).photo  # tilt from edges known to be vertical
    shot = shot.scaled(height_of=((900, 2400), (905, 1500), (2.10, 0.05)))   # a door gives the scale
    print(shot.height(foot=(2000, 2300), top=(2010, 310)))         # 17.8 m +- 0.6 m, and what limits it

Pixels are (u, v) or (u, v, sigma): u to the right, v down, (0, 0) is the top left CORNER of the picture, so
the centre of the first pixel is (0.5, 0.5) and the centre of the picture is (width / 2, height / 2). Pixels
are always in the full-size picture given as width x height; scale up what was read off a smaller copy.

Angles follow `core.geo`: heading clockwise from north, pitch above the horizon. Roll is positive when the
camera is turned clockwise seen from behind it, which makes the horizon in the picture turn anticlockwise.
Panoramas are centred on `heading`. Positions are metres in one local frame, x east, y north, z up.

Quantities the caller supplies are (value, one-sigma error). Every answer is an `Answer`: the error is the
larger of first-order propagation and the 68 % spread of a Monte Carlo run through the full nonlinear
geometry, `low` and `high` bound 95 %, and `budget` lists what each cause contributes. Errors are only as true
as the errors put in. Not modelled: lens distortion left in a perspective picture, and the difference between
the thing that was pointed at and the thing that was meant.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

import numpy as np

from agentmap.core import AgentMapError, Camera, Evidence, Frame, Projection, Provenance, View

from .model import Quantity

Pixel = Sequence[float]
Value = float | Sequence[float]
Segment = Sequence[float]

_STATE = ("heading", "pitch", "roll", "hfov", "x", "y", "z", "cx", "cy")
_LABEL = {
    "heading": "camera heading",
    "pitch": "camera pitch",
    "roll": "camera roll",
    "hfov": "field of view",
    "x": "camera position",
    "y": "camera position",
    "z": "camera altitude",
    "cx": "optical centre",
    "cy": "optical centre",
}
_DRAWS = 4000
_RANK = [Evidence.MEASURED, Evidence.DERIVED, Evidence.ASSUMED]


# ---------------------------------------------------------------- answers and error propagation


@dataclass(frozen=True)
class Answer:
    """A measured value. `error` is one sigma, `low`..`high` holds 95 %, `budget` is one sigma per cause."""

    what: str
    value: float
    error: float
    low: float
    high: float
    evidence: Evidence
    budget: dict[str, float]
    notes: tuple[str, ...] = ()

    @property
    def dominant(self) -> str:
        """Which assumption or input limits the accuracy, in one sentence."""
        total = sum(v * v for v in self.budget.values())
        if not total:
            return "No input carried an error."
        cause, part = max(self.budget.items(), key=lambda kv: kv[1])
        return f"Limited by {cause}: {part:.2g} m, {part * part / total:.0%} of the variance."

    def quantity(self, id: str, provenance: Provenance) -> Quantity:
        return Quantity(
            id=id,
            what=self.what,
            value=self.value,
            error=self.error,
            evidence=self.evidence,
            provenance=provenance,
            method=" ".join(["Single-view metrology.", self.dominant, *self.notes]),
        )

    def __str__(self) -> str:
        head = f"{self.what}: {self.value:.2f} m +- {self.error:.2f} (95 %: {self.low:.2f} to "
        return " ".join([f"{head}{self.high:.2f}), {self.evidence.value}.", self.dominant, *self.notes])


class _Draw:
    """Hands out inputs by key, so an input used twice is the same draw both times and its error cancels."""

    def __init__(self, columns: dict[Any, np.ndarray] | None = None, n: int = 1):
        self.columns, self.n = columns, n
        self.inputs: dict[Any, tuple[str, np.ndarray, np.ndarray]] = {}
        self.bad = np.zeros(n, bool)
        self.why = ""
        self.notes: dict[str, None] = {}
        self.evidence = 0

    def block(self, key: Any, label: str, mean, cov) -> np.ndarray:
        if self.columns is not None:
            return self.columns[key]
        mean = np.asarray(mean, float)
        self.inputs.setdefault(key, (label, mean, np.asarray(cov, float)))
        return mean[None, :]

    def var(self, key: Any, label: str, mean: float, sd: float) -> np.ndarray:
        return self.block(key, label, [mean], [[sd * sd]])[:, 0]

    def ref(self, key: Any, label: str, value: Value) -> np.ndarray:
        mean, sd, given = _value(value)
        if not given:
            self.note(f"No error was given for {label}; 5 % was used.")
        return self.var(key, label, mean, sd)

    def need(self, ok: np.ndarray, why: str) -> None:
        ok = np.broadcast_to(ok, (self.n,))
        if self.columns is None and not ok.all():
            raise AgentMapError(why)
        self.why = self.why or ("" if ok.all() else why)
        self.bad |= ~ok

    def note(self, text: str, evidence: Evidence = Evidence.MEASURED) -> None:
        self.notes[text] = None
        self.evidence = max(self.evidence, _RANK.index(evidence))


def _value(value: Value) -> tuple[float, float, bool]:
    """(value, sigma, whether sigma was given)."""
    pair = np.atleast_1d(np.asarray(value, float))
    if pair.size == 1:
        return float(pair[0]), abs(float(pair[0])) * 0.05, False
    if pair.size != 2 or not np.isfinite(pair).all() or pair[1] < 0:
        raise AgentMapError(f"Expected (value, one-sigma error), got {value!r}.")
    return float(pair[0]), float(pair[1]), True


def _solve(fn: Callable[[_Draw], Sequence[np.ndarray]], names: Sequence[str]) -> list[Answer]:
    """Run `fn` at the stated inputs, slightly off each of them, and on random draws of all of them."""
    return _spread(fn, names)[0]


def _spread(fn, names) -> tuple[list[Answer], np.ndarray, np.ndarray]:
    """The answers for the first outputs of `fn`, and every output as stated and as drawn."""
    probe = _Draw()
    first = np.array([np.broadcast_to(y, (1,))[0] for y in fn(probe)], float)
    if not np.isfinite(first).all():
        raise AgentMapError("The geometry has no finite answer for these pixels.")
    total = sum(len(mean) for _, mean, _ in probe.inputs.values())
    n, at = 1 + 2 * total + _DRAWS, 1
    rng = np.random.default_rng(1)
    columns, steps = {}, {}
    for key, (_, mean, cov) in probe.inputs.items():
        k = len(mean)
        x = np.tile(mean, (n, 1))
        w, v = np.linalg.eigh(cov)
        x[1 + 2 * total :] += rng.standard_normal((_DRAWS, k)) * np.sqrt(np.clip(w, 0, None)) @ v.T
        rows, step = at + 2 * np.arange(k), 0.1 * np.sqrt(np.diag(cov))
        x[rows, range(k)] += step
        x[rows + 1, range(k)] -= step
        columns[key], steps[key] = x, (rows, step)
        at += 2 * k
    draw = _Draw(columns, n)
    with np.errstate(all="ignore"):
        y = np.array([np.broadcast_to(v, (n,)) for v in fn(draw)], float)
    y[:, draw.bad] = np.nan
    cloud = y[:, 1 + 2 * total :]
    cloud = cloud[:, np.isfinite(cloud).all(0)]
    lost = 1 - cloud.shape[1] / _DRAWS
    if lost > 0.025:
        raise AgentMapError(
            f"Too close to degenerate to measure: within the stated errors there is a {lost:.0%} chance that "
            f"the geometry fails. {draw.why}"
        )
    answers = []
    for j, what in enumerate(names):
        parts: dict[str, float] = {}
        for key, (label, _, cov) in probe.inputs.items():
            rows, step = steps[key]
            slope = np.nan_to_num((y[j, rows] - y[j, rows + 1]) / np.where(step > 0, 2 * step, np.inf))
            parts[label] = parts.get(label, 0.0) + max(float(slope @ cov @ slope), 0.0)
        low, p16, p84, high = np.percentile(cloud[j], [2.5, 15.87, 84.13, 97.5]).tolist()
        answers.append(
            Answer(
                what,
                float(first[j]),
                error=max(math.sqrt(sum(parts.values())), (p84 - p16) / 2),
                low=low,
                high=high,
                evidence=_RANK[probe.evidence],
                budget={k: math.sqrt(v) for k, v in sorted(parts.items(), key=lambda kv: -kv[1]) if v > 0},
                notes=tuple(probe.notes),
            )
        )
    return answers, first, cloud


# ---------------------------------------------------------------- the camera


def _camera_rays(projection: Projection, width: int, u, v, hfov, cx, cy) -> np.ndarray:
    """Pixels to unit vectors (right, forward, up) in the camera's own axes. Everything broadcasts."""
    a, b = u - cx, cy - v
    angle = np.radians(hfov)
    if projection == Projection.PERSPECTIVE:
        f = width / 2 / np.tan(angle / 2)
        ray = np.stack(np.broadcast_arrays(a, f, b), -1).astype(float)
        return ray / np.linalg.norm(ray, axis=-1, keepdims=True)
    if projection == Projection.FISHEYE:  # equidistant: radius proportional to the angle off the axis
        r = np.hypot(a, b)
        off = r * angle / width
        k = np.where(r > 0, np.sin(off) / np.where(r > 0, r, 1), angle / width)
        return np.stack(np.broadcast_arrays(a * k, np.cos(off), b * k), -1)
    lon, lat = a * angle / width, b * angle / width
    return np.stack(
        np.broadcast_arrays(np.sin(lon) * np.cos(lat), np.cos(lon) * np.cos(lat), np.sin(lat)), -1
    )


def _axes(heading, pitch, roll) -> np.ndarray:
    """Matrices [..., 3, 3] whose columns are the camera's right, forward and up in east, north, up."""
    h, p, r = (np.radians(np.asarray(a, float)) for a in (heading, pitch, roll))
    h, p, r = np.broadcast_arrays(h, p, r)
    sh, ch, sp, cp, sr, cr = np.sin(h), np.cos(h), np.sin(p), np.cos(p), np.sin(r), np.cos(r)
    right0 = np.stack([ch, -sh, 0 * h], -1)
    up0 = np.stack([-sp * sh, -sp * ch, cp], -1)
    forward = np.stack([cp * sh, cp * ch, sp], -1)
    right = right0 * cr[..., None] - up0 * sr[..., None]
    up = right0 * sr[..., None] + up0 * cr[..., None]
    return np.stack([right, forward, up], -1)


@dataclass(frozen=True, eq=False)
class Photo:
    """One picture with everything known about its camera, and `cov`, the 9 x 9 covariance of that knowledge.

    Build it with `of`, `from_view` or `from_file`. Methods return new photos or `Answer`s; nothing is
    changed.
    """

    width: int
    height_px: int
    projection: Projection
    hfov: float | None
    heading: float | None
    pitch: float
    roll: float
    position: tuple[float, float, float] | None
    cov: np.ndarray
    pick_px: float = 3.0
    ground_slope: float = 0.015
    ground_step: float = 0.05
    scale: tuple | None = None
    assumed: tuple[str, ...] = ()
    centre: tuple[float, float] | None = None  # optical centre in pixels, when an adjustment moved it

    # ---- construction

    @classmethod
    def of(
        cls,
        width: int,
        height: int,
        *,
        projection: Projection | str = Projection.PERSPECTIVE,
        hfov: Value | None = None,
        heading: Value | None = None,
        pitch: Value | None = None,
        roll: Value | None = None,
        position: Sequence[float] | None = None,
        position_error: float = 5.0,
        altitude_error: float | None = None,
        camera_height: Value | None = None,
        pick_px: float = 3.0,
        ground_slope: float = 0.015,
        ground_step: float = 0.05,
    ) -> Photo:
        """A photo from what is known. None means unknown.

        Angles may be bare numbers: heading then counts as good to 5 degrees, pitch and roll to 2, the field
        of view to 3 % (a panorama's to 0). An unknown pitch or roll is taken as level, 5 degrees uncertain
        for panoramas and 10 for others, and makes every answer 'assumed' until `calibrate` or `level` finds
        it. `position` is (x, y) or (x, y, z) of the camera in metres; `position_error` is one sigma along
        each horizontal axis. `ground_slope` is the one-sigma gradient of the ground between the camera and
        the thing, `ground_step` that of kerbs and bumps in metres. `pick_px` is the one-sigma pointing error.
        """
        projection = Projection(projection)
        pano = projection == Projection.EQUIRECTANGULAR
        if pano and hfov is None:
            hfov = (360.0, 0.0)
        if width < 2 or height < 2:
            raise AgentMapError("width and height are the size of the full picture in pixels.")

        bare = {"heading": 5.0, "pitch": 2.0, "roll": 2.0, "hfov": 0.0 if pano else 0.03 * np.max(hfov or 0)}
        loose = 5.0 if pano else 10.0
        known, sds, assumed = {}, [], []
        for name, value in (("heading", heading), ("pitch", pitch), ("roll", roll), ("hfov", hfov)):
            if value is None:
                level = name in ("pitch", "roll")
                known[name] = 0.0 if level else None
                sds.append(loose if level else 0.0)
                assumed += [name] * level
            else:
                known[name], sd, given = _value(value)
                sds.append(sd if given else bare[name])
        limit = 179 if projection == Projection.PERSPECTIVE else 360
        if known["hfov"] is not None and not 0 < known["hfov"] <= limit:
            raise AgentMapError(f"A {projection.value} picture cannot be {known['hfov']} degrees wide.")
        sds += [0.0] * 5
        if position is not None:
            p = [float(c) for c in position]
            position = (p[0], p[1], p[2] if len(p) > 2 else 0.0)
            sds[4:7] = [
                position_error,
                position_error,
                altitude_error or (position_error if len(p) > 2 else 1e3),
            ]
        if projection != Projection.EQUIRECTANGULAR:
            sds[7:9] = [0.005 * width] * 2  # real sensors sit half a percent or so off the axis
        photo = cls(
            width=int(width),
            height_px=int(height),
            projection=projection,
            **known,
            position=position,
            cov=np.diag(np.square(sds)),
            pick_px=pick_px,
            ground_slope=ground_slope,
            ground_step=ground_step,
            assumed=tuple(assumed),
        )
        return photo.scaled(camera_height=camera_height) if camera_height is not None else photo

    @classmethod
    def from_view(cls, view: View | Camera, frame: Frame | None = None, **known) -> Photo:
        """From a core `View` (or a `Camera`, then with width= and height=). `known` overrides, as in `of`.

        With `frame` the camera's position becomes metres in it.
        """
        camera = view.camera if isinstance(view, View) else view
        if isinstance(view, View):
            known = {"width": view.width, "height": view.height, **known}
        if not known.get("width") or not known.get("height"):
            raise AgentMapError("The size of the picture in pixels is needed: width= and height=.")
        for name in ("heading", "pitch", "roll", "hfov"):
            if getattr(camera, name) is not None:
                known.setdefault(name, getattr(camera, name))
        known.setdefault("projection", camera.projection)
        if frame and camera.position:
            known.setdefault("position", frame.to_local(camera.position)[: 3 if camera.position.alt else 2])
            known.setdefault("position_error", camera.position_error_m or 5.0)
        if camera.height_above_ground_m:
            known.setdefault(
                "camera_height", (camera.height_above_ground_m, 0.1 * camera.height_above_ground_m)
            )
        return cls.of(known.pop("width"), known.pop("height"), **known)

    @classmethod
    def from_file(cls, path, **known) -> Photo:
        """From an image file, using its EXIF and panorama (GPano) metadata. `known` overrides, as in `of`.

        The 35 mm equivalent focal length is read as a diagonal one, the usual rule, and taken as good to 4 %
        in angle. Edited or cropped pictures may carry metadata that is no longer true.
        """
        from PIL import Image

        with Image.open(path) as image:
            exif, xmp = image.getexif(), image.info.get("xmp") or b""
            width, height = image.size
        if exif.get(0x0112) in (5, 6, 7, 8):  # shown turned by a quarter
            width, height = height, width
        xmp = xmp.decode("utf8", "ignore") if isinstance(xmp, bytes) else str(xmp)

        def pano(tag: str) -> str | None:
            found = re.search(rf"GPano:{tag}\s*(?:=\s*[\"']|>)\s*([^\"'<]+)", xmp)
            return found.group(1).strip() if found else None

        if (pano("ProjectionType") or "").lower() == "equirectangular":
            known.setdefault("projection", Projection.EQUIRECTANGULAR)
            full, crop = pano("FullPanoWidthPixels"), pano("CroppedAreaImageWidthPixels")
            if full and crop and float(full) > 0:
                known.setdefault("hfov", (min(360.0, 360.0 * float(crop) / float(full)), 0.0))
            for name in ("heading", "pitch", "roll"):
                if angle := pano(f"Pose{name.title()}Degrees"):
                    known.setdefault(name, float(angle))
        focal = exif.get_ifd(0x8769).get(0xA405)
        if focal and known.get("projection", "perspective") == Projection.PERSPECTIVE:
            half = 43.27 / 2 * width / math.hypot(width, height)
            fov = 2 * math.degrees(math.atan(half / float(focal)))
            known.setdefault("hfov", (fov, 0.04 * fov))
        direction = exif.get_ifd(0x8825).get(17)
        if direction is not None:
            known.setdefault("heading", (float(direction), 10.0))
        return cls.of(width, height, **known)

    # ---- state

    @property
    def errors(self) -> dict[str, float]:
        """One-sigma error of each thing known about the camera."""
        return dict(zip(_STATE, np.sqrt(np.diag(self.cov)).tolist(), strict=True))

    def _mean(self) -> np.ndarray:
        x, y, z = self.position or (0.0, 0.0, 0.0)
        centre = self.centre or (self.width / 2, self.height_px / 2)
        return np.array([self.heading or 0.0, self.pitch, self.roll, self.hfov or 60.0, x, y, z, *centre])

    def _with(self, mean: np.ndarray, cov: np.ndarray, **more) -> Photo:
        """The state after an adjustment."""
        return replace(
            self,
            heading=float(mean[0]) % 360 if self.heading is not None else None,
            pitch=float(mean[1]),
            roll=float(mean[2]),
            hfov=float(mean[3]),
            position=tuple(mean[4:7].tolist()) if self.position else None,
            centre=tuple(mean[7:9].tolist()),
            cov=(cov + cov.T) / 2,
            **more,
        )

    def _groups(self) -> list[tuple[str, list[int]]]:
        """Parts of the state that vary together, each with a name for the error budget."""
        used = [i for i in range(9) if self.cov[i, i] > 0]
        tied = [i for i in used if np.count_nonzero(self.cov[i]) > 1]
        names = ", ".join(dict.fromkeys(_LABEL[_STATE[i]] for i in tied))
        alone = [(_LABEL[_STATE[i]], [i]) for i in used if i not in tied]
        return alone + ([(f"camera calibration ({names})", tied)] if tied else [])

    def _state(self, s: _Draw) -> np.ndarray:
        """[n, 9]"""
        if self.hfov is None:
            raise AgentMapError(
                "The field of view is unknown, so pixels are not directions. Give hfov, read it from EXIF, or "
                "use calibrate() with vertical lines and two horizontal directions at right angles."
            )
        if self.assumed:
            s.note(f"Camera {' and '.join(self.assumed)} never known, taken as level.", Evidence.ASSUMED)
        mean = self._mean()
        state = np.tile(mean, (s.n, 1))
        for label, group in self._groups():
            state[:, group] = s.block(
                ("camera", id(self), *group), label, mean[group], self.cov[np.ix_(group, group)]
            )
        return state

    def _rays(self, s: _Draw, pixel: Pixel) -> np.ndarray:
        """Unit direction [n, 3] in east, north, up."""
        state = self._state(s)
        u, v, sd = self._pixel(pixel)
        spot = s.block(("pixel", id(self), u, v), "pointing at pixels", [u, v], np.eye(2) * sd * sd)
        ray = _camera_rays(
            self.projection, self.width, spot[:, 0], spot[:, 1], state[:, 3], state[:, 7], state[:, 8]
        )
        return np.einsum("nij,nj->ni", _axes(state[:, 0], state[:, 1], state[:, 2]), ray)

    def _pixel(self, pixel: Pixel) -> tuple[float, float, float]:
        if len(pixel) not in (2, 3):
            raise AgentMapError(f"A pixel is (u, v) or (u, v, sigma), got {pixel!r}.")
        u, v = float(pixel[0]), float(pixel[1])
        if not (0 <= u <= self.width and 0 <= v <= self.height_px):
            raise AgentMapError(
                f"Pixel ({u:.0f}, {v:.0f}) lies outside the {self.width} x {self.height_px} picture. "
                "Pixels are counted in the full-size picture."
            )
        return u, v, float(pixel[2]) if len(pixel) == 3 else self.pick_px

    def project(self, points) -> np.ndarray:
        """Pixels [n, 2] of points [n, 3] in the local frame (relative to the camera if its position is
        unknown).

        NaN for a point behind a perspective camera. The result can lie outside the picture.
        """
        mean = self._mean()
        if self.hfov is None:
            raise AgentMapError("The field of view is unknown.")
        away = np.atleast_2d(np.asarray(points, float)) - mean[4:7]
        x, y, z = (away @ _axes(*mean[:3])).T
        angle = math.radians(mean[3])
        with np.errstate(all="ignore"):
            if self.projection == Projection.PERSPECTIVE:
                k = np.where(y > 0, self.width / 2 / math.tan(angle / 2) / y, np.nan)
                a, b = x * k, z * k
            elif self.projection == Projection.FISHEYE:
                side = np.hypot(x, z)
                k = (
                    np.where(side > 0, np.arctan2(side, y) / np.where(side > 0, side, 1), 0)
                    * self.width
                    / angle
                )
                a, b = x * k, z * k
            else:
                k = self.width / angle
                a, b = np.arctan2(x, y) * k, np.arctan2(z, np.hypot(x, y)) * k
        return np.stack([mean[7] + a, mean[8] - b], -1)

    # ---- scale

    def scaled(
        self,
        *,
        camera_height: Value | None = None,
        height_of: tuple[Pixel, Pixel, Value] | None = None,
        width_of: tuple[Pixel, Pixel, Value] | None = None,
        distance_to: tuple[Pixel, Value] | None = None,
        typical: bool = False,
    ) -> Photo:
        """The same photo with a metric scale, from exactly one of

        camera_height: metres from the ground to the lens.
        height_of: (foot pixel, top pixel, metres) of an upright thing standing on the ground, such as a door.
        width_of: (pixel, pixel, metres) between two points on the ground.
        distance_to: (pixel on the ground, metres) level distance from the camera, such as to a facade's foot.

        Metres are (value, error). `typical` says that the size is what such things usually measure rather
        than the size of this one; answers are then 'derived' instead of 'measured'. The reference is measured
        again within every answer, so camera errors that touch the reference and the target alike cancel.
        """
        given = [
            (kind, value)
            for kind, value in (
                ("camera_height", (camera_height,)),
                ("height_of", height_of),
                ("width_of", width_of),
                ("distance_to", distance_to),
            )
            if value and value[0] is not None
        ]
        if len(given) != 1:
            raise AgentMapError(
                "Give exactly one reference for the scale: camera_height, height_of, width_of or distance_to."
            )
        if _value(given[0][1][-1])[0] <= 0:
            raise AgentMapError("The size of the reference must be above zero.")
        return replace(self, scale=(*given[0], typical))

    def _lens_height(self, s: _Draw) -> np.ndarray:
        """Metres from the ground under the camera to the lens."""
        if self.scale is None:
            raise AgentMapError(
                "The picture has no scale. Use scaled() with the camera's height above ground, or something "
                "of known height, width or distance."
            )
        kind, value, typical = self.scale
        if typical:
            s.note("The scale rests on a typical size, not one measured here.", Evidence.DERIVED)
        if kind == "camera_height":
            h = s.ref("scale", "the camera's height above ground", value[0])
        else:
            known = s.ref("scale", f"the reference ({kind.replace('_', ' ')})", value[-1])
            one = np.ones(s.n)
            step = self._step(s, one)
            # The bump in metres is small against the scale, so it is applied with the scale found without it.
            if kind == "height_of":
                size = self._standing(s, value[0], value[1], one)
            elif kind == "width_of":
                a, b = self._ground(s, value[0], one), self._ground(s, value[1], one)
                size = np.hypot(a[:, 0] - b[:, 0], a[:, 1] - b[:, 1])
            else:
                a = self._ground(s, value[0], one)
                size = np.hypot(a[:, 0], a[:, 1])
            s.need(size > 1e-6, "The reference has no size in the picture, or its top is below its foot.")
            h = known / size + step
        s.need(h > 0, "The camera's height above the ground is not clearly above zero.")
        return h

    def _step(self, s: _Draw, like, key="reference") -> np.ndarray:
        return s.var(("step", key), "kerbs and bumps in the ground", 0.0, self.ground_step) * like

    def _tilt(self, s: _Draw) -> np.ndarray:
        return s.block("slope", "slope of the ground", [0.0, 0.0], np.eye(2) * self.ground_slope**2)

    def _ground(self, s: _Draw, pixel: Pixel, h: np.ndarray, step=0.0) -> np.ndarray:
        """Where the ray meets the ground, metres from the lens; the lens is `h` above the ground plane."""
        ray = self._rays(s, pixel)
        slope = self._tilt(s)
        drop = slope[:, 0] * ray[:, 0] + slope[:, 1] * ray[:, 1] - ray[:, 2]
        u, v, _ = self._pixel(pixel)
        s.need(
            drop > 1e-6,
            f"Pixel ({u:.0f}, {v:.0f}) is at or above the horizon, so it is not a point on the ground at any "
            "finite distance. A foot lower in the picture, or a known distance or facade, is needed.",
        )
        with np.errstate(all="ignore"):
            return ray * ((h - step) / drop)[:, None]

    def _standing(self, s: _Draw, foot: Pixel, top: Pixel, h: np.ndarray, step=0.0) -> np.ndarray:
        base = self._ground(s, foot, h, step)
        return self._above(s, base, top) - base[:, 2]

    def _above(self, s: _Draw, base: np.ndarray, top: Pixel) -> np.ndarray:
        """Height over the lens of the point straight above `base` that pixel `top` shows."""
        ray = self._rays(s, top)
        away = np.hypot(base[:, 0], base[:, 1])
        s.need(away > 1e-6, "The foot is straight below the camera.")
        ahead = (ray[:, 0] * base[:, 0] + ray[:, 1] * base[:, 1]) / away
        aside = (ray[:, 0] * base[:, 1] - ray[:, 1] * base[:, 0]) / away
        s.need(ahead > 1e-3, "The top is straight overhead or behind the camera as seen towards the foot.")
        if s.columns is None:
            off = abs(math.degrees(math.atan2(aside[0], ahead[0])))
            if off > 10:
                raise AgentMapError(
                    f"The top is {off:.0f} degrees to the side of the foot, so not straight above it. If the "
                    "camera is tilted, calibrate() with vertical lines first; for a wall seen aslant use "
                    "facade()."
                )
            if off > 2:
                s.note(f"The top was pointed at {off:.1f} degrees to the side of the foot.")
        return ray[:, 2] / ahead * away

    # ---- measuring on the ground and upright things

    def distance(self, a: Pixel, b: Pixel | None = None) -> Answer:
        """Level distance between two pixels on the ground, or from the camera to one. Needs a scale."""

        def fn(s):
            h = self._lens_height(s)
            p = self._ground(s, a, h, self._step(s, 1.0, "a"))
            q = np.zeros((1, 3)) if b is None else self._ground(s, b, h, self._step(s, 1.0, "b"))
            return (np.hypot(p[:, 0] - q[:, 0], p[:, 1] - q[:, 1]),)

        name = "distance from the camera" if b is None else "distance between two points on the ground"
        return _solve(fn, [name])[0]

    def height(self, foot: Pixel | None, top: Pixel, *, distance: Value | None = None) -> Answer:
        """Height of an upright thing from the pixels of its foot and of the point straight above it.

        Without `distance` the foot must be where it meets the ground, and a scale is needed. With `distance`,
        metres on the level from the camera to the thing, no scale is needed and the foot may be any lower
        point of it. With a distance and foot None, because the foot is hidden, the ground level comes from
        the camera's height. For a facade seen at an angle use `facade(...).heights`.
        """

        def fn(s):
            if distance is None:
                if foot is None:
                    raise AgentMapError("With the foot hidden, height() needs the distance to the thing.")
                size = self._standing(s, foot, top, self._lens_height(s), self._step(s, 1.0, "a"))
            else:
                away = s.ref("distance", "the distance to the thing", distance)
                s.need(away > 0, "The distance is not clearly above zero.")
                ray = self._rays(s, foot if foot is not None else top)
                flat = np.hypot(ray[:, 0], ray[:, 1])
                s.need(flat > 1e-6, "The pixel looks straight up or down.")
                base = ray * (away / flat)[:, None]
                if foot is None:
                    base = np.stack([base[:, 0], base[:, 1], self._level(s, base)], -1)
                size = self._above(s, base, top) - base[:, 2]
            s.need(size > 0, "The top is not above the foot.")
            return (size,)

        return _solve(fn, ["height"])[0]

    def _level(self, s: _Draw, at: np.ndarray) -> np.ndarray:
        """Height of the ground at a point, seen from the lens."""
        slope = self._tilt(s)
        under = -self._lens_height(s) + self._step(s, 1.0, "a")
        return under + slope[:, 0] * at[:, 0] + slope[:, 1] * at[:, 1]

    def facade(
        self,
        *,
        outline: tuple[Sequence[float], Sequence[float]] | None = None,
        outline_error: float = 0.5,
        feet: tuple[Pixel, Pixel] | None = None,
        direction: Value | None = None,
        on: Pixel | None = None,
        distance: Value | None = None,
    ) -> Facade:
        """The upright plane of a wall, from one of

        outline: two points (x, y) of the wall in the local frame, from a building outline, each good to
            `outline_error` metres. Needs the camera's position and heading; no scale.
        feet: two pixels where the wall meets the ground, well apart. Needs a scale.
        direction: (degrees, error), such as one of `Calibration.walls`, clockwise from the picture's centre column
            along which the wall runs; with `on`, a pixel on the wall, and either `distance`, metres from the
            camera square to the wall, or else a scale, with `on` where the wall meets the ground.
        """
        if sum(x is not None for x in (outline, feet, direction)) != 1:
            raise AgentMapError("Give one of outline, feet or direction.")
        if outline is not None:
            if self.heading is None or self.position is None:
                raise AgentMapError("A wall from an outline needs the camera's position and heading.")
            a, b = (tuple(float(c) for c in p[:2]) for p in outline)
            if math.dist(a, b) < 1e-6:
                raise AgentMapError("The two outline points are the same.")
            return Facade(self, ("outline", a, b, outline_error))
        if feet is not None:
            return Facade(self, ("feet", *feet))
        if on is None:
            raise AgentMapError("A wall from its direction also needs `on`, a pixel on it.")
        return Facade(self, ("direction", direction, on, distance))

    # ---- finding the camera

    def _adjust(
        self, residuals, extra=(), begin=None, rounds: int = 60
    ) -> tuple[np.ndarray, np.ndarray, float, int]:
        """Least squares over the uncertain part of the state plus `extra` unknowns.

        `residuals(mean9, extra)` returns residuals in sigmas. Present knowledge takes part as it is. Returns
        the joint mean and covariance over [9 + extra], the misfit per degree of freedom and those degrees.
        `begin` is where to start when not at present knowledge.
        """
        free = np.flatnonzero(np.diag(self.cov) > 0)
        prior_mean, prior_inv = self._mean(), np.linalg.inv(np.linalg.cholesky(self.cov[np.ix_(free, free)]))
        k = len(free)

        def full(p):
            mean = prior_mean.copy()
            mean[free] = p[:k]
            return mean

        def f(p):
            return np.concatenate([prior_inv @ (p[:k] - prior_mean[free]), residuals(full(p), p[k:])])

        start = np.concatenate([(prior_mean if begin is None else begin)[free], extra])
        p, jac, cost = _least_squares(f, start, rounds)
        normal = jac.T @ jac
        scale = np.sqrt(np.diag(normal))
        if (scale == 0).any() or np.linalg.cond(normal / np.outer(scale, scale)) > 1e13:
            raise AgentMapError("What was given does not determine the camera.")
        cov = np.linalg.inv(normal)
        dof = len(f(p)) - len(p)
        misfit = cost / dof if dof > 0 else 1.0
        if misfit > 1:
            cov = cov * misfit
        index = np.concatenate([free, 9 + np.arange(len(p) - k)]).astype(int)
        joint = np.zeros((9 + len(p) - k,) * 2)
        joint[np.ix_(index, index)] = cov
        return np.concatenate([full(p), p[k:]]), joint, misfit, dof

    def calibrate(
        self,
        vertical: Sequence[Segment] = (),
        horizontal: Sequence[Segment] = (),
        horizontal2: Sequence[Segment] = (),
        *,
        floor_deg: float = 0.0,
    ) -> Calibration:
        """Tilt, field of view and wall directions from straight edges, each (u1, v1, u2, v2) in pixels.

        vertical: edges that are plumb in reality: corners of buildings, window jambs, lamp posts.
        horizontal: level edges that all run the same way: floor lines, sills and cornices of one facade.
        horizontal2: the same for a second facade, at 90 degrees to the first.
        floor_deg: extra error of each edge, for edges that are not perfectly plumb or straight.

        Long edges far apart in the picture fix the most. What was already known takes part with its error. An
        unknown field of view needs a tilted camera or two horizontal directions both seen in perspective.
        """
        lines = [np.asarray(group, float).reshape(-1, 4) for group in (vertical, horizontal, horizontal2)]
        if not sum(map(len, lines)):
            raise AgentMapError("calibrate() needs at least one edge as (u1, v1, u2, v2).")
        if len(lines[2]) and not len(lines[1]):
            lines[1], lines[2] = lines[2], lines[1]
        for u1, v1, u2, v2 in np.concatenate(lines):
            self._pixel((u1, v1))
            self._pixel((u2, v2))
            if math.dist((u1, v1), (u2, v2)) < 3 * self.pick_px:
                raise AgentMapError(f"The edge from ({u1:.0f}, {v1:.0f}) is too short to have a direction.")
        unknown_fov = self.hfov is None
        start = self
        if unknown_fov or self.assumed:
            cov = self.cov.copy()
            if unknown_fov:
                cov[3, 3] = 40.0**2
            for i, name in ((1, "pitch"), (2, "roll")):
                if name in self.assumed:
                    cov[i, i] *= 9
            start = replace(self, cov=cov)
        level = bool(len(lines[1]))
        which = np.repeat([0, 1, 2], [len(g) for g in lines])
        ends = np.concatenate(lines)

        def miss(mean, walls, ends):
            """Sine of the angle between each edge's plane through the lens and its due direction."""
            rays = [
                _camera_rays(self.projection, self.width, ends[..., i], ends[..., i + 1], *mean[[3, 7, 8]])
                for i in (0, 2)
            ]
            normal = np.cross(rays[0], rays[1]) @ _axes(0.0, mean[1], mean[2]).T
            normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
            aim = np.array([[0.0, 0, 1]] * 3)
            if level:
                turn = np.radians([walls[0], walls[0] + 90])
                aim[1:] = np.stack([np.sin(turn), np.cos(turn), 0 * turn], -1)
            return np.einsum("...ij,ij->...i", normal, aim[which])

        def sigma(mean, walls):
            here, var = miss(mean, walls, ends), math.radians(floor_deg) ** 2
            for i in range(4):
                off = ends.copy()
                off[:, i] += 0.5
                var = var + ((miss(mean, walls, off) - here) / 0.5 * self.pick_px) ** 2
            return np.sqrt(var)

        def residuals(mean, walls):
            if not 5 < mean[3] <= 360 or (self.projection == Projection.PERSPECTIVE and mean[3] > 170):
                return np.full(len(ends), 1e6)
            return miss(mean, walls, ends) / weight

        fovs = (40.0, 65.0, 95.0) if unknown_fov else (self.hfov,)
        starts = []
        for fov in fovs:
            trial = replace(start, hfov=fov)
            # Coarse sweep for the wall direction, then the full adjustment from the best few.
            seeds = [np.zeros(0)]
            if level:
                mean = trial._mean()
                weight = sigma(mean, [0.0])
                sweep = np.arange(0, 180, 5.0)
                cost = [np.minimum(np.abs(residuals(mean, [a])), 50).sum() for a in sweep]
                seeds = [sweep[i : i + 1] for i in np.argsort(cost)[:4]]
            starts += [(trial, trial._mean(), seed) for seed in seeds]
        ranked = []
        # A few steps from every start, then all the way from the best two.
        for rounds, repeats in ((5, 1), (60, 3)):
            ranked = []
            for trial, mean, walls in starts:
                try:
                    for _ in range(repeats):
                        weight = sigma(mean, walls)
                        got = trial._adjust(residuals, walls, mean, rounds)
                        mean, walls = got[0][:9], got[0][9:]
                except (AgentMapError, np.linalg.LinAlgError):
                    continue
                ranked.append((got[2], len(ranked), got, (trial, mean, walls)))
            ranked.sort(key=lambda x: x[:2])
            starts = [start for *_, start in ranked[:2]]
        if not ranked:
            raise AgentMapError(
                "These edges do not determine the camera. Longer edges, further apart, would."
            )
        mean, cov, misfit, dof = ranked[0][2]
        sds = np.sqrt(np.diag(cov))
        if unknown_fov and sds[3] > 0.15 * mean[3]:
            raise AgentMapError(
                f"The field of view stays open ({mean[3]:.0f} +- {sds[3]:.0f} degrees): the vanishing "
                "points are too close to infinity. Two walls at right angles, both seen in perspective, or a "
                "known hfov would settle it."
            )
        notes = []
        if misfit > 4:
            notes.append(
                f"The edges disagree {math.sqrt(misfit):.1f} times more than their stated error; one may be of "
                "another direction, or the lens bends straight lines. Errors were widened to match."
            )
        known = [n for n, i in (("pitch", 1), ("roll", 2)) if sds[i] < math.sqrt(self.cov[i, i]) / 3]
        photo = replace(self, hfov=mean[3])._with(
            np.r_[self.heading or 0.0, mean[1:9]],
            cov[:9, :9],
            assumed=tuple(a for a in self.assumed if a not in known),
        )
        walls = ()
        if level:
            sd = float(sds[9])
            walls = ((float(mean[9]) % 180, sd), (float(mean[9] + 90) % 180, sd))
        return Calibration(photo, walls, math.sqrt(misfit), tuple(notes))

    def level(self, image, *, floor_deg: float = 0.1) -> Calibration:
        """Pitch and roll found from the picture itself: the direction most near-vertical edges agree on.

        `image` is the picture as an array or PIL image, at any size. Works on streets and facades with many
        plumb edges on at least two sides. The error includes `floor_deg` per edge. Needs a field of view.
        Raises when too few edges agree. `Calibration.edges` holds the edges used, so they can be looked at.
        """
        if self.hfov is None:
            raise AgentMapError("level() needs a field of view; calibrate() can find one from pointed edges.")
        lines = find_edges(image)
        whole = np.array([self.width, self.height_px] * 2)
        lines = np.clip(lines * whole / np.array(_size(image) * 2), 0, whole)  # a fitted end may stick out
        mean = self._mean()
        ends = [
            _camera_rays(self.projection, self.width, lines[:, i], lines[:, i + 1], *mean[[3, 7, 8]])
            for i in (0, 2)
        ]
        turn = _axes(0.0, mean[1], mean[2])
        normal = np.cross(*ends) @ turn.T
        length = np.linalg.norm(normal, axis=1)  # the angle the edge spans
        keep = length > math.radians(1.0)
        lines, normal, length = lines[keep], normal[keep] / length[keep, None], length[keep]
        reach = math.radians(max(8.0, min(25.0, 3 * math.sqrt(max(self.cov[1, 1], self.cov[2, 2])))))
        near = np.abs(normal[:, 2]) < math.sin(reach)
        lines, normal, length = lines[near], normal[near], length[near]
        few = "Too few vertical edges agree in this picture to level it. calibrate() takes edges by hand."
        if len(lines) < 8:
            raise AgentMapError(few)
        rng = np.random.default_rng(1)
        pairs = rng.choice(len(lines), (3000, 2), p=length / length.sum())
        up = np.cross(normal[pairs[:, 0]], normal[pairs[:, 1]])
        size = np.linalg.norm(up, axis=1)
        up = up[size > 0.1] / size[size > 0.1, None]
        up *= np.sign(up[:, 2:])
        up = up[up[:, 2] > math.cos(reach)]
        if not len(up):
            raise AgentMapError(few)
        fit = np.abs(up @ normal.T) < math.radians(0.4)
        votes = fit @ length
        aim = up[np.argmax(votes)]
        for _ in range(5):
            inside = np.abs(normal @ aim) < math.radians(0.6)
            w, v = np.linalg.eigh((normal[inside] * length[inside, None]).T @ normal[inside])
            aim = v[:, 0] * np.sign(v[2, 0])
        inside = np.abs(normal @ aim) < math.radians(0.6)
        if inside.sum() < 8 or aim[2] < math.cos(reach):
            raise AgentMapError(few)
        order = np.flatnonzero(inside)[np.argsort(-length[inside])][:400]
        # Edges on one facade share its lean, so many edges do not make the error arbitrarily small.
        found = replace(self, pick_px=max(1.0, self.width / _size(image)[0])).calibrate(
            vertical=lines[order], floor_deg=floor_deg * math.sqrt(max(len(order) / 8, 1))
        )
        return replace(found, photo=replace(found.photo, pick_px=self.pick_px), edges=lines[order])

    def locate(
        self, landmarks: Sequence[tuple[Pixel, Sequence[float]]], *, landmark_error: float = 0.5
    ) -> Photo:
        """The camera's position and heading from three or more upright edges whose place is known.

        Each landmark is (pixel, (x, y)) in the local frame, for instance corners of buildings from their
        outlines, good to `landmark_error` metres. Only bearings are used, so any height on the corner will
        do. Starts from the photo's approximate position and heading. Raises when the landmarks contradict
        each other, which mostly means that one was mistaken for another.
        """
        if self.position is None or self.heading is None:
            raise AgentMapError("locate() needs an approximate position and heading to start from.")
        if len(landmarks) < 2:
            raise AgentMapError("locate() needs at least two landmarks, and three to notice a mistaken one.")
        picks = np.array([self._pixel(p) for p, _ in landmarks])
        places = np.array([p[:2] for _, p in landmarks], float)

        def bearing(mean, du=0, dv=0):
            u, v = picks[:, 0] + du, picks[:, 1] + dv
            ray = _camera_rays(self.projection, self.width, u, v, *mean[[3, 7, 8]]) @ _axes(*mean[:3]).T
            return np.arctan2(ray[:, 0], ray[:, 1])

        def residuals(mean, _):
            away = places - mean[4:6]
            seen = bearing(mean)
            pick = (
                np.hypot(_wrap(bearing(mean, 1, 0) - seen), _wrap(bearing(mean, 0, 1) - seen)) * picks[:, 2]
            )
            place = landmark_error / np.maximum(np.hypot(*away.T), 0.1)
            return _wrap(seen - np.arctan2(*away.T)) / np.hypot(pick, place)

        mean, cov, misfit, _ = self._adjust(residuals)
        if misfit > 9:
            raise AgentMapError(
                f"The landmarks contradict each other or the starting position: the misfit is "
                f"{math.sqrt(misfit):.1f} times the stated errors. One of them is probably another corner."
            )
        return self._with(mean, cov)


@dataclass(frozen=True, eq=False)
class Calibration:
    """`photo` with what was found; `walls`, the (degrees, error) for `facade(direction=...)` along which the
    `horizontal` and `horizontal2` edges run; and `misfit`, near 1 when the edges agree within their error."""

    photo: Photo
    walls: tuple[tuple[float, float], ...]
    misfit: float
    notes: tuple[str, ...] = ()
    edges: np.ndarray | None = None


# ---------------------------------------------------------------- facades


class Size(NamedTuple):
    width: Answer
    height: Answer


@dataclass(frozen=True, eq=False)
class Facade:
    """An upright plane. Build it with `Photo.facade`."""

    photo: Photo
    source: tuple

    def _plane(self, s: _Draw) -> tuple[np.ndarray, np.ndarray]:
        """Unit level normal [n, 2] pointing from the camera into the wall, and the distance along it."""
        kind, *args = self.source
        photo = self.photo
        if kind == "direction":
            wall, on, distance = args
            state = photo._state(s)
            turn = s.ref("wall", "the wall's direction", wall)
            turn = np.radians(turn + state[:, 0])
            normal = np.stack([np.cos(turn), -np.sin(turn)], -1)
            if distance is None:
                foot = photo._ground(s, on, photo._lens_height(s), photo._step(s, 1.0, "a"))
                away = (foot[:, :2] * normal).sum(-1)
            else:
                away = s.ref("distance", "the distance to the wall", distance)
                facing = (photo._rays(s, on)[:, :2] * normal).sum(-1)
                normal = normal * np.sign(facing[0])
        else:
            if kind == "outline":
                a, b, error = args
                state = photo._state(s)
                ends = [
                    s.block(("outline", i), "the building outline", p, np.eye(2) * error**2) - state[:, 4:6]
                    for i, p in enumerate((a, b))
                ]
            else:
                h = photo._lens_height(s)
                step = photo._step(s, 1.0, "a")
                ends = [photo._ground(s, p, h, step)[:, :2] for p in args]
            run = ends[1] - ends[0]
            length = np.hypot(run[:, 0], run[:, 1])
            s.need(length > 1e-6, "The two points of the wall coincide.")
            normal = np.stack([run[:, 1], -run[:, 0]], -1) / length[:, None]
            away = (ends[0] * normal).sum(-1)
        if away[0] < 0:
            normal, away = -normal, -away
        s.need(away > 1e-3, "The wall is seen edge-on: its plane passes through the camera.")
        return normal, away

    def _hit(self, s: _Draw, pixel: Pixel, proud=0.0) -> np.ndarray:
        """Point [n, 3] on the wall, or `proud` metres in front of it, relative to the lens."""
        normal, away = self._plane(s)
        ray = self.photo._rays(s, pixel)
        facing = (ray[:, :2] * normal).sum(-1)
        u, v, _ = self.photo._pixel(pixel)
        s.need(
            (facing > 1e-3) & (away > proud),
            f"The line of sight through pixel ({u:.0f}, {v:.0f}) runs along the wall or away from it.",
        )
        with np.errstate(all="ignore"):
            return ray * ((away - proud) / facing)[:, None]

    def _along(self, s: _Draw, point: np.ndarray) -> np.ndarray:
        normal, _ = self._plane(s)
        return point[:, 0] * normal[:, 1] - point[:, 1] * normal[:, 0]

    def distance(self) -> Answer:
        """From the camera square to the wall."""
        return _solve(lambda s: (self._plane(s)[1],), ["distance to the wall"])[0]

    def size(self, a: Pixel, b: Pixel) -> Size:
        """Width and height between two points on the wall: corners of a window, or two floor lines."""

        def fn(s):
            p, q = self._hit(s, a), self._hit(s, b)
            return np.abs(self._along(s, p) - self._along(s, q)), np.abs(p[:, 2] - q[:, 2])

        return Size(*_solve(fn, ["width on the wall", "height on the wall"]))

    def heights(
        self, pixels: Sequence[Pixel], *, foot: Pixel | None = None, proud: Value = (0.0, 0.2)
    ) -> list[Answer]:
        """Height above the ground of points on the wall: floor lines, sills, the eaves.

        `foot` is where the wall meets the ground; when it is hidden the ground level comes from the camera's
        height, which needs a scale. `proud` is how far the pointed edges stand out from the wall's plane, as
        a cornice or gutter does: near a tall wall, half a metre changes the answer by a metre.
        """

        def fn(s):
            zero = None if foot is None else self._hit(s, foot)[:, 2]
            out = s.var("proud", "how far the edge stands out from the wall", *_value(proud)[:2])
            points = [self._hit(s, p, out) for p in pixels]
            return [p[:, 2] - (self.photo._level(s, p) if zero is None else zero) for p in points]

        return _solve(fn, [f"height of point {i + 1} on the wall" for i in range(len(pixels))])


# ---------------------------------------------------------------- several views


class Point(NamedTuple):
    """A point in the local frame, with the 3 x 3 covariance of (x, y, z). `misfit` is near 1 when the views
    agree within their errors."""

    x: Answer
    y: Answer
    z: Answer
    cov: np.ndarray
    misfit: float


def triangulate(sights: Sequence[tuple[Photo, Pixel]]) -> Point:
    """One real point seen in two or more photos with known position, heading and pitch.

    The photos' errors are taken as independent; an offset that all positions share, as in one drive with a
    satellite receiver, moves the point and the cameras alike. Without real altitudes z counts from the lens.
    """
    if len(sights) < 2:
        raise AgentMapError("Triangulation needs the same point in two or more photos.")
    if any(p.position is None or p.heading is None for p, _ in sights):
        raise AgentMapError("Every photo needs a position and a heading.")
    weights = np.ones(len(sights))

    def fn(s):
        """The point with the least squared distance to the lines of sight, then how far each line misses it."""
        rays = np.stack([p._rays(s, pixel) for p, pixel in sights], 1)
        lens = np.stack([p._state(s)[:, 4:7] for p, _ in sights], 1)
        across = (np.eye(3) - rays[..., :, None] * rays[..., None, :]) * weights[:, None, None]
        normal = across.sum(1)
        s.need(np.linalg.eigvalsh(normal)[:, 0] > 1e-9 * weights.sum(), "The lines of sight are parallel.")
        point = np.linalg.solve(normal + 1e-15 * np.eye(3), (across @ lens[..., None]).sum(1))[..., 0]
        away = point[:, None] - lens
        s.need(
            ((away * rays).sum(-1) > 0).all(1),
            "The lines of sight meet behind a camera: the pixels show different things, a heading is off, or "
            "the photos were taken too close together.",
        )
        miss = (across @ away[..., None])[..., 0].reshape(s.n, -1)
        return [*point.T, *miss.T, *np.linalg.norm(away, axis=-1).T]

    names = ["x of the point", "y of the point", "z of the point"]
    count = len(sights)
    weights = 1 / _spread(fn, names)[1][-count:] ** 2  # a line of sight is less sure the longer it is
    answers, first, cloud = _spread(fn, names)
    miss, drawn = first[3 : 3 + 3 * count], cloud[3 : 3 + 3 * count]
    size, axes = np.linalg.eigh(np.cov(drawn))
    size, axes = size[3 - 2 * count :], axes[:, 3 - 2 * count :]  # two angles per view fix three unknowns
    misfit = math.sqrt(float(((miss @ axes) ** 2 / np.maximum(size, 1e-300)).mean())) if size[0] > 0 else 0.0
    if misfit > 4:
        raise AgentMapError(
            f"The lines of sight miss each other by {misfit:.0f} times their errors. The pixels probably show "
            "different things, or a heading or position is wrong."
        )
    widen = max(misfit, 1.0)
    cov = np.cov(cloud[:3]) * widen**2
    if max(a.error for a in answers) * widen > 0.3 * first[-count:].min():
        raise AgentMapError(
            "The views are too close together for the stated camera errors: the distance is open. Photos taken "
            "further apart are needed."
        )
    answers = [
        replace(
            a,
            error=a.error * widen,
            low=a.value + (a.low - a.value) * widen,
            high=a.value + (a.high - a.value) * widen,
        )
        for a in answers
    ]
    return Point(*answers, cov, misfit)


# ---------------------------------------------------------------- pixels and numbers


def find_edges(image, *, size: int = 4096) -> np.ndarray:
    """Straight edges in a picture as [n, 4] = (u1, v1, u2, v2), in the pixels of `image`, longest first.

    Neighbouring pixels whose brightness changes in the same direction form one edge (Burns, Hanson and
    Riseman, 1986). Pictures wider than `size` are reduced first.
    """
    from PIL import Image
    from scipy import ndimage

    picture = image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image))
    picture = picture.convert("L")
    full = picture.width
    if full > size:
        picture = picture.resize((size, round(picture.height * size / full)), Image.Resampling.BOX)
    grey = np.asarray(picture, np.float32)
    gx = ndimage.gaussian_filter(grey, 1.0, order=(0, 1))
    gy = ndimage.gaussian_filter(grey, 1.0, order=(1, 0))
    strength = np.hypot(gx, gy)
    strong = strength > max(2.0, float(np.percentile(strength, 70)))
    angle = np.arctan2(gy, gx)
    found = []
    for shift in (0.0, 0.5):  # two sets of bins, so that no direction sits on a border in both
        bins = np.floor(angle / (math.pi / 8) + shift).astype(int) % 16
        for b in range(16):
            label, count = ndimage.label(strong & (bins == b), np.ones((3, 3)))
            sizes = np.bincount(label.ravel(), minlength=count + 1)
            sizes[0] = 0
            v, u = np.nonzero(sizes[label] >= 25)
            if not len(u):
                continue
            _, k = np.unique(label[v, u], return_inverse=True)
            w = strength[v, u]
            total = np.bincount(k, w)
            mu, mv = np.bincount(k, w * u) / total, np.bincount(k, w * v) / total
            du, dv = u - mu[k], v - mv[k]
            uu, uv, vv = (np.bincount(k, w * a) / total for a in (du * du, du * dv, dv * dv))
            turn = 0.5 * np.arctan2(2 * uv, uu - vv)
            cu, cv = np.cos(turn), np.sin(turn)
            thick = np.sqrt(np.maximum(uu * cv**2 - 2 * uv * cu * cv + vv * cu**2, 0))
            along = du * cu[k] + dv * cv[k]
            lo, hi = np.full(len(mu), np.inf), np.full(len(mu), -np.inf)
            np.minimum.at(lo, k, along)
            np.maximum.at(hi, k, along)
            good = (hi - lo > max(12, 0.006 * grey.shape[1])) & (thick < 1.5)
            ends = np.stack([mu + lo * cu, mv + lo * cv, mu + hi * cu, mv + hi * cv], -1)
            found.append(np.c_[ends, hi - lo][good])
    lines = np.concatenate(found) if found else np.zeros((0, 5))
    lines = lines[np.argsort(-lines[:, 4])]
    # The same edge from both sets of bins: keep the longer.
    taken, keep = set(), []
    for i, (u1, v1, u2, v2, _) in enumerate(lines):
        cell = (round((u1 + u2) / 12), round((v1 + v2) / 12))
        if cell not in taken:
            taken.add(cell)
            keep.append(i)
    return (lines[keep, :4] + 0.5) * (full / grey.shape[1])


def _size(image) -> tuple[int, int]:
    if hasattr(image, "convert"):
        return image.size
    shape = np.shape(image)
    return shape[1], shape[0]


def _wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def _least_squares(f, p: np.ndarray, rounds: int = 60) -> tuple[np.ndarray, np.ndarray, float]:
    """Levenberg-Marquardt with a numerical Jacobian: solution, Jacobian there, sum of squares."""
    p, damp = np.asarray(p, float), 1e-3

    def slope(p):
        return np.stack([(f(p + e) - f(p - e)) / 2e-4 for e in np.eye(len(p)) * 1e-4], -1)

    r = f(p)
    for _ in range(rounds):
        jac = slope(p)
        normal, grad = jac.T @ jac, jac.T @ r
        done = True
        for _ in range(12):
            step = np.linalg.solve(normal + damp * np.diag(np.diag(normal) + 1e-12), -grad)
            new = f(p + step)
            if new @ new < r @ r:
                done = np.abs(step).max() < 1e-7 or r @ r - new @ new < 1e-7 * (new @ new) + 1e-12
                p, r, damp = p + step, new, damp / 5
                break
            damp *= 5
        if done:
            break
    return p, slope(p), float(r @ r)
