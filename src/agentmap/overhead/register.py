"""Where a picture really lies: its shift against the map, measured on the spot and taken out.

Survey photographs agree with building outlines to half a metre (Madrid, Berlin, Auckland, Paris). Satellite pictures
are 3 to 23 m off (Satellogic in eight cities), uploaded ones by anything. Two judges: outlines, fine but absent or
ambiguous in places, and Sentinel-2, everywhere and good to about 6 m."""

from __future__ import annotations

import json
import math
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from agentmap.core import AgentMapError, LatLon

from .model import Source

WIDE, FINE, COARSE = (
    1000.0,
    1.0,
    2.5,
)  # the square compared, and metres per pixel with outlines and with Sentinel-2
LIMIT = 60.0  # no shift beyond this is believed


def doubtful(s: Source) -> bool:
    """Pictures whose maker did not tie them to surveyed ground."""
    return s.gsd_m < 9 and s.shift_m is None and (s.kind == "satellite" or s.id.startswith("openaerialmap"))


def placed(s: Source, at: LatLon) -> Source:
    """The same source with `shift_m` and `position_error_m` as measured around `at`; unchanged if nothing told."""
    if not doubtful(s):
        return s
    from agentmap.core.http import cache_dir
    from agentmap.ground.net import put_atomic

    cell = f"{round(at.lat / 0.01)}_{round(at.lon / 0.01 * math.cos(math.radians(at.lat)))}"
    kept = cache_dir() / "overhead_shift" / f"{re.sub(r'[^a-z0-9-]', '-', s.id)}_{cell}.json"
    if kept.exists():
        found = json.loads(kept.read_text())
    else:
        found, whole = _measure(s, at)
        if whole:  # nothing failed on the way, so asking again would say the same
            put_atomic(kept, json.dumps(found).encode())
    return s.model_copy(update=found) if found else s


def _measure(s: Source, at: LatLon) -> tuple[dict, bool]:
    from scipy.ndimage import gaussian_filter

    from .dynamic import sentinel2
    from .readers import Window, read

    still = s.model_copy(update={"shift_m": (0.0, 0.0)})

    def judge():
        return read(sentinel2(at, WIDE / 2)[0], Window(at, WIDE, WIDE, COARSE))

    whole, got = True, []
    with ThreadPoolExecutor(3) as pool:
        jobs = [
            pool.submit(read, still, Window(at, WIDE, WIDE, FINE)),
            pool.submit(judge),
            pool.submit(_outlines, at),
        ]
        for j in jobs:
            try:
                got.append(j.result())
            except (AgentMapError, IndexError):
                got.append(None)
                whole = False
    seen, sentinel, lines = got
    coarse = fine = None
    if seen and seen[1].mean() > 0.2:
        rgb, valid = seen
        if lines is not None:
            fine = shift(edges(rgb, valid, 0.8), _window(np.where(valid, lines, 0)), FINE, clear=1.25)
        if sentinel:
            k = (np.arange(len(sentinel[0])) * COARSE / FINE + COARSE / 2).astype(int)
            soft = np.stack(
                [gaussian_filter(rgb[..., c].astype(np.float32), COARSE / 2) for c in range(3)], -1
            )
            both = valid[np.ix_(k, k)] & sentinel[1]
            coarse = shift(
                edges(soft[np.ix_(k, k)], both, 2), edges(sentinel[0], both, 2), COARSE, clear=1.15
            )
    return decide(coarse, fine), whole


def decide(coarse, fine) -> dict:
    """Outlines where they agree with Sentinel-2 or stand alone, else Sentinel-2, else nothing."""
    if fine and (not coarse or math.dist(fine, coarse) < 10):
        return {"shift_m": fine, "position_error_m": 3.0 if coarse else 5.0}
    if coarse:
        return {"shift_m": coarse, "position_error_m": 8.0}
    return {}


def _outlines(at: LatLon) -> np.ndarray | None:
    from scipy.ndimage import gaussian_filter

    from .solids import outlines, stamp

    shapes, _ = outlines(at, WIDE / 2, [])
    if len(shapes) < 20:
        return None
    lines = [s.boundary.buffer(0.6) for s in shapes if not s.is_empty]
    return gaussian_filter(stamp(lines, WIDE / 2, FINE)[::-1], 1)


def edges(rgb: np.ndarray, valid: np.ndarray, blur: float) -> np.ndarray:
    from scipy.ndimage import binary_erosion, gaussian_filter

    if not valid.any():
        return np.zeros(valid.shape, np.float32)
    grey = rgb.astype(np.float32).mean(-1)
    grey[~valid] = grey[valid].mean()
    gy, gx = np.gradient(gaussian_filter(grey, blur))
    strength = np.log1p(np.hypot(gx, gy))
    inside = binary_erosion(valid, iterations=6, border_value=1)
    strength[~inside] = strength[inside].mean() if inside.any() else 0
    return _window(strength)


def _window(m: np.ndarray) -> np.ndarray:
    return (m - m.mean()) * np.hanning(m.shape[0])[:, None] * np.hanning(m.shape[1])[None]


def shift(a: np.ndarray, b: np.ndarray, step: float, clear: float) -> tuple[float, float] | None:
    """Metres east and north by which `a` lies off `b`. None unless the best match beats every other by `clear`."""
    size, k = [2 * n for n in a.shape], int(LIMIT / step)
    norm = float(np.sqrt((a**2).sum() * (b**2).sum()))
    if not norm:
        return None
    c = np.fft.irfft2(np.fft.rfft2(a, size) * np.conj(np.fft.rfft2(b, size)), size) / norm
    c = np.roll(c, (k, k), (0, 1))[: 2 * k + 1, : 2 * k + 1]
    i, j = (int(v) for v in np.unravel_index(c.argmax(), c.shape))
    best = float(c[i, j])
    if not (0 < i < 2 * k and 0 < j < 2 * k) or best < 0.1:
        return None
    others = c.copy()
    others[max(i - 6, 0) : i + 7, max(j - 6, 0) : j + 7] = -1
    if best < clear * float(others.max()):
        return None
    part = lambda lo, hi: float((hi - lo) / (2 * (2 * best - hi - lo)))  # noqa: E731
    di, dj = part(c[i - 1, j], c[i + 1, j]), part(c[i, j - 1], c[i, j + 1])
    return round((j + dj - k) * step, 1), round(-(i + di - k) * step, 1)
