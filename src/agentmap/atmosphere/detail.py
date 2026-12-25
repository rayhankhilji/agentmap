"""Bringing coarse maps to a photo's full resolution without crossing its edges, and cutting out the sky."""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit, prange

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def to_linear(srgb: np.ndarray) -> np.ndarray:
    """8-bit or 0..1 sRGB to linear light, float32."""
    if srgb.dtype == np.uint8:
        v = np.arange(256, dtype=np.float32) / 255
        return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).astype(np.float32)[srgb]
    v = np.clip(srgb, 0, 1).astype(np.float32)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).astype(np.float32)


def to_srgb(linear: np.ndarray) -> np.ndarray:
    v = np.clip(linear, 0, 1)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(v, 1 / 2.4) - 0.055).astype(np.float32)


@njit(cache=True, parallel=True, fastmath=True)
def _joint(low, guide_low, guide, sigma, reach, choose):
    h, w, g = guide.shape
    lh, lw, c = low.shape
    out = np.zeros((h, w, c), np.float32)
    sy, sx = lh / h, lw / w
    for y in prange(h):
        total = np.zeros(c)
        for x in range(w):
            fy, fx = (y + 0.5) * sy - 0.5, (x + 0.5) * sx - 0.5
            y0, x0 = int(round(fy)), int(round(fx))
            total[:] = 0
            weight = 0.0
            best = -1.0
            for j in range(max(y0 - reach, 0), min(y0 + reach + 1, lh)):
                for i in range(max(x0 - reach, 0), min(x0 + reach + 1, lw)):
                    e = ((j - fy) ** 2 + (i - fx) ** 2) / (0.6 * reach + 0.3) ** 2
                    for k in range(g):
                        e += ((guide_low[j, i, k] - guide[y, x, k]) / sigma[k]) ** 2
                    q = math.exp(-0.5 * min(e, 60.0))
                    if choose:
                        if q > best:
                            best = q
                            for k in range(c):
                                out[y, x, k] = low[j, i, k]
                    else:
                        weight += q
                        for k in range(c):
                            total[k] += q * low[j, i, k]
            if not choose:
                for k in range(c):
                    out[y, x, k] = total[k] / weight
    return out


def upsample(low, guide_low, guide, sigma, *, reach: int = 2, choose: bool = False) -> np.ndarray:
    """Joint bilateral upsampling: neighbours count by how alike `guide` is there. `choose` takes the best one
    instead of averaging, for maps such as distance whose in-between values are meaningless."""

    def stack(a):
        a = np.asarray(a, np.float32)
        return a[..., None] if a.ndim == 2 else a

    out = _joint(
        stack(low), stack(guide_low), stack(guide), np.asarray(sigma, np.float32).ravel(), reach, choose
    )
    return out[..., 0] if np.ndim(low) == 2 else out


def shrink(image: np.ndarray, width: int, height: int, how: int = cv2.INTER_AREA) -> np.ndarray:
    return cv2.resize(image, (width, height), interpolation=how)


def _spread(value: np.ndarray, known: np.ndarray, sigma: float) -> np.ndarray:
    """A smooth continuation of `value` away from where it is `known`."""
    h, w = known.shape
    k = max(1, int(sigma / 4))
    size = (max(1, w // k), max(1, h // k))
    a = cv2.resize(value * known[..., None], size, interpolation=cv2.INTER_AREA)
    b = cv2.resize(known, size, interpolation=cv2.INTER_AREA)
    top, bottom = np.zeros_like(a), np.zeros_like(b)
    s = sigma / k
    for f, q in ((1, 1.0), (3, 1e-2), (9, 1e-4), (27, 1e-6)):
        top += q * cv2.GaussianBlur(a, (0, 0), s * f)
        bottom += q * cv2.GaussianBlur(b, (0, 0), s * f)
    return cv2.resize(top / np.maximum(bottom, 1e-12)[..., None], (w, h), interpolation=cv2.INTER_LINEAR)


def cut_sky(photo: np.ndarray, sky: np.ndarray, unsure: np.ndarray, band: int):
    """Separate sky and place along roofs, branches and scaffolding.

    `photo` linear; `sky` rough mask; `unsure` places to look closer besides a `band` of pixels around its
    edge. Returns (share of sky per pixel 0..1, the place's own colour without sky shining through).
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1))
    inner = cv2.erode(sky.astype(np.uint8), kernel) > 0
    outer = cv2.dilate(sky.astype(np.uint8), kernel) > 0
    closer = (outer & ~inner) | unsure
    luma = photo @ LUMA
    # Gaps between poles and leaves are as bright as the sky next to them, whatever the rough mask says.
    reach = 12 * band
    beside = cv2.boxFilter(sky.astype(np.float32), -1, (2 * reach + 1, 2 * reach + 1)) > 0.02
    closer |= beside & ~sky & (luma > 0.7 * np.median(luma[sky] if sky.any() else 1.0))
    solid = ~outer & ~closer
    backdrop = _spread(photo, inner.astype(np.float32), band * 1.0)
    # What stands in front is judged by its darker parts: near a bright sky, bright pixels are mixtures.
    dark = solid | (closer & (luma < 0.35 * (backdrop @ LUMA)))
    front = _spread(photo, dark.astype(np.float32), band * 0.5)
    axis = backdrop - front
    share = ((photo - front) * axis).sum(-1) / np.maximum((axis * axis).sum(-1), 1e-6)
    share = np.clip((share - 0.06) / 0.86, 0, 1)
    alpha = np.where(inner, 1.0, np.where(closer, share, 0.0)).astype(np.float32)
    own = (photo - alpha[..., None] * backdrop) / np.maximum(1 - alpha, 0.05)[..., None]
    own = np.clip(own, 0.3 * front, np.maximum(1.5 * front, photo * (alpha < 0.02)[..., None]))
    own = np.where((alpha > 0)[..., None], own, photo)
    return alpha, own.astype(np.float32)
