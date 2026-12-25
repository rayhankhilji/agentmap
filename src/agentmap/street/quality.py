"""What can be said about a picture without knowing what it shows. Plain numbers, no verdicts."""

from __future__ import annotations

import numpy as np
from PIL import Image


def measure(image: Image.Image) -> dict[str, float]:
    """All values from 0 to 1 except `brightness`' meaning of 0.5 as mid grey.

    sharpness   how much of the local contrast survives at the finest scale, in the best-textured parts
    brightness  mean luminance
    clipped     share of pixels that are pure black or pure white, sky included
    foliage     share of clearly green pixels: trees in front of what one wants to see
    """
    small = image.convert("RGB")
    if small.width > 1600:
        # Sharpness is a property of the picture as delivered, so crop rather than shrink.
        left, top = (small.width - 1600) // 2, max(0, (small.height - 1600) // 2)
        small = small.crop((left, top, left + 1600, min(small.height, top + 1600)))
    rgb = np.asarray(small, np.float32) / 255
    y = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    r, g, b = np.moveaxis(rgb, -1, 0)
    green = (g > r * 1.04) & (g > b * 1.12) & (g - np.minimum(r, b) > 0.03)
    return {
        "sharpness": round(_sharpness(y), 3),
        "brightness": round(float(y.mean()), 3),
        "clipped": round(float(((y < 0.01) | (y > 0.985)).mean()), 3),
        "foliage": round(float(green.mean()), 3),
    }


def _sharpness(y: np.ndarray) -> float:
    fine = np.abs(4 * y[1:-1, 1:-1] - y[:-2, 1:-1] - y[2:, 1:-1] - y[1:-1, :-2] - y[1:-1, 2:]) / 4
    coarse = y[::4, ::4]
    coarse_edge = np.abs(np.diff(coarse, axis=1))[:-1] + np.abs(np.diff(coarse, axis=0))[:, :-1]
    n = 40  # cells of 40 px
    h, w = fine.shape[0] // n, fine.shape[1] // n
    if h < 2 or w < 2:
        return 0.0
    f = fine[: h * n, : w * n].reshape(h, n, w, n).mean((1, 3))
    m = n // 4
    ch, cw = min(h, coarse_edge.shape[0] // m), min(w, coarse_edge.shape[1] // m)
    c = coarse_edge[: ch * m, : cw * m].reshape(ch, m, cw, m).mean((1, 3))
    f = f[:ch, :cw]
    textured = c > max(0.02, float(np.quantile(c, 0.6)))
    if not textured.any():
        return 0.0
    return float(np.clip(np.median(f[textured] / c[textured]) * 2, 0, 1))
