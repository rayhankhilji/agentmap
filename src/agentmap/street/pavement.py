"""Where the walls of straightened fronts meet the pavement: the camera height is assumed and can be a metre off."""

from __future__ import annotations

import numpy as np


def feet(photos: dict[int, tuple[np.ndarray, float]]) -> dict[int, tuple[float, bool]]:
    """Metres from the lower edge of each picture up to where its wall meets the pavement, and whether that is seen.

    The line is sought as an edge that runs across much of the picture. One drive has one camera height, so all
    pictures together say about where, which keeps parked cars and window sills from being taken for it.
    """
    try:
        import cv2
    except ImportError:
        return {}

    rows = 150  # of 2 cm
    curves = {}
    for n, (photo, scale) in photos.items():
        low = cv2.cvtColor(photo[-round(3 / scale) :], cv2.COLOR_RGB2LAB).astype(np.float32)
        low = cv2.resize(
            low, (max(20, round(low.shape[1] * scale / 0.02)), rows), interpolation=cv2.INTER_AREA
        )
        low = cv2.GaussianBlur(low, (0, 0), 1.0)
        step = np.roll(low, -2, 0) - np.roll(low, 2, 0)
        step[:3] = step[-3:] = 0
        k = low.shape[1] // 20
        cells = step[:, : k * 20].reshape(rows, k, 20, 3)
        edge = np.linalg.norm(cells.mean(2), axis=2) / (np.abs(cells[..., 0]).mean(2) + 2)
        curve = cv2.dilate(edge, np.ones((3, 1))).mean(1)[::-1]
        curves[n] = curve / max(curve[25:140].mean(), 1e-6)
    if not curves:
        return {}
    h = np.arange(rows) * 0.02
    common = cv2.GaussianBlur(np.mean(list(curves.values()), axis=0)[None], (0, 0), 4)[0]
    common[(h < 0.6) | (h > 2.7)] = 0
    usual = h[common.argmax()]
    near = np.exp(-(((h - usual) / 0.2) ** 2) / 2)
    out = {}
    for n, c in curves.items():
        k = int((c * near).argmax())
        out[n] = (float(h[k]), True) if c[k] > 1.1 else (float(usual), False)
    return out
