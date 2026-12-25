"""Textured triangles through a camera, compiled."""

from __future__ import annotations

import numpy as np
from numba import njit, prange

BANDS = 16


@njit(cache=True, parallel=True, fastmath=True)
def draw(px, py, depth, faces, uv, image, plain, near, buffer, rgb):
    """Put one part into `buffer` (depth, infinity where empty) and `rgb` [h, w, 3].

    Corners come as pixel columns, rows and depths in metres. An empty `image` means the plain colour.
    """
    h, w = buffer.shape
    ih, iw = image.shape[0], image.shape[1]
    for band in prange(BANDS):
        top, bottom = band * h // BANDS, (band + 1) * h // BANDS
        for k in range(faces.shape[0]):
            a, b, c = faces[k, 0], faces[k, 1], faces[k, 2]
            if depth[a] < near or depth[b] < near or depth[c] < near:
                continue
            y0, y1 = min(py[a], py[b], py[c]), max(py[a], py[b], py[c])
            if y1 < top or y0 >= bottom:
                continue
            x0, x1 = min(px[a], px[b], px[c]), max(px[a], px[b], px[c])
            if x1 < 0 or x0 >= w:
                continue
            area = (px[b] - px[a]) * (py[c] - py[a]) - (px[c] - px[a]) * (py[b] - py[a])
            if abs(area) < 1e-9:
                continue
            ra, rb, rc = 1 / depth[a], 1 / depth[b], 1 / depth[c]
            for i in range(max(int(np.ceil(y0 - 0.5)), top), min(int(np.floor(y1 - 0.5)) + 1, bottom)):
                y = i + 0.5
                for j in range(max(int(np.ceil(x0 - 0.5)), 0), min(int(np.floor(x1 - 0.5)) + 1, w)):
                    x = j + 0.5
                    p = ((px[b] - x) * (py[c] - y) - (px[c] - x) * (py[b] - y)) / area
                    q = ((px[c] - x) * (py[a] - y) - (px[a] - x) * (py[c] - y)) / area
                    r = 1 - p - q
                    if p < -1e-6 or q < -1e-6 or r < -1e-6:
                        continue
                    d = 1 / (p * ra + q * rb + r * rc)
                    if d >= buffer[i, j]:
                        continue
                    buffer[i, j] = d
                    if ih == 0:
                        for ch in range(3):
                            rgb[i, j, ch] = plain[ch]
                        continue
                    u = (p * ra * uv[a, 0] + q * rb * uv[b, 0] + r * rc * uv[c, 0]) * d
                    v = (p * ra * uv[a, 1] + q * rb * uv[b, 1] + r * rc * uv[c, 1]) * d
                    s = min(max((u - np.floor(u) if u < 0 or u > 1 else u) * iw - 0.5, 0.0), iw - 1.001)
                    t = min(max((v - np.floor(v) if v < 0 or v > 1 else v) * ih - 0.5, 0.0), ih - 1.001)
                    s, t = max(s, 0.0), max(t, 0.0)
                    m, n = int(t), int(s)
                    m1, n1 = min(m + 1, ih - 1), min(n + 1, iw - 1)
                    e, f = t - m, s - n
                    for ch in range(3):
                        rgb[i, j, ch] = (image[m, n, ch] * (1 - f) + image[m, n1, ch] * f) * (1 - e) + (
                            image[m1, n, ch] * (1 - f) + image[m1, n1, ch] * f
                        ) * e
