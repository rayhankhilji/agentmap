"""Compiled inner loops: smoothing a cost volume along scanlines."""

from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(cache=True, fastmath=True)
def _path(cost, out, y0, x0, dy, dx, p1, p2, edge):
    h, w, n = cost.shape
    prev = np.zeros(n, np.float32)
    cur = np.zeros(n, np.float32)
    low = np.float32(0.0)
    y, x = np.int64(y0), np.int64(x0)
    while 0 <= y < h and 0 <= x < w:
        jump = p2 * edge[y, x]
        best = np.float32(1e9)
        for d in range(n):
            m = prev[d]
            if d > 0 and prev[d - 1] + p1 < m:
                m = prev[d - 1] + p1
            if d < n - 1 and prev[d + 1] + p1 < m:
                m = prev[d + 1] + p1
            if low + jump < m:
                m = low + jump
            v = cost[y, x, d] + m - low
            cur[d] = v
            out[y, x, d] += v
            if v < best:
                best = v
        prev, cur = cur, prev
        low = best
        y += dy
        x += dx


@njit(parallel=True, cache=True, fastmath=True)
def _rows(cost, out, p1, p2, edge):
    h, w, _ = cost.shape
    for y in prange(h):
        _path(cost, out, y, 0, 0, 1, p1, p2, edge)
        _path(cost, out, y, w - 1, 0, -1, p1, p2, edge)


@njit(parallel=True, cache=True, fastmath=True)
def _columns(cost, out, p1, p2, edge):
    h, w, _ = cost.shape
    for x in prange(w):
        _path(cost, out, 0, x, 1, 0, p1, p2, edge)
        _path(cost, out, h - 1, x, -1, 0, p1, p2, edge)


def smooth(cost: np.ndarray, edge: np.ndarray, p1: float, p2: float) -> np.ndarray:
    """Semi-global aggregation over four directions. Low `edge` (0..1) makes depth jumps cheap there."""
    out = np.zeros_like(cost)
    _rows(cost, out, np.float32(p1), np.float32(p2), edge)
    _columns(cost, out, np.float32(p1), np.float32(p2), edge)
    return out / 4
