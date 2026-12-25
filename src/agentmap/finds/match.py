"""Which pictures show the same physical thing, decided by geometry and not by words.

Distinctive points are matched between two pictures and kept only if one camera movement explains them all.
A picture nobody labelled, tied this way to pictures of a known landmark, shows that landmark too. The method
misses a lot (night against day, front against back, blank walls); a match is strong, no match says nothing.
Measured on 40 pictures around the Louvre at 1024 px: 18 ties, all between pictures of the same thing.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SIZE = 1024  # long side at which points are found
ENOUGH = 24  # points that must agree on one camera movement


def available() -> bool:
    try:
        import cv2  # noqa: F401
    except ImportError:
        return False
    return True


def _points(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    import cv2

    from . import quality

    luma = np.ascontiguousarray(np.clip(quality.gray(path, SIZE), 0, 255).astype(np.uint8))
    keys, found = cv2.SIFT_create(nfeatures=3000).detectAndCompute(luma, None)
    if found is None or len(keys) < ENOUGH:
        return None
    found = np.sqrt(found / np.maximum(found.sum(axis=1, keepdims=True), 1e-6))  # RootSIFT
    return np.array([k.pt for k in keys], np.float32), found.astype(np.float32)


def _agreeing(a, b) -> int:
    """How many matched points one camera movement explains."""
    import cv2

    (pa, da), (pb, db) = a, b
    similar = da @ db.T
    best = similar.argmax(axis=1)
    rows = np.arange(len(da))
    top = similar[rows, best]
    similar[rows, best] = -1
    second = similar.max(axis=1)
    # Unit vectors, so squared distance is 2 - 2 * similarity; 0.8 is the usual ratio of distances.
    good = (1 - top) < 0.64 * (1 - second)
    # A repeated ornament sends many points to one; keep one each way.
    _, first = np.unique(best[good], return_index=True)
    left, right = pa[good][first], pb[best[good]][first]
    if len(left) < ENOUGH:
        return 0
    _, inliers = cv2.findFundamentalMat(left, right, cv2.USAC_MAGSAC, 1.5, 0.999, 5000)
    if inliers is None:
        return 0
    kept = inliers.ravel().astype(bool)
    # Points crowded in one spot fit almost any movement; they must spread over some of the picture.
    spread = min(np.ptp(p[kept], axis=0).min() if kept.any() else 0 for p in (left, right))
    return int(kept.sum()) if spread > SIZE * 0.06 else 0


def links(
    paths: Sequence[Path], vectors: np.ndarray | None = None, neighbours: int = 12
) -> dict[tuple[int, int], int]:
    """Pairs of pictures that show the same thing, with the number of agreeing points.

    With content vectors only the `neighbours` most similar pictures of each are compared, otherwise all are.
    """
    n = len(paths)
    if vectors is not None and n > neighbours + 1:
        alike = vectors @ vectors.T
        np.fill_diagonal(alike, -1)
        near = np.argsort(-alike, axis=1)[:, :neighbours]
        pairs = sorted({(min(i, int(j)), max(i, int(j))) for i in range(n) for j in near[i]})
    else:
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    with ThreadPoolExecutor(4) as pool:
        points = list(pool.map(_points, paths))
        counts = pool.map(
            lambda p: _agreeing(points[p[0]], points[p[1]]) if all(points[k] is not None for k in p) else 0,
            pairs,
        )
        return {pair: c for pair, c in zip(pairs, counts, strict=True) if c >= ENOUGH}


def spread_labels(
    count: int, tied: dict[tuple[int, int], int], known: dict[int, Hashable]
) -> dict[int, tuple[Hashable, int]]:
    """Labels for unlabelled pictures from their direct ties: picture -> (label, number of ties).

    One step only and only when the ties agree. Passing labels along chains would let one error travel.
    """
    votes: dict[int, Counter] = {}
    for i, j in tied:
        for a, b in ((i, j), (j, i)):
            if a not in known and b in known:
                votes.setdefault(a, Counter())[known[b]] += 1
    return {i: v.most_common(1)[0] for i, v in votes.items() if len(v) == 1 and i < count}
