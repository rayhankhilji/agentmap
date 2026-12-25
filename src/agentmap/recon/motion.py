"""Where the cameras stood, from how pairs of pictures relate plus rough recorded positions.

Two small robust averaging problems replace the slow part of structure from motion: rotations from relative
rotations, then positions from relative directions with GPS fixing scale, place and north. Bundle adjustment
only has to polish the result.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Pair:
    """x_b = rotation @ x_a + translation, with only the direction of `translation` meaningful."""

    a: int
    b: int
    rotation: np.ndarray
    translation: np.ndarray
    inliers: int
    angle: float  # median triangulation angle in degrees; near zero the direction is noise


def groups(n: int, pairs: list[Pair]) -> list[np.ndarray]:
    """Connected sets of pictures, largest first."""
    a, b = np.array([(p.a, p.b) for p in pairs]).reshape(-1, 2).T
    k, label = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)
    return sorted((np.flatnonzero(label == i) for i in range(k)), key=len, reverse=True)


def _supported(pairs: list[Pair], limit: float = 3.0) -> np.ndarray:
    """How many triangles of pictures confirm each relative rotation. A wrong pair closes no triangle."""
    known: dict[int, dict[int, np.ndarray]] = {}
    for p in pairs:
        known.setdefault(p.a, {})[p.b] = p.rotation
        known.setdefault(p.b, {})[p.a] = p.rotation.T
    bound = 1 + 2 * np.cos(np.radians(limit))
    return np.array(
        [
            sum(
                np.sum((known[c][p.b] @ known[p.a][c]) * p.rotation) > bound
                for c in known[p.a]
                if c in known[p.b]
            )
            for p in pairs
        ]
    )


def average_rotations(n: int, pairs: list[Pair], rounds: int = 30) -> np.ndarray:
    """Camera-from-world rotations (n, 3, 3) agreeing best with the pairs, first camera as the reference."""
    a = np.array([p.a for p in pairs])
    b = np.array([p.b for p in pairs])
    rel = np.stack([p.rotation for p in pairs])
    weight = np.sqrt([p.inliers for p in pairs])
    trust = weight * (0.01 + _supported(pairs))
    tree = minimum_spanning_tree(coo_matrix((1 / trust, (a, b)), shape=(n, n))).tocoo()
    known = {(int(p.a), int(p.b)): p.rotation for p in pairs}
    near: dict[int, list[tuple[int, np.ndarray]]] = {}
    for i, j in zip(tree.row, tree.col, strict=True):
        r = known[(int(i), int(j))]
        near.setdefault(int(i), []).append((int(j), r))
        near.setdefault(int(j), []).append((int(i), r.T))
    out = np.tile(np.eye(3), (n, 1, 1))
    todo, done = [0], {0}
    while todo:
        i = todo.pop()
        for j, r in near.get(i, []):
            if j not in done:
                out[j] = r @ out[i]
                done.add(j)
                todo.append(j)
    m = len(pairs)
    row = np.arange(m)
    for turn in range(rounds):
        # Error of each pair seen from the world, so that one update per camera explains it linearly.
        err = Rotation.from_matrix(np.swapaxes(out[b], 1, 2) @ rel @ out[a]).as_rotvec()
        size = np.linalg.norm(err, axis=1)
        w = weight / (1 + (size / np.radians(max(0.5, 20 * 0.6**turn))) ** 2)
        lhs = coo_matrix((np.r_[-w, w], (np.r_[row, row], np.r_[a, b])), shape=(m, n)).tocsr()[:, 1:]
        step = np.zeros((n, 3))
        normal = lhs.T @ lhs
        for k in range(3):
            step[1:, k] = spsolve(normal.tocsc(), lhs.T @ (w * err[:, k]))
        out = out @ Rotation.from_rotvec(step).as_matrix()
        if turn > 8 and np.abs(step).max() < 1e-7:
            break
    return out


def orient_to_world(rotations: np.ndarray, pairs: list[Pair], positions: np.ndarray, min_move: float = 1.0):
    """Turn averaged rotations so that directions between cameras match recorded positions."""
    ours, theirs = [], []
    for p in pairs:
        move = positions[p.b] - positions[p.a]
        if np.linalg.norm(move) > min_move and p.angle > 0.5:
            ours.append(-rotations[p.b].T @ p.translation / np.linalg.norm(p.translation))
            theirs.append(move / np.linalg.norm(move))
    if len(ours) < 2:
        raise ValueError("recorded positions are too close together to give a direction")
    ours, theirs = np.array(ours), np.array(theirs)
    w = np.ones(len(ours))
    for _ in range(20):
        u, _, vt = np.linalg.svd((theirs * w[:, None]).T @ ours)
        q = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
        w = 1 / np.maximum(np.linalg.norm(ours @ q.T - theirs, axis=1), 0.02)
    return rotations @ q.T


def step_sigma(length: np.ndarray) -> np.ndarray:
    """Error of the recorded step between two fixes of one drive. Slow GPS errors cancel in it."""
    return 0.15 + 0.02 * length


def place(
    rotations: np.ndarray,
    pairs: list[Pair],
    positions: np.ndarray,
    sigma: np.ndarray,
    drive: np.ndarray,
    rounds: int = 25,
    angle_sigma: float = 0.004,
) -> np.ndarray:
    """Camera centres that respect the directions between pictures and stay near the recorded positions.

    `sigma` is the recorded position's error in metres per camera; infinity where nothing was recorded.
    `drive` labels recordings made in one go: within one, recorded steps are trusted more than places.
    """
    n = len(positions)
    good = [p for p in pairs if p.angle > 0.3]
    a, b = np.array([p.a for p in good]), np.array([p.b for p in good])
    d = np.stack([-rotations[p.b].T @ p.translation / np.linalg.norm(p.translation) for p in good])
    across = np.eye(3) - d[:, :, None] * d[:, None, :]
    prior = np.where(np.isfinite(sigma), 1 / np.maximum(sigma, 1e-3) ** 2, 1e-8)
    base = np.nan_to_num(positions, nan=0.0)
    out = base.copy()
    keep = np.ones(n)
    step = base[b] - base[a]
    together = (drive[a] == drive[b]) & np.isfinite(sigma[a]) & np.isfinite(sigma[b])
    trust = np.where(together, 1 / step_sigma(np.linalg.norm(step, axis=1)) ** 2, 0)
    for _ in range(rounds):
        gap = out[b] - out[a]
        length = np.maximum(np.linalg.norm(gap, axis=1), 0.3)
        miss = np.linalg.norm(np.einsum("nij,nj->ni", across, gap), axis=1) / (length * angle_sigma)
        w = 1 / (length * angle_sigma) ** 2 / (1 + (miss / 2) ** 2)
        # A direction says nothing about length, nor about which of two cameras is ahead; recorded steps do.
        off = np.linalg.norm(gap - step, axis=1) * np.sqrt(trust)
        ours = trust / (1 + (off / 3) ** 2)
        block = w[:, None, None] * across + ours[:, None, None] * np.eye(3)
        pull = np.zeros((n, 3))
        np.add.at(pull, b, ours[:, None] * step)
        np.add.at(pull, a, -ours[:, None] * step)
        ii, jj, vv = [], [], []
        for r in range(3):
            for c in range(3):
                v = block[:, r, c]
                for s, t, sign in ((a, a, 1), (b, b, 1), (a, b, -1), (b, a, -1)):
                    ii.append(3 * s + r)
                    jj.append(3 * t + c)
                    vv.append(sign * v)
            ii.append(3 * np.arange(n) + r)
            jj.append(3 * np.arange(n) + r)
            vv.append(prior * keep)
        lhs = coo_matrix((np.concatenate(vv), (np.concatenate(ii), np.concatenate(jj))), shape=(3 * n, 3 * n))
        new = spsolve(lhs.tocsc(), ((prior * keep)[:, None] * base + pull).ravel()).reshape(n, 3)
        off = np.linalg.norm(new - base, axis=1) / np.where(np.isfinite(sigma), sigma, np.inf)
        keep = 1 / (1 + (off / 2) ** 2)
        moved = np.abs(new - out).max()
        out = new
        if moved < 1e-4:
            break
    return out


def similarity(source: np.ndarray, target: np.ndarray, floor: float = 0.05):
    """Robust scale, rotation and shift taking `source` points onto `target`."""
    w = np.ones(len(source))
    for _ in range(30):
        w = w / w.sum()
        ms, mt = w @ source, w @ target
        u, d, vt = np.linalg.svd(((target - mt) * w[:, None]).T @ (source - ms))
        flip = np.array([1, 1, np.sign(np.linalg.det(u @ vt))])
        r = (u * flip) @ vt
        s = (d * flip).sum() / (w @ ((source - ms) ** 2).sum(1))
        t = mt - s * r @ ms
        w = 1 / np.maximum(np.linalg.norm(s * source @ r.T + t - target, axis=1), floor)
    return s, r, t


def without_drift(
    positions: np.ndarray, solved: np.ndarray, drive: np.ndarray, sigma: np.ndarray
) -> np.ndarray:
    """Recorded positions without each drive's own constant offset, keeping the common place."""
    out = positions.copy()
    shift, weight = {}, {}
    for name in np.unique(drive):
        own = (drive == name) & np.isfinite(sigma)
        if own.any():
            shift[name] = np.median(solved[own] - positions[own], axis=0)
            weight[name] = 1 / np.median(sigma[own]) ** 2
    total = sum(weight.values())
    common = sum(weight[k] * shift[k] for k in shift) / total
    for name, s in shift.items():
        out[drive == name] += s - common
    return out
