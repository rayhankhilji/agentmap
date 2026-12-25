"""Which pictures really show a facade, and which show the bus or the hedge in front of it.

No recognition of buses or hedges is involved. Every picture is drawn square on to the same wall at low
resolution. Pictures that see the wall then look alike, whatever their side, distance and date; a hedge or a
bus is seen in a different place from every camera, so those pictures agree with nothing, or only with the
few next to them. Agreement is passed on from neighbour to neighbour, since a relief seen from the far left
and the far right has little in common directly.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numpy.fft import irfft2, rfft2
from PIL import Image

from . import optics, shots
from .net import Net

PATCH, SHIFT = 32, 14  # pixels; the shift absorbs position and heading errors
ALIKE = 0.4  # correlation of a patch that counts as the same thing
SHARE = 0.25  # of the patches have to be alike for two pictures to agree


def thumbnails(net: Net, walls: list[shots.Shot]) -> np.ndarray:
    """Every shot's wall, all of the same size, from the medium-sized source files; (n, h, w) of log light."""

    def draw(shot: shots.Shot) -> np.ndarray:
        wall = shot.wall
        w, h = round(wall.width_m / wall.px_m), round(wall.height_m / wall.px_m)
        with Image.open(shots.source_file(net, shot.source, 2048)) as im:
            image = im.convert("RGB")
        along, up = np.array([*wall.along, 0.0]), np.array([0.0, 0.0, 1.0])
        rays = optics.plane_rays(np.zeros(3), np.array(wall.corner), along, up, w, h, wall.px_m)
        away = abs(wall.corner[0] * wall.along[1] - wall.corner[1] * wall.along[0])
        fine = max(away * math.radians(1) / wall.px_m, 2.0)
        return np.asarray(optics.reproject(image, shot.source.camera, rays, fine).convert("L"), np.float32)

    with ThreadPoolExecutor(4) as pool:
        return np.log(np.stack(list(pool.map(draw, walls))) + 8)


def alike(light: np.ndarray) -> np.ndarray:
    """For every pair of pictures, the share of patches that show the same thing; (n, n)."""
    n, h, w = light.shape
    gx = np.diff(light, axis=2, prepend=light[:, :, :1])
    gy = np.diff(light, axis=1, prepend=light[:, :1])
    size = PATCH + 2 * SHIFT
    around = ((0, 0), (SHIFT, SHIFT), (SHIFT, SHIFT))
    wide = [np.pad(g, around) for g in (gx, gy)]
    box = np.zeros((size, size), np.float32)
    box[:PATCH, :PATCH] = 1
    box = np.conj(rfft2(box))
    reach = slice(0, 2 * SHIFT + 1)
    votes = np.zeros((n, n))
    rows, cols = _starts(h), _starts(w)
    for y in rows:
        for x in cols:
            small = [g[:, y : y + PATCH, x : x + PATCH] for g in (gx, gy)]
            large = [g[:, y : y + size, x : x + size] for g in wide]
            fs, fl = [rfft2(g, (size, size)) for g in small], [rfft2(g) for g in large]
            own = sum((g**2).sum((1, 2)) for g in small)
            there = irfft2(rfft2(sum(g**2 for g in large)) * box, (size, size))[:, reach, reach]
            match = np.zeros((n, n))
            for i in range(n):
                hit = irfft2(sum(b * np.conj(a[i]) for a, b in zip(fs, fl, strict=True)), (size, size))
                norm = np.sqrt(np.maximum(own[i], 1e-3) * np.maximum(there, 1e-3))
                match[i] = (hit[:, reach, reach] / norm).max((1, 2))
            votes += np.minimum(match, match.T) > ALIKE
    share = votes / (len(rows) * len(cols))
    np.fill_diagonal(share, 0)
    return share


def _starts(length: int) -> list[int]:
    if length < PATCH + 2:
        return []
    count = max(1, round((length - PATCH) / 28) + 1)
    return sorted({int(v) for v in np.linspace(0, length - PATCH, count)})


def confirmed(share: np.ndarray, distance: np.ndarray) -> np.ndarray | None:
    """Which pictures belong to the group that shows the wall; None if no group stands out.

    Several groups can exist, such as neighbouring pictures of one parked bus. The one with the nearest
    cameras wins, because little fits between a wall and a camera close to it.
    """
    n = len(share)
    group = np.full(n, -1)
    for i in range(n):
        if group[i] < 0:
            stack, group[i] = [i], i
            while stack:
                for j in np.flatnonzero((share[stack.pop()] >= SHARE) & (group < 0)):
                    group[j] = i
                    stack.append(int(j))
    weight = {g: (1 / np.maximum(distance[group == g], 3)).sum() for g in set(group.tolist())}
    best = max(weight, key=weight.get)
    return group == best if (group == best).sum() >= 3 else None
