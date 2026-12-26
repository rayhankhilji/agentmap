"""Trees in a laser survey: heights for the ones a register knows, and the ones no register has."""

from __future__ import annotations

import numpy as np

from agentmap.core import Evidence

from .model import Quantity, Tree

MIN_HEIGHT = 3.0
# A laser does not see the floor of a narrow lane. The survey's grid spans the gap with flat triangles from roof to roof,
# and eaves stand out from the outline: both look like foliage between the houses. Limits chosen on two old towns against
# the near-infrared photo, then tried on three others: 9 of 10 green trees stay, 9 of 10 of the others go.
FLAT = 0.05  # metres off a plane through nine cells, less than any foliage
SPANNED = 0.25  # share of flat cells from which a crown is a span
BESIDE = 3.0  # metres from a wall within which a tree must also stand clear
CLEAR = 0.7  # share of the ring around its top that lies more than a metre lower


def measure(scene, trees: list[Tree], outlines) -> None:
    """Give known trees a measured height and crown, and append unmapped trees. `scene` is the builder.

    A crown is a blob more than 3 m above the ground and away from buildings whose top is rough. One tall blob is
    split at its local peaks, so a dense avenue yields roughly one tree per peak, not an exact count.
    """
    import shapely
    from scipy.ndimage import distance_transform_edt, gaussian_filter, label, maximum_filter, uniform_filter

    step = scene.step
    z = scene.surface - scene.terrain
    z = np.where(np.isfinite(z), z, 0)
    built = np.zeros(z.shape, bool)
    if outlines:
        import rasterio.features
        from rasterio.transform import Affine

        # Row 0 is the south row here, so the transform has a positive y step.
        t = Affine(step, 0, scene.x0 - step / 2, 0, step, scene.x0 - step / 2)
        grown = [(g, 1) for g in shapely.buffer(outlines, 1.0) if not g.is_empty]
        grown += [(g, 1) for g in scene.bridges()]
        built = rasterio.features.rasterize(grown, z.shape, transform=t, all_touched=True).astype(bool)
    rough = np.sqrt(np.maximum(0, uniform_filter(z**2, 5) - uniform_filter(z, 5) ** 2))
    green = (z > MIN_HEIGHT) & (z < 45) & ~built
    # Vehicles, tents and kiosks have level tops; foliage does not.
    blobs, n = label(green)
    if not n:
        return
    ids = np.arange(1, n + 1)
    from scipy.ndimage import mean, sum_labels

    area = sum_labels(green, blobs, ids) * step**2
    texture = mean(rough, blobs, ids)
    good = np.concatenate([[False], (area >= 4) & (texture > 0.6)])[blobs]

    smooth = gaussian_filter(np.where(good, z, 0), 0.75 / step)
    size = int(round(3.5 / step)) | 1
    peaks = np.argwhere((maximum_filter(smooth, size) == smooth) & good & (smooth > MIN_HEIGHT))
    if not len(peaks):
        return
    # Each crown cell belongs to its nearest peak; the crown diameter is that of a disc of equal area.
    seeds = np.ones(z.shape, bool)
    seeds[tuple(peaks.T)] = False
    near = distance_transform_edt(seeds, return_distances=False, return_indices=True)
    index = np.zeros(z.shape, np.int32)
    index[tuple(peaks.T)] = np.arange(len(peaks))
    owner = index[near[0], near[1]]
    del near, index, seeds, smooth, rough, blobs, built
    tall = z > 0.4 * z[tuple(peaks.T)][owner]
    crown = np.bincount(owner[good & tall], minlength=len(peaks)) * step**2
    px, py = scene.x0 + peaks[:, 1] * step, scene.x0 + peaks[:, 0] * step
    top = np.array([z[max(0, r - 2) : r + 3, max(0, c - 2) : c + 3].max() for r, c in peaks])

    source, error = scene.survey.provenance, scene.survey.error

    def give(tree: Tree, k: int) -> None:
        d = 2 * float(np.sqrt(crown[k] / np.pi))
        tree.height = Quantity(
            id=f"{tree.id}/height",
            what="height",
            value=round(float(top[k]), 2),
            error=round(float(np.hypot(error, 0.5)), 2),  # a pulse rarely hits the very tip
            evidence=Evidence.MEASURED,
            provenance=source,
            method="highest laser surface of the crown above the ground",
        )
        if d >= 1:
            tree.crown_diameter = Quantity(
                id=f"{tree.id}/crown",
                what="crown diameter",
                value=round(d, 1),
                error=round(max(1.0, 0.25 * d), 1),
                evidence=Evidence.MEASURED,
                provenance=source,
                method="disc with the area of the crown in the laser surface",
            )

    taken = np.zeros(len(peaks), bool)
    for tree in trees:
        d = np.hypot(px - tree.position[0], py - tree.position[1])
        d[taken] = np.inf
        k = int(d.argmin())
        if d[k] < 3.5:
            taken[k] = True
            give(tree, k)
    lone = np.flatnonzero(~taken)
    false = _spans(scene, px[lone], py[lone], crown[lone], outlines)
    for k in lone[~false]:
        if not scene._in_box(px[k], py[k]) or crown[k] < 4:
            continue
        # A peak within the crown of a registered tree is a second top of that tree.
        if any(np.hypot(px[k] - t.position[0], py[k] - t.position[1]) < 5 for t in trees if t.species):
            continue
        tree = Tree(
            id=f"laser:{px[k]:.0f}_{py[k]:.0f}",
            position=scene._drape([(px[k], py[k])])[0],
            provenance=source,
        )
        give(tree, k)
        trees.append(tree)


def _spans(scene, px, py, crown, outlines) -> np.ndarray:
    """Which of these crowns are a survey's guess across a lane, or the edge of a roof."""
    import shapely
    from scipy.ndimage import uniform_filter

    step, wall = scene.step, np.full(len(px), np.inf)
    if outlines and len(px):
        tree = shapely.STRtree(outlines)
        (who, _), far = tree.query_nearest(shapely.points(px, py), return_distance=True, all_matches=False)
        wall[who] = far
    n = int(np.ceil(4.5 / step))
    dy, dx = np.mgrid[-n : n + 1, -n : n + 1]
    away = np.hypot(dx, dy) * step
    out = np.zeros(len(px), bool)
    padded = np.pad(scene.surface, 2 * n, constant_values=np.nan)
    for i, (x, y) in enumerate(zip(px, py, strict=True)):
        r, c = (int(round((v - scene.x0) / step)) + 2 * n for v in (y, x))
        z = padded[r - 2 * n : r + 2 * n + 1, c - 2 * n : c + 2 * n + 1].astype(float)
        if z.shape != (4 * n + 1, 4 * n + 1):
            continue
        z = np.where(np.isfinite(z), z, np.nanmin(z)) - z[2 * n, 2 * n]
        # Distance of each cell and its neighbours from the plane through the nine of them.
        v, u = np.mgrid[: len(z), : len(z)].astype(float)
        mean = uniform_filter(z, 3)
        a, b = ((uniform_filter(z * w, 3) - mean * w) * 1.5 for w in (u, v))
        off = np.sqrt(np.maximum(0, uniform_filter(z * z, 3) - mean**2 - (a * a + b * b) / 1.5))
        # The top may lie a little beside the peak of the smoothed surface.
        near = np.where(away <= 1.5, z[n : 3 * n + 1, n : 3 * n + 1], -np.inf)
        tr, tc = np.unravel_index(near.argmax(), near.shape)
        around = z[tr : tr + 2 * n + 1, tc : tc + 2 * n + 1]
        ring = around[(away > 1.75) & (away <= 2.75)]
        crowned = away <= np.clip(np.sqrt(crown[i] / np.pi), 1, 3)
        flat = (off[n : 3 * n + 1, n : 3 * n + 1][crowned] < FLAT).mean()
        out[i] = flat > SPANNED or (wall[i] < BESIDE and (ring < near.max() - 1).mean() < CLEAR)
    return out
