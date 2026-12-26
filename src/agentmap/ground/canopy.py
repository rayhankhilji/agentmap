"""Trees in a laser survey: heights for the ones a register knows, and the ones no register has."""

from __future__ import annotations

import numpy as np

from agentmap.core import Evidence

from .model import Quantity, Tree

MIN_HEIGHT = 3.0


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
    for k in np.flatnonzero(~taken):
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
