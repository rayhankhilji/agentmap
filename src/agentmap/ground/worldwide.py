"""A range of heights for any building on Earth, from its ground area and two satellite maps of its surroundings.

The maps hold one mean height per cell of 80 m (TEMPO, end of 2023) and 90 m (WSF3D, 2012). They tell a district of
towers from one of villas but not a tower from the shop beside it, so the answer is a range and never more than
`assumed`. The logarithm of each quantile is linear in the logarithms of area and cell means.

Fitted on 36,954 buildings with surveyed heights: airborne laser in France, the United States and New Zealand, the
national model of Japan, and Sao Paulo, Rio and Manhattan, whose cities put all their heights into OpenStreetMap.
Every country counts the same. Predicted for countries left out of the fit, the plain ranges held 85 % (Brazil) to
97 % of the heights, not 95 %; `STRETCH` widens them until the worst country has 94 %. With it, 97 % of 1,870
buildings that a satellite laser crossed in the United Arab Emirates, on which nothing was fitted, lie inside.
"""

from __future__ import annotations

import numpy as np

from agentmap.core import Evidence, Provenance

from .grid import Bounds
from .licenses import merged
from .model import Quantity
from .sources.openheights import TEMPO_LICENSE, WSF3D_LICENSE

# Quantile by row: 2.5, 16, 50, 84, 97.5 %. Columns: 1, ln(area / 245 m2), ln(TEMPO), ln(WSF3D).
FIT = np.array(
    [
        [1.089, 0.233, 0.093, 0.054],
        [1.217, 0.287, 0.208, 0.140],
        [1.565, 0.314, 0.268, 0.214],
        [1.822, 0.262, 0.334, 0.270],
        [2.219, 0.232, 0.456, 0.232],
    ]
)
STRETCH = 1.35
PARENTS = [
    Provenance(source="tempo", license=TEMPO_LICENSE),
    Provenance(source="wsf3d", license=WSF3D_LICENSE),
]


def quantiles(area, tempo, wsf3d) -> np.ndarray:
    """[buildings, 5] heights in metres. A cell without a value counts as 2 m, which is what empty land has."""
    area, tempo, wsf3d = (np.asarray(v, float) for v in (area, tempo, wsf3d))
    cells = [np.log(np.clip(np.nan_to_num(v, nan=2.0), 2, 150)) for v in (tempo, wsf3d)]
    x = np.column_stack([np.ones(len(area)), np.log(np.clip(area, 20, 5000)) - 5.5, *cells])
    q = np.sort(x @ FIT.T, axis=1)
    middle = q[:, [2]]
    return np.exp(middle + STRETCH * (q - middle))


def claims(ids, lat, lon, area) -> list[Quantity]:
    """An assumed height with its 95 % range for each building. Raises when neither map can be read."""
    import shapely

    from .sources import openheights

    pad = 0.001
    where = Bounds(min(lat) - pad, min(lon) - pad, max(lat) + pad, max(lon) + pad)
    points = shapely.points(lon, lat)
    cells, parents = [], []
    for name in ("tempo", "wsf3d"):
        records = openheights.height_claims(where, (name,))
        value = np.full(len(ids), np.nan)
        if records:
            shapes = np.array([r.footprint for r in records], dtype=object)
            i, j = shapely.STRtree(shapes).query(points, predicate="intersects")
            value[i] = np.array([r.height for r in records])[j]
            parents.append(records[0].provenance)
        cells.append(value)
    out = []
    source = merged(parents, "worldwide") if parents else None
    for id, (low, q16, middle, q84, high) in zip(ids, quantiles(area, *cells), strict=True):
        if source is None:
            break
        out.append(
            Quantity(
                id=f"{id}/height/worldwide",
                what="height",
                value=round(float(middle), 1),
                error=round(max(1.5, float(q84 - q16) / 2), 1),
                range95=(round(float(low), 1), round(float(high), 1)),
                evidence=Evidence.ASSUMED,
                provenance=source,
                method="nobody measured it: what buildings of this ground area have where satellites see blocks this tall",
            )
        )
    return out
