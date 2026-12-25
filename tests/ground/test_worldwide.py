import numpy as np
import shapely

from agentmap.core import License, Provenance
from agentmap.ground import worldwide
from agentmap.ground.sources import openheights


def test_ranges_are_in_order_and_grow_with_the_blocks_around():
    q = worldwide.quantiles([200, 200, 200, 2000], [4, 15, np.nan, 15], [5, 40, np.nan, 40])
    assert (np.diff(q, axis=1) > 0).all()
    villas, towers, empty, large = q
    assert empty[2] < villas[2] < towers[2] < large[2]
    # A district of blocks holds shops as well as towers, and the range says so.
    assert towers[0] < 5 and towers[4] > 50


def test_each_building_takes_its_cell_and_credits_both_maps(monkeypatch):
    def cells(where, names):
        made = Provenance(source=names[0], license=License(id="CC-BY-4.0", attribution=names[0]))
        low, high = shapely.box(0, 0, 0.001, 0.001), shapely.box(0.001, 0, 0.002, 0.001)
        return [
            openheights.HeightRecord(g, h, None, "mean", 2023, made, False) for g, h in ((low, 4), (high, 40))
        ]

    monkeypatch.setattr(openheights, "height_claims", cells)
    a, b = worldwide.claims(["a", "b"], [0.0005, 0.0005], [0.0005, 0.0015], [300, 300])
    assert a.value < b.value and a.evidence == "assumed" and a.range95[0] < a.value < a.range95[1]
    assert {"tempo", "wsf3d"} <= set(
        str(b.provenance.parents + [b.provenance.license.attribution])
        .replace("'", " ")
        .replace(";", " ")
        .replace(",", " ")
        .split()
    )


def test_without_either_map_there_is_no_range(monkeypatch):
    monkeypatch.setattr(openheights, "height_claims", lambda where, names: [])
    assert worldwide.claims(["a"], [0.0], [0.0], [300]) == []
