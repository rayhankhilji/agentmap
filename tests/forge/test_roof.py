from collections import Counter

import numpy as np
import pytest

pytest.importorskip("shapely")

from agentmap.core import AgentMapError  # noqa: E402
from agentmap.forge.geo import Geo  # noqa: E402
from agentmap.forge.roof import KINDS, roof  # noqa: E402

RECT = [(0, 0), (12, 0), (12, 8), (0, 8)]
ELL = [(0, 0), (14, 0), (14, 7), (6, 7), (6, 15), (0, 15)]
# A Paris block on the Louvre colonnade side with its courtyard, corners from the cadastre, metres.
BLOCK = [(35, 63.5), (67, 52), (109.5, 66), (109.5, 73), (49, 103.7)]
YARD = [(52.5, 70), (69, 64.5), (74, 78), (57.5, 86)]


def open_edges(geo: Geo) -> int:
    """Edges that are not shared by two faces running opposite ways: 0 for a closed body."""
    seen = Counter()
    for p in geo.parts.values():
        for t in np.round(p.v * 1e4).astype(np.int64)[p.f].tolist():
            a, b, c = map(tuple, t)
            seen.update(e for e in ((a, b), (b, c), (c, a)) if e[0] != e[1])
    return sum(abs(n - seen.get((b, a), 0)) for (a, b), n in seen.items())


def volume(geo: Geo) -> float:
    return sum((np.linalg.det(p.v[p.f] - geo.bounds[0]) / 6).sum() for p in geo.parts.values())


@pytest.mark.parametrize("plan", [RECT, ELL], ids=["rect", "ell"])
@pytest.mark.parametrize(
    "kind", [k for k in KINDS if k != "dome"]
)  # a dome stands on its base as a part of its own
def test_roofs_are_closed_bodies_facing_outwards(kind, plan):
    r = roof(plan, kind, closed=True)
    assert open_edges(r) == 0 and volume(r) > 1


@pytest.mark.parametrize("kind", ["flat", "hip", "mansard", "gable", "shed"])
def test_a_block_with_a_courtyard(kind):
    r = roof(BLOCK, kind, holes=[YARD], eaves=18.0, closed=True)
    assert open_edges(r) == 0 and r.bounds[0, 2] == pytest.approx(18)


def test_heights_are_the_ones_asked_for():
    hip = roof(RECT, "hip", eaves=5, ridge=8)
    assert hip.top == pytest.approx(8) and hip.height_at(6, 4) == pytest.approx(8)
    assert hip.height_at(6, 2) == pytest.approx(6.5)  # half way up a slope 4 m deep
    pitched = roof(RECT, "gable", pitch=45)
    assert pitched.top == pytest.approx(4)
    # Volume of a gable: half of width x height x length.
    assert volume(roof(RECT, "gable", pitch=45, closed=True)) == pytest.approx(0.5 * 8 * 4 * 12)


def test_random_blocks_are_solved():
    from shapely import box, union_all
    from shapely.affinity import rotate

    rng = np.random.default_rng(5)
    for _ in range(40):
        parts = [box(x, y, x + w, y + h) for x, y, w, h in np.column_stack(
            [rng.integers(-8, 8, (4, 2)), rng.integers(4, 12, (4, 2))])]  # fmt: skip
        u = union_all(parts)
        u = max(getattr(u, "geoms", [u]), key=lambda g: g.area)
        u = rotate(u, 33)
        holes = [list(i.coords)[:-1] for i in u.interiors]
        assert open_edges(roof(list(u.exterior.coords)[:-1], "hip", holes=holes, closed=True)) == 0


def test_wrong_input_is_explained():
    with pytest.raises(AgentMapError, match="available"):
        roof(RECT, "thatch-o-matic")
    with pytest.raises(AgentMapError, match="no option"):
        roof(RECT, "hip", colour="red")
    with pytest.raises(AgentMapError, match="courtyard"):
        roof(BLOCK, "pyramid", holes=[YARD])
