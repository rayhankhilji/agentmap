import pytest

from agentmap.core import Evidence, License, Provenance
from agentmap.ground.build import _number
from agentmap.ground.heights import Rule, from_floors, weigh
from agentmap.ground.licenses import ETALAB_IGN, ODBL_OSM, merged
from agentmap.ground.model import Quantity


def claim(tag, value, error, evidence=Evidence.OBSERVED, licence=ODBL_OSM):
    p = Provenance(source=tag, license=licence)
    return Quantity(
        id=f"b/height/{tag}", what="height", value=value, error=error, evidence=evidence, provenance=p
    )


def test_a_sharp_measurement_stands_alone_and_keeps_its_licence():
    laser = claim("laser", 20, 0.2, Evidence.MEASURED, ETALAB_IGN)
    best, conflicts = weigh("b", [claim("tag", 21, 2), laser])
    assert (best.value, best.error, best.provenance.license.id) == (20, 0.2, "etalab-2.0")
    assert not best.provenance.license.share_alike and not conflicts


def test_agreeing_claims_are_averaged_and_get_sharper():
    best, conflicts = weigh("b", [claim("a", 10, 1), claim("b", 11, 1)])
    assert best.value == pytest.approx(10.5) and best.error == pytest.approx(0.71, abs=0.01)
    assert not conflicts and best.provenance.license.share_alike


def test_disagreement_is_shown_and_widens_the_error():
    best, conflicts = weigh("b", [claim("a", 10, 1), claim("b", 30, 1)])
    assert len(conflicts) == 1 and conflicts[0].spread == 20
    assert best.error == pytest.approx(10)


def test_a_rule_does_not_outvote_a_measurement():
    laser = claim("laser", 36, 3, Evidence.MEASURED)
    best, conflicts = weigh("b", [laser, claim("floors", 11, 2, Evidence.DERIVED)])
    assert best.value == 36 and best.error == 3 and len(conflicts) == 1


def test_nothing_known():
    assert weigh("b", []) == (None, [])


def test_merged_licence_is_as_strict_as_its_strictest_parent():
    nc = License(id="CC-BY-NC-4.0", commercial=False, derivatives=True)
    p = merged([Provenance(source="a", license=ODBL_OSM), Provenance(source="b", license=nc)], "x")
    assert p.license.share_alike and p.license.commercial is False and p.parents == ["a", "b"]


@pytest.mark.parametrize(
    "text,value",
    [
        ("12", 12),
        ("12.5 m", 12.5),
        ("12,5", 12.5),
        ("10 ft", 3.048),
        ("3;4", None),
        ("tall", None),
        (None, None),
    ],
)
def test_numbers_in_tags(text, value):
    assert _number(text) == value


def test_offices_stand_taller_than_homes_with_as_many_floors():
    p = Provenance(source="openstreetmap", license=ODBL_OSM)
    home, shop, unknown = (from_floors("b", 20, p, use) for use in ("apartments", "office", None))
    assert 60 < home.value < unknown.value < shop.value < 90
    assert unknown.error / unknown.value > shop.error / shop.value  # not knowing the use costs certainty


def test_the_fit_finds_the_rule_and_its_scatter():
    import numpy as np

    from agentmap.ground.validate import fit

    rng = np.random.default_rng(0)
    x = rng.integers(1, 40, 3000).astype(float)
    h = 4 + 3 * x
    r = fit(x, h + rng.normal(0, np.hypot(2, 0.1 * h)), np.repeat(list("abc"), 1000))
    assert r.base == pytest.approx(4, abs=0.5) and r.slope == pytest.approx(3, abs=0.1)
    assert np.hypot(r.fixed, r.share * 60) == pytest.approx(Rule(4, 3, 2, 0.1).height(56 / 3)[1], rel=0.25)
