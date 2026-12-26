import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("heights_score", Path(__file__).parents[2] / "proof/heights/score.py")
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


def test_a_flat_roof_is_read_from_the_flight():
    x, y = np.meshgrid(np.arange(-30, 30, 0.5), np.arange(-30, 30, 0.5))
    house = (abs(x) < 10) & (abs(y) < 10)
    xyz = np.column_stack([x.ravel(), y.ravel(), np.where(house, 12.0, 2.0).ravel()])
    kx, ky = score.metres_per_degree(45)
    ring = [[5 + a / kx, 45 + b / ky] for a, b in ((-10, -10), (10, -10), (10, 10), (-10, 10), (-10, -10))]
    building = {"geometry": {"type": "Polygon", "coordinates": [ring]}, "properties": {"height_m": 10.5, "height_error_m": 0.2, "height_evidence": "measured"}}
    ((area, *true, ours, error, evidence),) = score.compare(xyz, np.where(house, 6, 2).ravel(), (45, 5), [building])
    assert round(area) == 400 and np.allclose(true, 10) and (ours, error, evidence) == (10.5, 0.2, "measured")


def test_verdict_on_the_stated_error():
    rows = [(100, 10, 10, 10, 10 + d, 1.0, "measured") for d in np.random.default_rng(1).normal(size=4000)]
    assert score.summary(rows)["ordinary_error"] == "right"
    assert score.summary([(*r[:5], 0.5, r[6]) for r in rows])["ordinary_error"] == "too small"
    assert score.summary([(*r[:5], 3.0, r[6]) for r in rows])["ordinary_error"] == "too wide"
    assert score.summary(rows)["gross_errors"] == "warned of"
    wrong = [(20, 4, 4, 4, 24, 0.2, "measured")] * 200
    assert score.summary(rows + wrong)["gross_errors"] == "not warned of"
    assert score.summary(rows + [(*r[:5], 6.0, r[6]) for r in wrong])["gross_errors"] == "warned of"
