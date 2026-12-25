"""The walk score has to notice a missing stretch, a wrong order and an invented position."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).parents[2]
spec = importlib.util.spec_from_file_location("walk_score", ROOT / "proof/score/walk.py")
walk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(walk)
TRUTH = {
    "from_m": 0,
    "to_m": 111.2,
    "line": [[48.86, 2.34], [48.861, 2.34]],
    "pictures": [[f"{i:08x}-0000-0000-0000-000000000000", 48.86 + i * 1e-4, 2.34] for i in range(11)],
}


def index(steps, shift=0.0):
    return "\n".join(
        f"| {n} | {48.86 + i * 1e-4 + shift:.6f}, {2.34:.6f} | {TRUTH['pictures'][i][0]} |" for n, i in enumerate(steps)
    )


def test_full_walk():
    s = walk.score(TRUTH, index(range(11)))
    assert (s["pictures"], s["in_order"], s["covered"], s["unknown_pictures"]) == (11, True, 1.0, 0)
    assert s["longest_gap_m"] < 12 and s["from_source_m"] == 0


def test_faults_show():
    assert walk.score(TRUTH, index([0, 1, 2, 8, 9, 10]))["covered"] < 0.6
    assert walk.score(TRUTH, index([0, 2, 1, 3]))["in_order"] is False
    assert walk.score(TRUTH, index(range(11), shift=1e-4))["from_source_m"] > 10
    assert walk.score(TRUTH, "")["covered"] < 0.2


def test_reference_is_complete():
    truth = json.loads((ROOT / "proof/truth/walk-paris.json").read_text())
    assert len(truth["pictures"]) > 40 and truth["line_source"] and truth["pictures_source"]
