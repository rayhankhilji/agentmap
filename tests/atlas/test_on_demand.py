"""Questions at the same time: nothing is read twice, few pieces at once, and no memory is an ordinary error."""

import json
import threading
import time

import numpy as np
import pytest

from agentmap.atlas import index
from agentmap.core import AgentMapError


@pytest.fixture
def region(tmp_path, monkeypatch):
    """An index of four pieces over the same place whose reading only counts."""
    np.save(tmp_path / "bounds.npy", np.tile([0.0, 0.0, 1.0, 1.0], (4, 1)))
    (tmp_path / "version.json").write_text(json.dumps({"modified": "today"}))
    seen = {"reads": [], "now": 0, "most": 0}
    guard = threading.Lock()

    def read(self, group, final):
        with guard:
            seen["reads"].append(group)
            seen["now"] += 1
            seen["most"] = max(seen["most"], seen["now"])
        time.sleep(0.02)
        final.mkdir()
        (final / "manifest.json").write_text("{}")
        with guard:
            seen["now"] -= 1

    class Nothing:
        def __init__(self, path):
            pass

        def box(self, *a):
            return None

    monkeypatch.setattr(index.OnDemand, "_read", read)
    monkeypatch.setattr(index, "Layer", Nothing)
    return tmp_path, seen


def test_eight_questions_read_each_piece_once_and_two_at_a_time(region):
    root, seen = region
    failed = []

    def ask():
        try:
            index.OnDemand(root).near(0.5, 0.5, 100)
        except Exception as e:
            failed.append(e)

    threads = [threading.Thread(target=ask) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not failed and sorted(seen["reads"]) == [0, 1, 2, 3] and seen["most"] == 2


def test_no_memory_is_an_error_like_any_other_and_the_next_question_works(region, monkeypatch):
    root, seen = region
    works = index.OnDemand._read

    def full(self, group, final):
        raise MemoryError("malloc of size 16777216 failed")

    monkeypatch.setattr(index.OnDemand, "_read", full)
    with pytest.raises(AgentMapError, match="smaller"):
        index.OnDemand(root).near(0.5, 0.5, 100)
    monkeypatch.setattr(index.OnDemand, "_read", works)
    index.OnDemand(root).near(0.5, 0.5, 100)
    assert sorted(seen["reads"]) == [0, 1, 2, 3]
