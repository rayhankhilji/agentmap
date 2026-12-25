"""No picture taken in a country of the list may get into a layer, and what is there leaves it."""

import json

import numpy as np
import pyarrow as pa
import pytest

from agentmap import atlas
from agentmap.atlas import build, left_out
from agentmap.atlas.layout import KIND, SCALE, pack
from agentmap.core import AgentMapError


@pytest.mark.parametrize(
    ("lat", "lon", "country"),
    [
        (28.61, 77.21, "IND"),
        (55.75, 37.62, "RUS"),
        (54.71, 20.50, "RUS"),  # Kaliningrad
        (22.54, 114.06, "CHN"),  # Shenzhen
        (37.56, 126.97, "KOR"),
        (50.45, 30.52, "UKR"),
        (44.60, 33.52, "UKR"),
        (39.03, 125.75, "PRK"),
        (35.69, 51.39, "IRN"),
        (33.31, 44.37, None),  # Baghdad
        (22.28, 114.16, None),  # Hong Kong
        (22.19, 113.545, None),  # Macau
        (24.44, 118.33, None),  # Kinmen, 10 km from Xiamen
        (25.03, 121.56, None),  # Taipei
        (27.70, 85.30, None),  # Kathmandu
        (54.35, 18.65, None),  # Gdansk
        (48.86, 2.34, None),
    ],
)
def test_places(lat, lon, country):
    i = int(left_out.country_of(np.array([lon]), np.array([lat]))[0])
    assert (list(left_out.LEFT_OUT)[i] if i >= 0 else None) == country


def test_every_entry_has_a_name_a_date_and_a_reason():
    for code, (name, since, reason, _) in left_out.LEFT_OUT.items():
        assert len(code) == 3 and name and reason and len(since) == 10


def test_a_listed_country_needs_its_squares(monkeypatch):
    monkeypatch.setitem(left_out.LEFT_OUT, "XXX", ("Nowhere", "2026-12-25", "a test", ""))
    left_out._runs.cache_clear()
    with pytest.raises(AgentMapError, match="XXX"):
        left_out.country_of(np.array([0.0]), np.array([0.0]))
    monkeypatch.undo()
    left_out._runs.cache_clear()


def rows(places):
    n = len(places)
    lat, lon = (np.round(np.array(c) * SCALE).astype(np.int32) for c in zip(*places, strict=True))
    ids = pack([f"{i:032x}" for i in range(n)], "uuid")
    table = {
        "seq": ids,
        "lon": lon,
        "lat": lat,
        "t": np.arange(n, dtype=np.int64) * 7919 + 1_700_000_000_123,
        "heading": np.zeros(n, np.uint16),
        "accuracy": np.zeros(n, np.uint16),
        "size": np.ones(n, np.uint16),
        "kind": np.zeros(n, np.int32),
        "id": ids,
    }
    return pa.table(table), pa.table({f.name: pa.array([None], f.type) for f in KIND})


def test_nothing_from_there_is_written_and_a_new_entry_empties_a_layer(tmp_path, monkeypatch):
    paris, delhi, seoul = (48.86, 2.34), (28.61, 77.21), (37.56, 126.97)
    pieces, layer = tmp_path / "pieces", tmp_path / "atlas" / "panoramax"
    pieces.mkdir()
    everything = dict(left_out.LEFT_OUT)
    monkeypatch.delitem(left_out.LEFT_OUT, "KOR")
    left_out._runs.cache_clear()
    build.spool(*rows([paris] * 40 + [delhi] * 30 + [seoul] * 20), pieces, "a")
    build.spool(*rows([delhi] * 5), pieces, "b")  # nothing of it stays
    made = build.join(pieces, layer, {"source": "panoramax"}, 0)
    assert made["pictures"] == 60 and made["left_out"]["IND"] == 35
    assert len(atlas.open(tmp_path / "atlas").near(*seoul, 100)) == 20

    monkeypatch.setitem(left_out.LEFT_OUT, "KOR", everything["KOR"])
    left_out._runs.cache_clear()
    gone = build.apply_left_out(layer)
    assert gone["KOR"] == 20 and gone["IND"] == 35
    assert build.apply_left_out(layer) is None
    a = atlas.open(tmp_path / "atlas")
    assert len(a.near(*seoul, 100)) == 0 and len(a.near(*paris, 100)) == 40
    assert json.loads((layer / "manifest.json").read_text())["pictures"] == 40
    left_out._runs.cache_clear()
