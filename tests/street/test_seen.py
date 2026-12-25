"""The stored descriptions fit the list they were made from, and tiles become shares."""

import numpy as np
from PIL import Image

from agentmap.finds import look
from agentmap.street import seen


def test_there_is_a_vector_for_every_description():
    vectors = np.load(seen._VECTORS)["vectors"]
    assert len(vectors) == sum(len(v) for v in seen.KINDS.values())
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=0.01)


def test_shares_of_the_picture(tmp_path, monkeypatch):
    Image.new("RGB", (800, 600)).save(tmp_path / "a.jpg")
    vectors = np.load(seen._VECTORS)["vectors"].astype(np.float32)
    wall, vehicle = vectors[0], vectors[len(seen.KINDS["wall"])]
    monkeypatch.setattr(look, "embed", lambda tiles: np.array([wall] * 6 + [vehicle] * 2))
    assert seen.shares([tmp_path / "a.jpg"]) == [{"wall": 0.75, "vehicle": 0.25, "tree": 0, "other": 0}]
