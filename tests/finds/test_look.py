"""Kinds of shot: the stored vectors belong to the descriptions in the code."""

import numpy as np

from agentmap.finds import look


def test_stored_descriptions_match_the_kinds():
    kinds, vectors = look._shots()
    assert kinds == [k for k, group in look.SHOTS.items() for _ in group]
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=0.01)
