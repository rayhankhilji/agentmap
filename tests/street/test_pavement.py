import numpy as np
import pytest

from agentmap.street import pavement


def test_the_pavement_is_found_and_a_hidden_one_taken_from_the_others():
    pytest.importorskip("cv2")
    rng = np.random.default_rng(0)

    def front(up):
        """4 m wide, 5 m high, 1 cm a pixel; the wall ends `up` metres above the lower edge."""
        im = np.full((500, 400, 3), 170.0)
        if up:
            im[500 - round(up * 100) :] = 80
        return np.clip(im + rng.normal(0, 4, im.shape), 0, 255).astype(np.uint8), 0.01

    found = pavement.feet({0: front(1.8), 1: front(1.7), 2: front(None)})
    assert found[0] == (pytest.approx(1.8, abs=0.06), True)
    assert found[1] == (pytest.approx(1.7, abs=0.06), True)
    assert found[2][0] == pytest.approx(1.75, abs=0.3)
    assert pavement.feet({}) == {}
