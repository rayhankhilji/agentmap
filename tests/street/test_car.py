"""The camera car is what stands still while the street goes by."""

import numpy as np
import pytest

from agentmap.street import car

pytest.importorskip("cv2")


def pictures(size, draw, n=12):
    rng = np.random.default_rng(5)
    h, w = size
    out = []
    for _ in range(n):
        blocks = (
            rng.integers(40, 220, (h // 6 + 1, w // 6 + 1))
            .repeat(6, 0)
            .repeat(6, 1)[:h, :w]
            .astype(np.float32)
        )
        draw(blocks)
        out.append(blocks + rng.normal(0, 3, size))
    return np.stack(out)


def test_a_bonnet_and_a_windscreen_band():
    def draw(im):
        im[200:, :] = 90
        im[200:203, :] = 240
        im[:20, 100:250] = np.where(np.indices((20, 150)).sum(0) // 3 % 2, 250, 20)  # dots, as on real ones

    found = car.outline(pictures((216, 384), draw), pano=False)
    left, top, right, bottom = found.usable()
    assert (left, right) == (0, 1) and bottom == pytest.approx(200 / 216, abs=0.03)
    assert top == pytest.approx(20 / 216, abs=0.03)


def test_the_roof_in_a_panorama_differs_by_direction():
    def draw(im):
        im[130:, :] = 60
        im[130:133, :] = 230
        im[110:133, 150:230] = 60  # the bonnet, ahead
        im[110:113, 150:230] = 230

    found = car.outline(pictures((192, 384), draw), pano=True)
    assert found.highest(0.45, 0.55) == pytest.approx(110 / 192, abs=0.03)
    assert found.highest(-0.05, 0.05) == pytest.approx(130 / 192, abs=0.03)  # over the edge


def test_no_car():
    assert car.outline(pictures((216, 384), lambda im: None), pano=False) is None
