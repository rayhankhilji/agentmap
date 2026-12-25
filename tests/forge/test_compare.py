from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("embreex")

from agentmap.core import AgentMapError, Projection  # noqa: E402
from agentmap.forge.camera import Pose, Shot  # noqa: E402
from agentmap.forge.compare import Board, compare, fit_camera  # noqa: E402
from agentmap.forge.elements import guard, surround, window  # noqa: E402
from agentmap.forge.facade import Facade  # noqa: E402
from agentmap.forge.plane import Plane, rectify  # noqa: E402
from agentmap.forge.render import Light, Scene  # noqa: E402
from agentmap.forge.scene import Material, Model  # noqa: E402
from agentmap.forge.shape import opening  # noqa: E402

PLANE = Plane.between((0, 0), (12, 0))


def house(up: float = 0.0, right: float = 0.0) -> Model:
    f = Facade.box(12, 8, "stone", "front")
    w = window(1.4, 2.4, rows=(1.7,)).plus(surround(opening(1.4, 2.4), 0.2, 0.06), guard(1.5, 0.4))
    f.place(w, np.array([2, 6, 10]) + right, 1 + up)
    f.place(window(1.2, 2, "round"), [2, 6, 10], 4.8)
    paint = [("stone", (0.78, 0.7, 0.6), 0.9), ("frame", (0.9, 0.9, 0.88), 0.6), ("glass", (0.1, 0.12, 0.15), 0.1),
             ("iron", (0.08, 0.1, 0.09), 0.6)]  # fmt: skip
    return Model("house", f.node(PLANE)).paint(*(Material(*p) for p in paint))


@pytest.fixture(scope="module")
def photo() -> Shot:
    pose = Pose((4.5, -9, 1.8), 8, 9, 0.5, 1200, 900, hfov=85)
    return Shot(pose, _pixels=Scene(house()).render(pose, Light(150, 40), sky_rays=4).color)


def test_a_correct_model_has_nothing_to_correct(photo):
    c = compare(house(), photo, width=800)
    assert c.miss_px < 0.6 and c.matched > 0.8
    assert c.sheet().ndim == 3
    assert c.report()["median_miss_cm"] < 1.5


def test_a_shifted_part_is_named_with_its_shift(photo):
    c = compare(house(up=0.08, right=-0.05), photo, width=1000, wall=(PLANE, (0, 12), (0, 8)))
    window_ = next(g for g in c.groups if g.name == "window" and g.right_cm is not None)
    assert c.camera.ppm == pytest.approx(1000 / 12)
    # Half of the windows are where they belong, so ask only the lower row.
    low = c.lines.pixel[:, 1] > (8 - 3.9) * c.camera.ppm
    on = (
        low
        & np.isfinite(c.lines.offset)
        & np.isin(c.lines.part, [i for i, n in enumerate(c.picture.names) if n == "window"])
    )
    n, o = c.lines.normal[on], c.lines.offset[on] / c.camera.ppm * 100
    flat, tall = np.abs(n[:, 1]) > 0.98, np.abs(n[:, 0]) > 0.98
    assert np.median(o[flat] * np.sign(n[flat, 1])) == pytest.approx(8, abs=1.5)  # photo lies 8 cm lower
    assert np.median(o[tall] * np.sign(n[tall, 0])) == pytest.approx(5, abs=1.5)  # and 5 cm to the right
    assert window_.miss_cm > 1


def test_the_camera_can_be_fitted_to_the_model(photo):
    off = replace(photo.pose, position=(4.62, -9.1, 1.9), heading=8.7, pitch=8.6)
    fitted, info = fit_camera(house(), Shot(off, _pixels=photo.pixels))
    assert info["median_miss_px_after"] < info["median_miss_px_before"]
    assert np.allclose(fitted.pose.position, photo.pose.position, atol=0.04)
    assert fitted.pose.heading == pytest.approx(8, abs=0.15)


def test_a_board_agrees_with_rectification():
    pose = Pose((3, -8, 2), 0, projection=Projection.EQUIRECTANGULAR, width=1000, height=500)
    shot = Shot(pose, _pixels=np.random.default_rng(1).integers(0, 255, (500, 1000, 3), np.uint8))
    board = Board(PLANE, (0, 6), (0, 4), 30, pose.position)
    a, b = shot.seen_from(board).astype(int), rectify(shot, PLANE, (0, 6), (0, 4), 30).astype(int)
    assert np.abs(a - b).mean() < 2
    px, depth = board.project([[1.5, 0, 1]])
    assert np.allclose(px, [[45, 90]]) and depth[0] > 0


def test_a_camera_that_misses_the_model_says_so(photo):
    away = Shot(replace(photo.pose, heading=180), _pixels=photo.pixels)
    with pytest.raises(AgentMapError, match="not visible"):
        compare(house(), away, width=300)


def test_what_stands_in_front_counts_as_hidden_and_what_is_missing_as_contradicted(photo):
    clear = compare(house(), photo, width=800)
    assert clear.hidden < 0.03
    pixels = photo.pixels.copy()
    pixels[380:760, 420:760] = (25, 60, 20)  # a tree
    behind = compare(house(), Shot(photo.pose, _pixels=pixels), width=800)
    assert behind.hidden > clear.hidden + 0.08
    assert behind.contradicted < clear.contradicted + 0.05
    bare = Model("bare", Facade.box(12, 8, "stone", "front").node(PLANE)).paint(house().materials["stone"])
    wall = Shot(photo.pose, _pixels=Scene(bare).render(photo.pose, Light(150, 40), sky_rays=4).color)
    missing = compare(house(), wall, width=800)
    assert missing.contradicted > 0.5 > missing.hidden
    for c in (clear, behind, missing):
        assert c.matched + c.contradicted + c.hidden == pytest.approx(1)


def test_thin_bars_fade_with_distance_as_in_a_photo():
    pose = Pose((6, -40, 2), 0, 3, 0, 400, 300, hfov=30)
    scene = Scene(house())
    plain, smooth = scene.render(pose, sky_rays=4), scene.render(pose, sky_rays=4, smooth=8)
    many = scene.render(pose, sky_rays=4, samples=32).color.astype(float)
    assert np.array_equal(plain.part, smooth.part)
    edge = np.abs(many - plain.color).max(-1) > 12
    error = [np.abs(x.color - many)[edge].mean() for x in (plain, smooth)]
    assert error[1] < 0.5 * error[0]
