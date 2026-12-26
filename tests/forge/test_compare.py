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
    pose = Pose((4.5, -9, 1.8), 8, 9, 0.5, 900, 675, hfov=85)
    return Shot(pose, _pixels=Scene(house()).render(pose, Light(150, 40), sky_rays=4).color)


def test_a_correct_model_has_nothing_to_correct(photo):
    c = compare(house(), photo, width=600)
    assert c.miss_px < 0.6 and c.matched > 0.8
    assert c.sheet().ndim == 3
    assert c.report()["median_miss_cm"] < 1.5


def test_a_shifted_part_is_named_with_its_shift(photo):
    c = compare(house(up=0.08, right=-0.05), photo, width=720, wall=(PLANE, (0, 12), (0, 8)))
    window_ = next(g for g in c.groups if g.name == "window" and g.right_cm is not None)
    assert c.camera.ppm == pytest.approx(720 / 12)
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
    clear = compare(house(), photo, width=600)
    assert clear.hidden < 0.03
    pixels = photo.pixels.copy()
    pixels[285:570, 315:570] = (25, 60, 20)  # a tree
    behind = compare(house(), Shot(photo.pose, _pixels=pixels), width=600)
    assert behind.hidden > clear.hidden + 0.08
    assert behind.contradicted < clear.contradicted + 0.05
    bare = Model("bare", Facade.box(12, 8, "stone", "front").node(PLANE)).paint(house().materials["stone"])
    wall = Shot(photo.pose, _pixels=Scene(bare).render(photo.pose, Light(150, 40), sky_rays=4).color)
    missing = compare(house(), wall, width=600)
    assert missing.contradicted > 0.25 > missing.hidden and missing.contradicted > 5 * clear.contradicted
    for c in (clear, behind, missing):
        assert c.matched + c.contradicted + c.faint + c.hidden == pytest.approx(1)


def test_thin_bars_fade_with_distance_as_in_a_photo():
    pose = Pose((6, -40, 2), 0, 3, 0, 240, 180, hfov=18)
    scene = Scene(house())
    plain, smooth = scene.render(pose, sky_rays=4), scene.render(pose, sky_rays=4, smooth=8)
    many = scene.render(pose, sky_rays=4, samples=16).color.astype(float)
    assert np.array_equal(plain.part, smooth.part)
    edge = np.abs(many - plain.color).max(-1) > 12
    error = [np.abs(x.color - many)[edge].mean() for x in (plain, smooth)]
    assert error[1] < 0.5 * error[0]


def test_lines_the_model_barely_shows_are_faint_and_not_contradicted(photo):
    from agentmap.forge.ops import face

    def patched(color):
        f = Facade.box(12, 8, "stone", "front")
        f.add(face([(2, 2), (8, 2), (8, 6), (2, 6)], "patch", z=0.001), "patch")
        return Model("m", f.node(PLANE)).paint(house().materials["stone"], Material("patch", color, 0.9))

    bare = Model("bare", Facade.box(12, 8, "stone", "front").node(PLANE)).paint(house().materials["stone"])
    wall = Shot(photo.pose, _pixels=Scene(bare).render(photo.pose, Light(150, 40), sky_rays=4).color)
    clear, pale = (
        compare(patched((0.3, 0.2, 0.15)), wall, width=600),
        compare(patched((0.77, 0.69, 0.59)), wall, width=600),
    )
    assert clear.contradicted > 0.2
    assert pale.contradicted < 0.02


def test_far_textures_are_read_from_smaller_copies():
    from agentmap.forge.ops import face

    rng = np.random.default_rng(0)
    noise = rng.integers(0, 2, (256, 256, 1), np.uint8).repeat(3, 2) * 255
    f = Facade.box(12, 8, "stone", "front")
    f.add(face([(0, 0), (12, 0), (12, 8), (0, 8)], "noise", z=0.01), "noise")
    m = Model("m", f.node(PLANE)).paint(
        house().materials["stone"], Material("noise", texture=noise, size=(1, 1))
    )
    far = Scene(m).render(Pose((6, -60, 4), 0, 0, 0, 200, 150, hfov=10), sky_rays=2)
    near = Scene(m).render(Pose((6, -1, 4), 0, 0, 0, 200, 150, hfov=20), sky_rays=2)
    assert far.color[60:90, 80:120].std() < 12 < 60 < near.color.std()


def test_the_underside_of_a_balcony_is_lit_from_all_around():
    from agentmap.forge.ops import box
    from agentmap.forge.render import OVERCAST
    from agentmap.forge.scene import Node

    floor = Node("rug", box((1, 1, 0.1), "red", (0, 0, 0)))
    model = Model("m", Node("all", children=[floor])).paint(Material("red", (0.9, 0.05, 0.05)))
    scene = Scene(model)
    p, n = np.array([[0.0, 0, 2.0]]), np.array([[0.0, 0, -1.0]])
    light = scene._gather(p, n, OVERCAST, 200, np.random.default_rng(0))[0]
    assert light[1] == pytest.approx(
        OVERCAST.ground[1], rel=0.15
    )  # the rug below is a small part of the view


def test_double_glazing_mirrors_more_and_keeps_that_in_the_file(tmp_path):
    from agentmap.forge.glb import save_glb
    from agentmap.forge.load import load_glb

    model = house().paint(Material("glass", (0.1, 0.12, 0.15), 0.05, reflect=0.15))
    back = load_glb(save_glb(model, tmp_path / "a.glb"))
    assert back.materials["glass"].reflect == pytest.approx(0.15, abs=1e-3)
    assert back.materials["stone"].reflect == pytest.approx(0.04, abs=1e-3)


def test_curtains_cover_the_sides_and_keep_the_glass_area():
    def area(geo, name):
        p = geo.parts[name]
        t = p.v[p.f]
        return np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2

    plain, dressed = window(1.4, 2.4), window(1.4, 2.4, curtains=0.2, net=0.3)
    both = area(dressed.geo, "glass") + area(dressed.geo, "curtain")
    assert both == pytest.approx(area(plain.geo, "glass"), rel=1e-6)
    assert 0.3 < area(dressed.geo, "curtain") / both < 0.7


def front(rows, wide: float = 14.0, bays=(1.5, 4.1, 7.0, 10.3, 12.6)) -> Model:
    """A plain wall whose windows repeat, as on most streets, but not at quite equal distances."""
    f = Facade.box(wide, 12, "stone", "front")
    w = window(1.2, 1.7, rows=(1.1,)).plus(surround(opening(1.2, 1.7), 0.15, 0.05))
    for v in rows:
        f.place(w, np.array(bays), v)
    return Model("front", f.node(Plane.between((0, 0), (wide, 0)))).paint(
        Material("stone", (0.78, 0.7, 0.6), 0.9), Material("frame", (0.9, 0.9, 0.88), 0.6), Material("glass", (0.1, 0.12, 0.15), 0.1)
    )  # fmt: skip


@pytest.fixture(scope="module")
def street() -> Shot:
    pose = Pose((6.0, -12, 1.8), 4, 14, 0.5, 900, 675, hfov=85)
    return Shot(pose, _pixels=Scene(front((1, 4.5, 8))).render(pose, Light(150, 40), sky_rays=4).color)


def test_a_row_of_windows_the_photo_does_not_have_is_said_in_words(street):
    right = compare(front((1, 4.5, 8)), street, width=800)
    assert right.unsupported < 0.05 and right.lacking_m < 0.1 and not right.notes and not right.against
    wrong = compare(front((1, 3.6, 6.2, 8.8)), street, width=800)
    assert wrong.unsupported > 0.3
    assert "no better where they are" in wrong.against[0] and "the model has 4 rows" in wrong.against[0]
    lowest = [p for p in wrong.pieces if p.part == "window" and p.middle[2] < 2.8]
    assert lowest and all(p.supported for p in lowest)  # that row is right


def test_a_row_of_windows_the_model_forgot_is_measured(street):
    for width in (600, 1000):  # the measure does not depend on the size of the picture
        c = compare(front((1, 8)), street, width=width)
        assert c.unsupported < 0.1 and c.lacking_m == pytest.approx(0.48, abs=0.06)


def test_goods_in_a_shop_window_neither_object_nor_confirm():
    def shot(low, high):  # a pattern like lettering, painted on the wall between two heights
        m = front((1, 4.5, 8))
        x, z = np.meshgrid(np.arange(1400), np.arange(1200)[::-1])
        ink = (x % 30 < 15) & (z % 30 < 15) & (z > 100 * low) & (z < 100 * high)
        paper = np.where(ink[..., None], 20, (225, 214, 200)).astype(np.uint8)
        m.paint(Material("stone", (1, 1, 1), 0.9, texture=paper, size=(14.0, 12.0)))
        pose = Pose((6.0, -12, 1.8), 4, 14, 0.5, 900, 675, hfov=85)
        return Shot(pose, _pixels=Scene(m).render(pose, Light(150, 40), sky_rays=4).color)

    c = compare(front((1, 4.5, 8)), shot(0.2, 4.0), width=800)
    assert not c.against and any("ground floor" in n for n in c.notes)
    c = compare(front((1, 4.5, 8)), shot(5.0, 11.0), width=800)
    assert any("clear lines" in a for a in c.against)


def test_scattered_offsets_give_no_shift():
    from agentmap.forge.compare import _solve

    rng = np.random.default_rng(0)
    a = rng.uniform(0, np.pi, 400)
    n = np.column_stack([np.cos(a), np.sin(a)])
    assert _solve(n, rng.normal(0, 6, 400)) is None or np.hypot(*_solve(n, rng.normal(0, 6, 400))) < 1.5
    assert _solve(n, n @ (5, -3) + rng.normal(0, 0.5, 400)) == pytest.approx((5, -3), abs=0.2)
    flat = np.column_stack([np.full(400, 0.05), np.ones(400)])
    assert (
        _solve(flat, rng.normal(3, 1, 400)) is None
    )  # only level lines: nothing is known about right and left


def test_a_roof_that_stands_in_the_open_sky_is_too_high(street):
    pose, tall = replace(street.pose, pitch=24), Facade.box(14, 13.5, "stone", "front")
    photo = Shot(pose, _pixels=Scene(front((1, 4.5, 8))).render(pose, Light(150, 40), sky_rays=4).color)
    model = Model("tall", tall.node(Plane.between((0, 0), (14, 0)))).paint(
        Material("stone", (0.78, 0.7, 0.6), 0.9)
    )
    assert any(
        "1.4 m too high" in r or "1.5 m too high" in r for r in compare(model, photo, width=800).against
    )
    assert not any("too high" in r for r in compare(front((1, 4.5, 8)), photo, width=800).against)
