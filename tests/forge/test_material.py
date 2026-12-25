import cv2
import numpy as np
import pytest

from agentmap.core import AgentMapError, Evidence
from agentmap.forge import material as mt

SURFACES = {
    "ashlar": lambda **k: mt.ashlar(size=(2.4, 1.6), course=0.4, block=0.8, **k),
    "brick": lambda **k: mt.brick(size=(1.0, 0.6), **k),
    "smooth": lambda **k: mt.plaster(size=(1.0, 1.0), **k),
    "coral": lambda **k: mt.plaster(style="coral", size=(1.0, 1.0), **k),
    "zinc": lambda **k: mt.zinc(size=(1.3, 1.2), sheet=0.4, **k),
    "slate": lambda **k: mt.slate(size=(0.9, 0.7), **k),
    "flat": lambda **k: mt.clay_tiles(size=(0.8, 0.6), **k),
    "canal": lambda **k: mt.clay_tiles(shape="canal", size=(0.8, 1.32), **k),
    "cobbles": lambda **k: mt.cobbles(size=(1.2, 1.2), **k),
    "asphalt": lambda **k: mt.asphalt(size=(0.6, 0.6), **k),
    "teak": lambda **k: mt.teak(size=(0.56, 1.0), **k),
    "teak_u": lambda **k: mt.teak(size=(1.0, 0.56), along="u", **k),
    "iron": lambda **k: mt.iron(size=(0.3, 0.3), **k),
}


def seam(image):
    """How the step across the repeat compares with the largest inside; up to 1 when nothing shows."""
    a = image.astype(float)
    out = []
    for t in (a, np.swapaxes(a, 0, 1)):
        across = np.abs(t[0] - t[-1]).mean()
        inside = np.abs(np.diff(t, axis=0)).mean((1, 2))
        out.append(across / max(inside.max(), 1))
    return max(out)


def check(m):
    assert m.texture.dtype == m.normal.dtype == m.orm.dtype == np.uint8
    assert m.texture.shape == m.normal.shape == m.orm.shape
    # Texels are square: the texture covers exactly the metres it claims.
    h, w = m.texture.shape[:2]
    assert w / m.size[0] == pytest.approx(h / m.size[1], rel=0.02)
    n = m.normal / 255 * 2 - 1
    assert np.allclose(np.linalg.norm(n, axis=-1), 1, atol=0.02)
    assert n[..., 2].min() > 0.2
    assert abs(n[..., :2].mean((0, 1))).max() < 0.02  # a repeating surface has no slope on average
    assert m.orm[..., 0].mean() > 128
    assert m.fact and m.fact.note


@pytest.mark.parametrize("name", SURFACES)
def test_surfaces_repeat_and_are_valid(name):
    m = SURFACES[name](ppm=200)
    check(m)
    # Every sample holds several courses, so that a joint on the edge has its equals inside.
    # A joint, a batten or the step between two courses may lie on the edge; nothing may exceed those.
    assert seam(m.texture) < 1.2
    assert seam(m.normal) < 1.2
    assert m.fact.evidence == Evidence.ASSUMED
    again = SURFACES[name](ppm=200)
    assert (again.texture == m.texture).all() and (again.normal == m.normal).all()
    assert (SURFACES[name](ppm=200, seed=1).texture != m.texture).any()


@pytest.mark.parametrize("name", ["smooth", "zinc", "slate", "teak", "teak_u", "iron"])
def test_surfaces_keep_the_measured_colour(name):
    color = (0.5, 0.42, 0.35)
    m = SURFACES[name](ppm=150, color=color)
    assert np.allclose(mt._linear(m.texture).mean((0, 1)), mt._linear(np.array(color)), rtol=0.03)
    assert np.allclose(m.color, color, atol=0.01)


def test_green_points_up_and_red_to_the_right():
    y, x = np.mgrid[:64, :64] / 64
    bump = 0.02 * np.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2) / 0.02)
    n = mt._normal(bump, 64)
    assert n[20, 32, 1] > 0.05 and n[44, 32, 1] < -0.05  # above the top of the bump it faces up
    assert n[32, 44, 0] > 0.05 and n[32, 20, 0] < -0.05


def test_normals_of_boards_turn_with_the_boards():
    up, side = SURFACES["teak"](ppm=200), SURFACES["teak_u"](ppm=200)
    spread = lambda m: (m.normal.astype(float) / 127.5 - 1).std((0, 1))  # noqa: E731
    assert spread(up)[0] > 2 * spread(up)[1]
    assert spread(side)[1] > 2 * spread(side)[0]


def wall(seed=0, ppm=100, size=(4.0, 3.0)):
    """A drawn brick wall with large bricks: the truth, as linear light."""
    m = mt.brick(
        (0.62, 0.5, 0.4),
        bond="stretcher",
        unit=(0.38, 0.1, 0.18),
        joint=0.02,
        size=size,
        ppm=ppm,
        seed=seed,
    )
    return mt._linear(m.texture), m


def photo(linear):
    return mt._bytes(mt._encode(linear))


def test_a_lit_patch_becomes_an_even_repeating_material():
    truth, _ = wall()
    h, w = truth.shape[:2]
    y, x = np.mgrid[:h, :w] / h
    light = (0.35 + 0.35 * x)[..., None] * np.array([1.1, 1.0, 0.8])
    shot = photo(truth * light)
    reference = truth[:60, :60].reshape(-1, 3)
    # Calibrated at the middle of the wall, where the light is known.
    mid = np.s_[h // 2 - 40 : h // 2 + 40, w // 2 - 40 : w // 2 + 40]
    known = np.exp(np.median(np.log(truth[mid].reshape(-1, 3)), 0))
    g = mt.gain(shot[mid], albedo=tuple(known), sources=("card",))
    m = mt.from_patch(shot, 100, kind="brick", size=(2, 2), light=g, texel=100)
    check(m)
    assert len(reference) and seam(m.texture) < 1.2
    tile = mt._linear(m.texture)
    assert np.allclose(tile.mean((0, 1)), truth.mean((0, 1)), rtol=0.12)
    # No gradient left: halves of the repeat are equally bright, where the photo's differed by a third.
    halves = [tile[:, : tile.shape[1] // 2].mean(), tile[:, tile.shape[1] // 2 :].mean()]
    assert abs(np.log(halves[0] / halves[1])) < 0.06
    # The variation of the bricks survives.
    assert np.log(tile).std() == pytest.approx(np.log(truth).std(), rel=0.25)
    # Courses stay in line: the repeat is a whole number of 20 cm courses.
    assert (m.size[1] / 0.2) == pytest.approx(round(m.size[1] / 0.2), abs=0.06)
    assert m.fact.evidence == Evidence.DERIVED and m.fact.sources == ("card",)
    again = mt.from_patch(shot, 100, kind="brick", size=(2, 2), light=g, texel=100)
    assert (again.texture == m.texture).all()


def test_a_cast_shadow_is_lifted_and_dark_stones_are_not():
    truth, _ = wall()
    h, w = truth.shape[:2]
    y, x = np.mgrid[:h, :w] / h
    shade = cv2.GaussianBlur((x + 0.3 * y > 0.9).astype(float), (0, 0), 2)[..., None]
    step = np.array([0.7, 0.66, 0.58])
    L = mt._log(photo(truth * 0.7 * (1 - shade * step)))
    everywhere = np.ones((h, w), bool)
    add, edge = mt._shadow(L, everywhere, 100)
    assert np.allclose(add.max((0, 1)), -np.log(1 - step), atol=0.12)
    assert ((add[..., 0] > 0) == (shade[..., 0] > 0.5))[~edge].mean() > 0.97
    add, edge = mt._shadow(mt._log(photo(truth * 0.7)), everywhere, 100)
    assert not add.any() and not edge.any()


def test_brightness_without_a_reference_is_called_an_assumption():
    truth, _ = wall()
    dark = mt.from_patch(photo(truth * 0.2), 100, kind="limestone", size=(2, 2), texel=100)
    bright = mt.from_patch(photo(truth), 100, kind="limestone", size=(2, 2), texel=100)
    for m in (dark, bright):
        assert "assumed" in m.fact.note
        assert 0.45 < mt._linear(m.texture).mean((0, 1)) @ mt._LUMA < 0.7


def test_people_and_shadows_vanish_when_photos_are_combined():
    truth, _ = wall(size=(4.0, 3.0))
    h, w = truth.shape[:2]
    rng = np.random.default_rng(3)
    shots, moves = [], [(0, 0), (12, -7), (-9, 5), (6, 11)]
    for i, (dx, dy) in enumerate(moves):
        t = truth * (0.5 + 0.12 * i)
        if i:
            x0, y0 = 40 + 95 * i, 90 + 20 * i
            t = t.copy()
            t[y0 : y0 + 150, x0 : x0 + 45] = rng.random(3) * 0.2  # somebody walks past
        t = cv2.warpAffine(t.astype(np.float32), np.float32([[1, 0, dx], [0, 1, dy]]), (w, h))
        shots.append(photo(t + rng.normal(0, 0.004, t.shape)))
    blocked = shots[0].copy()
    blocked[100:250, 60:110] = (30, 40, 90)
    shots[0] = blocked
    p = mt.clean_patch(shots, 100, reach=0.3, level=False, sources=("a", "b"))
    assert p.used == [0, 1, 2, 3]
    assert p.shift[1] == pytest.approx(np.hypot(12, 7) / 100, abs=0.02)
    inner = np.s_[110:240, 65:105]
    d = np.log(mt._linear(p.image)[inner] + 1e-3) - np.log(truth[inner])
    assert (d - np.median(d)).std() < 0.12  # the wall is back where the person stood
    assert p.confidence[inner].mean() < p.confidence[20:80, 200:300].mean()
    x0, y0, x1, y1 = p.box
    assert x1 > x0 and y1 > y0 and p.mask[y0:y1, x0:x1].mean() > 0.95


def test_a_mask_keeps_other_things_out_of_the_material():
    truth, _ = wall()
    shot = photo(truth * 0.6)
    mask = np.ones(shot.shape[:2], bool)
    shot[60:200, 150:230] = (20, 60, 220)
    mask[60:200, 150:230] = False
    m = mt.from_patch(shot, 100, kind="brick", mask=mask, size=(2, 2), texel=100)
    t = m.texture.astype(int)
    assert not (t[..., 2] > t[..., 0] + 40).any()


def test_colour_of_a_part_from_the_wall_beside_it():
    paint, stone = np.array([0.08, 0.16, 0.12]), np.array([0.6, 0.52, 0.4])
    light = np.array([0.5, 0.45, 0.32])
    rng = np.random.default_rng(0)
    img = np.empty((120, 200, 3))
    img[:, :100], img[:, 100:] = stone * light, paint * light
    img[::8, 100:] *= 0.15  # gaps between the slats
    img[:14, 100:] = stone * light
    img = photo(np.clip(img * rng.normal(1, 0.04, img.shape), 0, 1))
    g = mt.gain(img[20:100, 10:90], albedo=tuple(stone))
    s = mt.pick_color(img, (100, 0, 200, 120), light=g, sources=("photo",))
    assert np.allclose(s.linear, paint, rtol=0.1)
    assert (np.abs(np.array(s.linear) / paint - 1) < 2 * s.error).all()
    assert 0.6 < s.share < 1 and s.fact.evidence == Evidence.DERIVED and s.fact.sources == ("photo",)
    assert mt.pick_color(img, (100, 20, 200, 120)).error > 0.5  # nothing known about the light


def test_ashlar_wears_the_stone_of_a_photo():
    truth, _ = wall()
    skin = mt.from_patch(photo(truth * 0.7), 100, kind="limestone", size=(2, 2), texel=100, courses=False)
    m = mt.ashlar(skin=skin, size=(2.4, 1.6), course=0.4, block=0.8, ppm=150)
    check(m)
    assert "from 'wall'" in m.fact.note
    plain = mt.ashlar(skin.color, size=(2.4, 1.6), course=0.4, block=0.8, ppm=150)
    assert m.texture.std() > plain.texture.std()


def test_wrong_input_is_explained():
    with pytest.raises(AgentMapError, match="scale"):
        mt.from_patch(np.zeros((90, 90, 3), np.uint8))
    with pytest.raises(AgentMapError, match="known: "):
        mt.gain(np.zeros((9, 3), np.uint8), "marzipan")
    with pytest.raises(AgentMapError, match="bond"):
        mt.brick(bond="none")
    with pytest.raises(AgentMapError, match="usable"):
        mt.pick_color(np.zeros((9, 9, 3), np.uint8))
