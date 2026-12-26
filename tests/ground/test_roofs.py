"""Roofs of known shape, sampled as a laser would, must come back as that shape; a heap of rubble must not."""

import numpy as np
import pytest
import shapely

from agentmap.ground import blocks
from agentmap.ground.roofs import _held, drape, find, fit, split

pytest.importorskip("mapbox_earcut")
STEP = 0.5


def seen(shape, roof, noise=0.03):
    x1, y1, x2, y2 = shape.bounds
    x, y = np.meshgrid(np.arange(x1 - 1, x2 + 1, STEP), np.arange(y1 - 1, y2 + 1, STEP))
    z = np.where(shapely.contains_xy(shape, x, y), roof(x, y), 0.0)
    return x, y, z + np.random.default_rng(0).normal(0, noise, x.shape)


def gable(x, y):
    return 12 - 0.8 * abs(y - 105)


def volume(geo):
    p = geo.parts["block"]
    a, b, c = (p.v[p.f[:, k]] for k in range(3))
    return np.einsum("ij,ij->", a, np.cross(b, c)) / 6


def test_a_gable_has_its_ridge_and_a_closed_body():
    shape = shapely.box(500, 100, 520, 110)
    roof = fit(shape, *seen(shape, gable), STEP, 2.0, 11.5)
    assert roof.top == pytest.approx(12, abs=0.1) and roof.error < 0.1 and len(roof.faces) == 2
    body = blocks._under(roof, np.array([500, 100]), 0.0, 0.0)
    assert volume(body) + 0 == pytest.approx(20 * 10 * 10, rel=0.02)  # to the open floor, which lies at zero


def test_a_step_stands_upright_and_a_courtyard_stays_open():
    shape = shapely.box(0, 0, 30, 30) - shapely.box(10, 10, 20, 20)
    roof = fit(shape, *seen(shape, lambda x, y: np.where(x < 15, 9.0, 14.0)), STEP, 2.0, 14.0)
    assert sum(shapely.Polygon(f[0], f[1:]).area for f in roof.faces) == pytest.approx(800, abs=1)
    heights = {round(float(roof.z(i, f[0]).mean())) for i, f in enumerate(roof.faces)}
    assert heights == {9, 14}
    assert volume(blocks._under(roof, np.zeros(2), 0.0, 0.0)) == pytest.approx(400 * 9 + 400 * 14, rel=0.02)


def test_rubble_keeps_its_lid():
    shape = shapely.box(0, 0, 20, 20)
    rough = np.random.default_rng(1).uniform(4, 14, (100, 100))
    x, y, z = seen(shape, lambda x, y: rough[: x.shape[0], : x.shape[1]])
    assert fit(shape, x, y, z, STEP, 2.0, 13.0) is None


def test_a_tower_on_the_roof_does_not_lift_it():
    shape, tower = shapely.box(0, 100, 30, 110), shapely.box(10, 102, 16, 108)
    x, y, z = seen(shape, lambda x, y: np.where(shapely.contains_xy(tower, x, y), 40.0, gable(x, y)))
    roof = fit(shape, x, y, z, STEP, 2.0, 11.5, covered=tower.buffer(1))
    assert roof.top == pytest.approx(12, abs=0.1)


def test_a_roof_no_plane_describes_follows_the_laser_and_its_walls_end_at_the_eaves():
    def dome(x, y):
        return 6 + np.sqrt(np.maximum(0, 144 - (x - 10) ** 2 - (y - 10) ** 2)) - 3

    shape = shapely.Point(10, 10).buffer(10, 8) - shapely.box(9, 9, 11, 11)
    x, y, z = seen(shape, dome)
    roof = drape(shape, x, y, z, STEP, 2.0, 15.0)
    assert roof.draped and roof.error < 0.5
    assert sum(shapely.Polygon(f[0]).area for f in roof.faces) == pytest.approx(shape.area, rel=1e-3)
    rim = [
        roof.z(i, p[None])[0]
        for i, f in enumerate(roof.faces)
        for p in f[0]
        if np.hypot(*(p - (10, 10))) > 9.5
    ]
    assert np.median(rim) == pytest.approx(dome(10, 0.5), abs=0.7)


def test_no_corner_shoots_up_where_a_low_wing_leaves_a_steep_roof():
    for how, half in ((fit, 2), (drape, 1.25)):  # half the width of a low wing beside a gable
        shape = shapely.box(0, 0, 12, 10) | shapely.box(12, 5 - half, 24, 5 + half)
        x, y, z = seen(shape, lambda x, y: np.where(x < 12, 14 - 1.4 * abs(y - 5), 5.0))
        roof = how(shape, x, y, z, STEP, 1.0, 13.0)
        wing = [roof.z(i, p[None])[0] for i, f in enumerate(roof.faces) for r in f for p in r if p[0] > 14]
        assert wing and max(wing) < 6.5
        assert max(roof.z(i, np.vstack(f)).max() for i, f in enumerate(roof.faces)) < 14.8


def test_a_face_whose_plane_leaves_the_laser_is_bent_down_to_it():
    # The best plane climbs to 24 m at the far end; the laser there shows a terrace at 5 m.
    x, y = (v.ravel() for v in np.meshgrid(np.arange(1, 9.1, 0.5), np.arange(1, 9.1, 0.5)))
    z = np.where(x < 5, 4 + 2 * x, 5.0)
    square = [np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)]
    every = np.arange(len(z))
    faces, planes = _held(
        [square],
        np.array([[2.0, 0, 4]]),
        [0],
        np.array([[len(z)]]),
        np.column_stack([x, y]),
        z,
        0 * every,
        every,
    )
    ends = {tuple(p): p @ m[:2] + m[2] for f, m in zip(faces, planes, strict=True) for p in f[0]}
    assert ends[10, 0] == pytest.approx(5) and ends[10, 10] == pytest.approx(5)
    assert sum(shapely.Polygon(f[0]).area for f in faces) == pytest.approx(100)


def test_a_house_of_many_parts_is_cut_into_planes_with_straight_eaves():
    def parts(x, y):
        main = 15 - 0.9 * abs(y - 6)
        return np.where(x < 14, main, np.where(y < 6, 8.0, 11 - 0.5 * abs(x - 19)))

    shape = shapely.box(0, 0, 24, 12)
    x, y, z = seen(shape, parts)
    z[(abs(x - 6) < 0.4) & (abs(y - 3) < 0.4)] = 17  # a chimney
    roof = split(shape, x, y, z, STEP, 2.0, 14.0)
    assert not roof.draped and roof.error < 0.2 and roof.top < 15.6
    for i, f in enumerate(roof.faces):
        for p in f[0]:
            if (
                p[1] < 0.01 and p[0] < 13
            ):  # the eaves of the main house, half a metre of noise allowed nowhere
                assert roof.z(i, p[None])[0] == pytest.approx(15 - 0.9 * 6, abs=0.4)


def test_a_sliver_goes_on_with_its_neighbour():
    wide, thin = shapely.box(0, 0, 10, 10), shapely.box(10, 0, 10.8, 10)
    x, y = (v.ravel() for v in np.meshgrid(np.arange(0.5, 9.6, 0.5), np.arange(0.5, 9.6, 0.5)))
    every = np.arange(len(x))
    corners = [[shapely.get_coordinates(s.exterior)[:-1]] for s in (wide, thin)]
    votes = np.array([[len(x), 0], [0, 1]])
    planes = np.array([[0.2, 0, 5], [0, 0, 30.0]])
    faces, drawn = _held(
        corners, planes, [0, 1], votes, np.column_stack([x, y]), 5 + 0.2 * x, 0 * every, every
    )
    assert len(faces) == 2 and np.allclose(drawn, planes[0])


def test_a_wall_between_two_levels_is_no_steep_roof():
    # A house of 14 m around a light well whose floor lies at 5 m.
    shape = shapely.Point(0, 0).buffer(9, 6)
    x, y, z = seen(shape, lambda x, y: np.where(np.hypot(x, y) < 6, 5.0, 14.0))
    roof = drape(shape, x, y, z, STEP, 1.0, 14.0)
    assert np.hypot(*roof.planes[:, :2].T).max() < 2.5
    middles = {round(float(roof.z(i, f[0].mean(0)[None])[0])) for i, f in enumerate(roof.faces)}
    assert min(middles) == 5 and max(middles) == 14


def test_a_court_inside_the_outline_stays_open_and_a_strip_of_street_does_not_lower_the_wall():
    shape = shapely.box(0, 0, 24, 20)

    def seen_from_above(x, y):
        court = (abs(x - 12) < 4) & (abs(y - 10) < 3)
        return np.where(court | (y < 1.5), 0.5, 14.0)  # the outline reaches 1.5 m into the street

    x, y, z = seen(shape, seen_from_above)
    roof = find(shape, x, y, z, STEP, 1.8, 14.0, None)
    faces = [shapely.Polygon(f[0], f[1:]) for f in roof.faces]

    def drawn(at):
        i = int(shapely.STRtree(faces).nearest(shapely.Point(at)))
        return roof.z(i, np.array([at], float))[0]

    assert drawn((12, 10)) < 2 and drawn((3, 10)) == pytest.approx(14, abs=0.3)
    assert drawn((5, 0.2)) == pytest.approx(14, abs=0.3)
