"""A made-up street that panoramas were taken on, from a car that is in every picture."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
shapely = pytest.importorskip("shapely")

from agentmap.core import Camera, LatLon, Projection  # noqa: E402
from agentmap.forge import paving  # noqa: E402
from agentmap.forge.scene import Model, Node  # noqa: E402

HEIGHT, WALL, SLOPE = (
    2.0,
    4.5,
    0.03,
)  # metres of the camera, from the middle to the houses, and up per metre east
PX = 0.02
LINE = np.array([[0.0, 0.0], [18.0, 0.0]])


class Hill:
    def at(self, xy):
        return SLOPE * np.asarray(xy)[..., 0]


def houses():
    return shapely.union_all([shapely.box(-20, WALL, 60, 14), shapely.box(-20, -14, 60, -WALL)])


@pytest.fixture(scope="module")
def stones():
    """The ground from x -15 to 47 and y -9 to 9, row 0 in the north: blotches of all sizes from 5 to 50 cm."""
    rng, shape = np.random.default_rng(3), (round(18 / PX), round(62 / PX))
    out = sum(k * cv2.GaussianBlur(rng.normal(0, 1, shape), (0, 0), k) for k in (1.5, 3, 6, 12))
    out = np.clip(115 + 40 * out / out.std(), 20, 220)
    return np.repeat(out[..., None], 3, 2) * (1.0, 0.98, 0.94)


def pano(stones, k, at, off=(0.0, 0.0), lorry=False):
    """One picture from `at`, its recorded place wrong by `off`: ground, walls, the car and maybe a lorry."""
    size = (2400, 1200)
    u, v = np.meshgrid((np.arange(size[0]) + 0.5) / size[0], (np.arange(size[1]) + 0.5) / size[1])
    heading, pitch = 90.0, 0.0
    turn, up = np.radians(heading) + (u - 0.5) * 2 * np.pi, (0.5 - v) * np.pi
    d = np.dstack([np.sin(turn) * np.cos(up), np.cos(turn) * np.cos(up), np.sin(up)])
    with np.errstate(divide="ignore", invalid="ignore"):
        fall = d[..., 2] - SLOPE * d[..., 0]
        t = np.where(fall < -1e-4, -HEIGHT / fall, np.inf)
        to_wall = (np.where(d[..., 1] > 0, WALL, -WALL) - at[1]) / d[..., 1]
    x, y = at[0] + t * d[..., 0], at[1] + t * d[..., 1]
    out = cv2.remap(stones.astype(np.float32), ((x + 15) / PX).astype(np.float32), ((9 - y) / PX).astype(np.float32), cv2.INTER_LINEAR, borderValue=(90, 90, 90))  # fmt: skip
    wall = to_wall < t
    along, high = at[0] + to_wall * d[..., 0], to_wall * d[..., 2]
    paint = 60 + 90 * ((np.floor(along / 0.7) + np.floor(high / 0.5)) % 2)
    out[wall] = np.dstack([paint * 1.4, paint * 0.7, paint * 0.4])[wall]
    if lorry:  # a box with coloured sides, 2 m high, from x 7 to 11 and y 2 to 4
        near = np.full(t.shape, np.inf)
        for side, value, axis in ((7, 200, 0), (11, 20, 0), (2, 110, 1)):
            with np.errstate(divide="ignore", invalid="ignore"):
                s = (side - at[axis]) / d[..., axis]
            p = np.array(at)[None, None] + s[..., None] * d[..., :2]
            other, (lo, hi) = p[..., 1 - axis], ((2, 4) if axis == 0 else (7, 11))
            hit = (s > 0) & (other > lo) & (other < hi) & (s * d[..., 2] < 0) & (s < np.minimum(t, near))
            dark = (np.floor(other / 0.4) + np.floor(s * d[..., 2] / 0.5)) % 2
            out[hit] = (np.array([value, 255 - value, 30]) * (1 - 0.7 * dark[..., None]))[hit]
            near[hit] = s[hit]
    with np.errstate(
        divide="ignore", invalid="ignore"
    ):  # the car below: 1.6 heights before and behind, 0.7 aside
        fx, fy = -d[..., 0] / d[..., 2], -d[..., 1] / d[..., 2]
    car = (d[..., 2] < 0) & (np.abs(fx) < 1.6) & (np.abs(fy) < 0.7)
    out[car] = (np.random.default_rng(k).uniform(0, 255, (40, 40, 3)))[
        (np.clip(fx, -1.6, 1.6)[car] * 12 + 20).astype(int),
        (np.clip(fy, -0.7, 0.7)[car] * 12 + 20).astype(int),
    ]
    image = np.clip(out, 0, 255).astype(np.uint8)
    camera = Camera(
        position=LatLon(lat=50, lon=3), heading=heading, pitch=pitch, roll=0.0, projection=Projection.EQUIRECTANGULAR
    )  # fmt: skip
    return paving.Pano(f"p{k}", "drive", np.array(at) + off, camera, lambda: image, f"p{k}")


def drive(stones, aside=0.0, lorry=False, count=7):
    rng = np.random.default_rng(1)
    return [
        pano(stones, k, (x, 0.1 * (-1) ** k), rng.normal(0, 0.15, 2) + (0, aside), lorry)
        for k, x in enumerate(np.arange(-3.0, 22, 4.0)[:count])
    ]


def shades(model, stones):
    """Each drawn spot in the middle strip: how the paving looks there, how the stones are, and all its points."""
    seen, real, points = [], [], []
    for node in next(n for n in model.root.children if n.name == "paving").children:
        ((name, part),) = node.geo.parts.items()
        texture = model.materials[name].texture
        a, b, c = np.moveaxis(part.v[part.f], 1, 0)
        ua, ub, uc = np.moveaxis(part.uv[part.f], 1, 0)
        for w in np.random.default_rng(0).dirichlet((1, 1, 1), 12):
            p, q = w[0] * a + w[1] * b + w[2] * c, w[0] * ua + w[1] * ub + w[2] * uc
            points.append(p)
            row, column = texture.shape[0] - q[:, 1] / paving.FINE, q[:, 0] / paving.FINE
            seen.append(texture[row.astype(int), column.astype(int), 1])
            real.append(stones[((9 - p[:, 1]) / PX).astype(int), ((p[:, 0] + 15) / PX).astype(int), 1])
    return np.concatenate(seen).astype(float), np.concatenate(real), np.concatenate(points)


def test_the_stones_lie_where_they_are_and_the_car_is_gone(stones):
    model = Model("street", Node("street"))
    paved = paving.pave(model, drive(stones), LINE, Hill(), houses())
    assert not paved.why_not and paved.pictures == 7
    assert paved.off_cm < 4 and paved.camera_m == pytest.approx(HEIGHT, abs=0.1)
    assert paved.length_m == pytest.approx(18, abs=1) and paved.covered < 0.03
    seen, real, points = shades(model, stones)
    assert np.allclose(points[:, 2], SLOPE * points[:, 0] + paving.LIFT, atol=0.03)
    # Drawn a few centimetres aside, half of a stone still lies on itself; the car or a wrong place would give 0.
    assert np.corrcoef(seen, real)[0, 1] > 0.35


def test_what_stands_on_the_ground_is_left_out(stones):
    model = Model("street", Node("street"))
    paved = paving.pave(model, drive(stones, lorry=True), LINE, Hill(), houses())
    _, _, p = shades(model, stones)
    there = (abs(p[:, 0] - 9) < 1.2) & (abs(p[:, 1] - 3) < 0.6)
    across = (abs(p[:, 0] - 9) < 1.2) & (abs(p[:, 1] + 3) < 0.6)
    assert paved.covered > 0.02 and there.sum() < 0.5 * across.sum()


def test_a_drive_recorded_metres_aside_is_not_laid(stones):
    model = Model("street", Node("street"))
    paved = paving.pave(model, drive(stones, aside=2.0), LINE, Hill(), houses())
    assert "aside" in paved.why_not and not model.root.children


def test_too_few_pictures_are_said(stones):
    paved = paving.pave(Model("street", Node("street")), drive(stones, count=3), LINE, Hill(), houses())
    assert "5 or more" in paved.why_not


def test_pictures_too_far_apart_are_said(stones):
    few = drive(stones, count=5)
    for k, one in enumerate(few):
        one.xy = np.array([12.0 * k - 24, 0.0])
    way = np.array([[-30.0, 0.0], [30.0, 0.0]])
    paved = paving.pave(Model("street", Node("street")), few, way, Hill(), houses())
    assert "12 m apart" in paved.why_not


def test_out_of_time_before_the_first_stretch_is_not_called_missing(stones, monkeypatch):
    monkeypatch.setattr(paving, "time_left", lambda: 10)
    paved = paving.pave(Model("street", Node("street")), drive(stones, count=5), LINE, Hill(), houses())
    assert paved.cut and "no time was left" in paved.why_not and "same call again" in paved.why_not


def test_out_of_time_it_lays_what_it_has(stones, monkeypatch):
    left = iter([100, 10])
    monkeypatch.setattr(paving, "time_left", lambda: next(left))
    paved = paving.pave(Model("street", Node("street")), drive(stones, count=5), LINE, Hill(), houses())
    assert not paved.why_not and paved.length_m == pytest.approx(paving.TILE, abs=0.5)
