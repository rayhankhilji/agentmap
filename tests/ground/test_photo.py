"""Photo measurements against scenes whose truth is known, because they were projected here."""

import math

import numpy as np
import pytest

from agentmap.core import AgentMapError, Camera, Evidence, LatLon, License, Provenance
from agentmap.ground.photo import Photo, _axes, _Draw, find_edges, triangulate

HEIGHT = 2.5  # of the lens
rng = np.random.default_rng(7)


def shot(kind="perspective", **known):
    size = {"perspective": (4000, 3000), "equirectangular": (8000, 4000), "fisheye": (4000, 4000)}[kind]
    fov = {"perspective": 75, "equirectangular": 360, "fisheye": 190}[kind]
    base = {
        "projection": kind,
        "hfov": (fov, 0),
        "heading": (30, 0),
        "pitch": (6, 0),
        "roll": (-2, 0),
        "pick_px": 0,
        "camera_height": (HEIGHT, 0),
        "ground_slope": 0,
        "ground_step": 0,
        "position": (10.0, 20.0, HEIGHT),
        "position_error": 0,
        "altitude_error": 0,
    }
    return Photo.of(*size, **{**base, **known})


def exact(photo):
    """The same photo without uncertainty, to project the truth with."""
    return shot(
        photo.projection.value,
        hfov=(photo.hfov, 0),
        heading=(photo.heading, 0),
        pitch=(photo.pitch, 0),
        roll=(photo.roll, 0),
        position=photo.position,
    )


def ahead(photo, away, aside=0.0, up=0.0):
    """A point `away` metres in the direction of the camera's heading, `aside` to the right, `up` from ground."""
    h = math.radians(photo.heading)
    x, y, _ = photo.position
    return [
        x + away * math.sin(h) + aside * math.cos(h),
        y + away * math.cos(h) - aside * math.sin(h),
        up,
    ]


def px(photo, *points):
    return [tuple(p) for p in photo.project(points)]


KINDS = ["perspective", "equirectangular", "fisheye"]


# ---- the camera


@pytest.mark.parametrize("kind", KINDS)
def test_pixel_and_ray_are_inverse(kind):
    photo = shot(kind)
    for pixel in ((1000.0, 700.0), (2000.0, 1500.0), (3100.5, 2400.0)):
        ray = photo._rays(_Draw(), pixel)[0]
        assert photo.project(np.array(photo.position) + 9 * ray)[0] == pytest.approx(pixel, abs=1e-6)


@pytest.mark.parametrize("kind", KINDS)
def test_conventions(kind):
    level = shot(kind, heading=(90, 0), pitch=(0, 0), roll=(0, 0))
    centre = (level.width / 2, level.height_px / 2)
    east = [p + d for p, d in zip(level.position, (10, 0, 0), strict=True)]
    assert px(level, east)[0] == pytest.approx(centre)
    south_up = [p + d for p, d in zip(level.position, (10, -1, 1), strict=True)]
    u, v = px(level, south_up)[0]
    assert u > centre[0] and v < centre[1]  # south is to the right when looking east; up is up
    up_tilted = shot(kind, heading=(90, 0), pitch=(10, 0), roll=(0, 0))
    assert px(up_tilted, east)[0][1] > centre[1]  # looking up, the horizon sinks
    leaning = shot(kind, heading=(90, 0), pitch=(0, 0), roll=(10, 0))
    left, right = px(leaning, ahead(leaning, 10, -5, HEIGHT), ahead(leaning, 10, 5, HEIGHT))
    assert right[1] < left[1]  # turned clockwise, the horizon rises to the right


# ---- exact pixels give exact answers


@pytest.mark.parametrize("kind", KINDS)
def test_exact_measurements(kind):
    photo = shot(kind)
    foot, top, other = ahead(photo, 9, 1), ahead(photo, 9, 1, 5.2), ahead(photo, 14, -3)
    f, t, o = px(photo, foot, top, other)
    assert photo.height(f, t).value == pytest.approx(5.2)
    assert photo.distance(f, o).value == pytest.approx(math.dist(foot, other))
    assert photo.distance(f).value == pytest.approx(math.hypot(9, 1))
    assert photo.height(None, t, distance=(math.hypot(9, 1), 0)).value == pytest.approx(5.2)
    assert photo.height(f, t, distance=(math.hypot(9, 1), 0)).value == pytest.approx(5.2)


def test_every_kind_of_scale_agrees():
    photo = shot(pick_px=1)
    f, t, door, lintel = px(
        photo, ahead(photo, 9, 1), ahead(photo, 9, 1, 5), ahead(photo, 7, -1), ahead(photo, 7, -1, 2.1)
    )
    for scale in (
        {"height_of": (door, lintel, (2.1, 0.02))},
        {"width_of": (f, door, (math.hypot(2, 2), 0.02))},
        {"distance_to": (door, (math.hypot(7, 1), 0.05))},
    ):
        got = photo.scaled(**scale).height(f, t)
        assert got.value == pytest.approx(5)
        assert got.evidence == Evidence.MEASURED
    guess = photo.scaled(height_of=(door, lintel, (2.1, 0.1)), typical=True).height(f, t)
    assert guess.evidence == Evidence.DERIVED


@pytest.mark.parametrize("kind", KINDS)
def test_facade_from_outline_feet_and_direction(kind):
    photo = shot(kind)
    a, b = ahead(photo, 10, -4), ahead(photo, 14, 5)
    wall_run = np.subtract(b, a)

    def point(t, up):
        return (np.array(a) + t * wall_run + [0, 0, up]).tolist()

    f1, f2, low, high = px(photo, point(0.1, 0), point(0.9, 0), point(0.3, 1.0), point(0.6, 5.0))
    turn = math.degrees(math.atan2(wall_run[0], wall_run[1])) - photo.heading
    walls = [
        photo.facade(outline=(a, b), outline_error=0),
        photo.facade(feet=(f1, f2)),
        photo.facade(direction=(turn, 0), on=f1),
    ]
    for wall in walls:
        size = wall.size(low, high)
        assert size.width.value == pytest.approx(0.3 * math.hypot(*wall_run[:2]), abs=1e-6)
        assert size.height.value == pytest.approx(4)
        heights = wall.heights([low, high], foot=f1, proud=(0, 0))
        assert [h.value for h in heights] == pytest.approx([1, 5])
        assert [h.value for h in wall.heights([low, high])] == pytest.approx([1, 5])
    away = walls[0].distance().value
    direct = photo.facade(direction=(turn, 0), on=high, distance=(away, 0))
    assert direct.size(low, high).height.value == pytest.approx(4)


# ---- stated errors match the scatter


def coverage(make, truth, n=250):
    """How often the truth lies within one and two sigma, and inside the 95 % interval."""
    got = [make() for _ in range(n)]
    z = np.array([abs(a.value - truth) / a.error for a in got])
    inside = np.mean([a.low <= truth <= a.high for a in got])
    return (z < 1).mean(), (z < 2).mean(), inside


def check(rates):
    one, two, inside = rates
    assert 0.60 < one < 0.78, rates
    assert 0.90 < two <= 1, rates
    assert 0.90 < inside <= 1, rates


def noisy(point, sd):
    return tuple(np.asarray(point) + rng.normal(0, sd, 2))


SPREAD = {"pitch": 0.4, "roll": 0.5, "hfov": 1.0, "heading": 0.7, "position": 0.4, "camera_height": 0.1}


def world(kind):
    """A camera as it really is, and a photo that believes something slightly different."""
    true = {
        "pitch": 6 + rng.normal(0, SPREAD["pitch"]),
        "roll": -2 + rng.normal(0, SPREAD["roll"]),
        "heading": 30 + rng.normal(0, SPREAD["heading"]),
    }
    fov = {"perspective": 75, "equirectangular": 360}[kind]
    fov_sd = SPREAD["hfov"] if kind == "perspective" else 0.0
    lens = HEIGHT + rng.normal(0, SPREAD["camera_height"])
    place = (*rng.normal((10, 20), SPREAD["position"]), lens)
    real = shot(
        kind,
        hfov=(fov + rng.normal(0, fov_sd), 0),
        position=place,
        **{k: (v, 0) for k, v in true.items()},
    )
    believed = shot(
        kind,
        hfov=(fov, fov_sd),
        heading=(30, SPREAD["heading"]),
        pitch=(6, SPREAD["pitch"]),
        roll=(-2, SPREAD["roll"]),
        position=(10.0, 20.0, HEIGHT),
        position_error=SPREAD["position"],
        altitude_error=SPREAD["camera_height"],
        camera_height=(HEIGHT, SPREAD["camera_height"]),
        pick_px=4,
        ground_slope=0.01,
        ground_step=0.03,
    )
    if kind == "perspective":
        # The optical centre is off as well; shift what is pointed at instead of the camera.
        shift = rng.normal(0, 0.005 * 4000, 2)
    else:
        shift = np.zeros(2)
    return real, believed, shift


@pytest.mark.parametrize("kind", ["perspective", "equirectangular"])
def test_stated_error_of_height_matches_scatter(kind):
    def one():
        real, believed, shift = world(kind)
        slope, step = rng.normal(0, 0.01, 2), rng.normal(0, 0.03)
        base = np.array(ahead(shot(kind), 9, 1))
        base[2] = slope @ (base[:2] - real.position[:2]) + step
        f, t = px(real, base, base + [0, 0, 6])
        return believed.height(noisy(f + shift, 4), noisy(t + shift, 4))

    check(coverage(one, 6))


def test_stated_error_with_a_door_as_scale_matches_scatter():
    def one():
        real, believed, shift = world("perspective")
        slope = rng.normal(0, 0.01, 2)

        def stand(away, aside, tall):
            base = np.array(ahead(shot(), away, aside))
            base[2] = slope @ (base[:2] - real.position[:2]) + rng.normal(0, 0.03)
            return [noisy(p + shift, 4) for p in np.array(px(real, base, base + [0, 0, tall]))]

        door = stand(8, -1.5, 2.1 + rng.normal(0, 0.05))
        return believed.scaled(height_of=(*door, (2.1, 0.05))).height(*stand(9, 1, 6))

    check(coverage(one, 6))


def test_stated_error_on_a_facade_matches_scatter():
    a, b = np.array(ahead(shot(), 10, -6)[:2]), np.array(ahead(shot(), 14, 6)[:2])

    def one():
        real, believed, _ = world("equirectangular")
        spot = [*(a + 0.7 * (b - a)), 15.0]
        top = noisy(px(real, spot)[0], 4)
        outline = (noisy(a, 0.3), noisy(b, 0.3))
        believed = shot_with(believed, slope=0.0, step=0.0)
        return believed.facade(outline=outline, outline_error=0.3).heights([top], proud=(0, 0))[0]

    check(coverage(one, 15))


def shot_with(photo, slope, step):
    from dataclasses import replace

    return replace(photo, ground_slope=slope, ground_step=step)


# ---- calibration


def box_edges(real, sd):
    """Edges of two walls at right angles, as pointed at: plumb, along the first wall, along the second."""
    run = np.array([math.sin(math.radians(70)), math.cos(math.radians(70)), 0])
    square = np.array([-run[1], run[0], 0])
    corner = np.array(ahead(shot(), 14, 1))
    up = np.array([0, 0, 1.0])
    groups = (
        [(corner + s * d, corner + s * d + 9 * up) for d in (run, square) for s in (0, 3, 6)],
        [(corner + z * up, corner + 7 * run + z * up) for z in (0, 3, 6, 9)],
        [(corner + z * up, corner + 7 * square + z * up) for z in (0, 3, 6, 9)],
    )
    # `square` runs towards 70 - 90 = 340 degrees.
    return [[(*noisy(p, sd), *noisy(q, sd)) for p, q in (px(real, *e) for e in group)] for group in groups]


@pytest.mark.parametrize("kind", ["perspective", "equirectangular"])
def test_calibration_finds_the_camera_within_its_error(kind):
    z = []
    for _ in range(40):
        pitch, roll = rng.uniform(-3, 14), rng.uniform(-4, 4)
        real = shot(kind, pitch=(pitch, 0), roll=(roll, 0))
        plumb, first, second = box_edges(real, 2)
        blind = Photo.of(
            real.width,
            real.height_px,
            projection=kind,
            heading=(36, 8),
            pick_px=2,
        )
        got = blind.calibrate(plumb, first, second)
        found = got.photo
        turn, sd = got.walls[0]
        z.append(((turn - 40 + 90) % 180 - 90) / sd)
        assert not found.assumed
        assert abs(found.hfov - real.hfov) < 6
        for name in ("pitch", "roll", "hfov"):
            if found.errors[name]:
                z.append((getattr(found, name) - getattr(real, name)) / found.errors[name])
    z = np.array(z)
    assert 0.6 < (np.abs(z) < 1).mean() <= 0.92 and (np.abs(z) < 2).mean() > 0.9, z.std()


def test_measuring_after_calibration():
    def one():
        real = shot(pitch=(8, 0))
        plumb, first, second = box_edges(real, 2)
        found = shot(hfov=None, pitch=None, roll=None, pick_px=2).calibrate(plumb, first, second)
        corner = ahead(shot(), 14, 1)
        run = np.array([math.sin(math.radians(70)), math.cos(math.radians(70)), 0])
        f, t = px(real, corner + 5 * run, corner + 1 * run + [0, 0, 8])
        wall = found.photo.facade(direction=found.walls[0], on=noisy(f, 2))
        return wall.size(noisy(f, 2), noisy(t, 2)).height

    one_, two, inside = coverage(one, 8, 40)
    assert one_ > 0.5 and two > 0.88 and inside > 0.88


def test_a_field_of_view_that_is_not_visible_is_refused():
    real = shot(pitch=(0, 0), roll=(0, 0))
    plumb, _, _ = box_edges(real, 2)
    with pytest.raises(AgentMapError, match="field of view"):
        Photo.of(4000, 3000, pick_px=2).calibrate(vertical=plumb)


def test_edges_that_contradict_widen_the_error():
    real = shot("equirectangular")
    plumb, _, _ = box_edges(real, 0.5)
    good = shot("equirectangular", pitch=None, roll=None, pick_px=1).calibrate(plumb)
    u1, v1, u2, v2 = plumb[1]
    bad = shot("equirectangular", pitch=None, roll=None, pick_px=1).calibrate(
        [plumb[0], (u1, v1, u2 + 150, v2), *plumb[2:]]
    )
    assert bad.notes and not good.notes
    assert bad.photo.errors["pitch"] > 3 * good.photo.errors["pitch"]


def test_level_from_a_rendered_street():
    """Two rows of facades with windows, drawn by casting every pixel's ray; tilt found from the pixels."""
    photo = shot("equirectangular", pitch=(2.4, 0), roll=(-1.7, 0), heading=(12, 0))
    fine = 3  # rays per pixel each way: without them edges are staircases, unlike in a photograph
    cols, rows = 2400 * fine, 1200 * fine
    v, u = np.mgrid[0:rows, 0:cols] + 0.5
    lon, lat = (u / cols - 0.5) * 2 * np.pi, (0.5 - v / rows) * np.pi
    rays = np.stack([np.sin(lon) * np.cos(lat), np.cos(lon) * np.cos(lat), np.sin(lat)], -1)
    rays = rays @ _axes(12, 2.4, -1.7).T
    t = 6 / np.maximum(np.abs(rays[..., 0]), 1e-6)  # walls 6 m to the east and west, running north
    along, up = t * rays[..., 1], t * rays[..., 2] + HEIGHT
    window = (along % 3 > 1.1) & (along % 3 < 2.2) & (up % 3.2 > 0.8) & (up % 3.2 < 2.6)
    picture = np.where(window, 70, 190)
    picture[(up > 16) | (np.abs(along) > 60)] = 235
    picture[up < 0] = 110
    picture = picture.reshape(1200, fine, 2400, fine).mean((1, 3))
    picture = (picture + rng.normal(0, 4, picture.shape)).clip(0, 255).astype(np.uint8)
    found = Photo.of(8000, 4000, projection="equirectangular").level(picture)
    assert found.photo.pitch == pytest.approx(photo.pitch, abs=0.15)
    assert found.photo.roll == pytest.approx(photo.roll, abs=0.15)
    assert found.photo.errors["pitch"] < 0.2
    with pytest.raises(AgentMapError, match="vertical edges"):
        Photo.of(8000, 4000, projection="equirectangular").level(np.full((600, 1200), 128, np.uint8))


def test_edges_are_found_where_they_are():
    picture = np.zeros((300, 400), np.uint8)
    picture[50:250, 100:300] = 200
    edges = find_edges(picture)
    upright = edges[np.abs(edges[:, 0] - edges[:, 2]) < 1]
    assert sorted(np.round(upright[:2, 0])) == [100, 300]


def test_locate():
    corners = [(4, 42), (22, 38), (-3, 12), (25, 9)]
    z = []
    for _ in range(40):
        real = shot("equirectangular", heading=(200, 0), position=(10, 20, HEIGHT))
        guess = shot(
            "equirectangular",
            heading=(204, 5),
            pick_px=3,
            position=(*rng.normal((10, 20), 2), HEIGHT),
            position_error=2,
        )
        seen = [(noisy(px(real, (*c, 6))[0], 3), tuple(np.array(c) + rng.normal(0, 0.3, 2))) for c in corners]
        found = guess.locate(seen, landmark_error=0.3)
        z += [(p - q) / found.errors[n] for p, q, n in zip(found.position, (10, 20), "xy", strict=False)]
        assert abs((found.heading - 200 + 180) % 360 - 180) < 5
    z = np.abs(z)
    assert 0.58 < (z < 1).mean() < 0.85 and (z < 2).mean() > 0.9
    with pytest.raises(AgentMapError, match="contradict"):
        wrong = [seen[0], seen[1], seen[2], (seen[2][0], seen[3][1])]
        guess.locate(wrong, landmark_error=0.3)


# ---- several views


def test_triangulation_and_its_covariance():
    target = np.array([12.0, 34.0, 11.0])
    places = [(4.0, 18.0, 2.5), (8.0, 20.0, 2.5), (13.0, 23.0, 2.5)]
    d = []
    for _ in range(200):
        sights = []
        for place in places:
            real = shot(
                "equirectangular",
                heading=(30 + rng.normal(0, 0.4), 0),
                pitch=(6 + rng.normal(0, 0.3), 0),
                roll=(-2 + rng.normal(0, 0.3), 0),
                position=tuple(rng.normal(place, 0.15)),
            )
            believed = shot(
                "equirectangular",
                heading=(30, 0.4),
                pitch=(6, 0.3),
                roll=(-2, 0.3),
                position=place,
                position_error=0.15,
                altitude_error=0.15,
                pick_px=3,
            )
            sights.append((believed, noisy(px(real, target)[0], 3)))
        got = triangulate(sights)
        off = np.array([got.x.value, got.y.value, got.z.value]) - target
        d.append(off @ np.linalg.solve(got.cov, off))
    # Chi-square with three degrees of freedom: 68 % below 3.51, 95 % below 7.81. Widening makes it cautious.
    assert 0.63 < np.mean(np.array(d) < 3.51) < 0.85
    assert 0.92 < np.mean(np.array(d) < 7.81)


def test_triangulation_refuses_what_it_cannot_know():
    a = shot("equirectangular", position=(0, 0, 2.5), position_error=0.1, heading=(0, 1), pick_px=3)
    b = shot("equirectangular", position=(0.3, 0, 2.5), position_error=0.1, heading=(0, 1), pick_px=3)
    c = shot("equirectangular", position=(8, 0, 2.5), position_error=0.1, heading=(0, 1), pick_px=3)
    far, near = (0, 60, 5), (3, 12, 5)
    with pytest.raises(AgentMapError):
        triangulate([(a, px(a, far)[0]), (b, px(b, far)[0])])
    with pytest.raises(AgentMapError):
        triangulate([(a, px(a, near)[0]), (c, px(c, (30, 12, 5))[0])])  # not the same thing
    with pytest.raises(AgentMapError):
        triangulate([(a, px(a, near)[0]), (a, px(a, near)[0])])
    assert triangulate([(a, px(a, near)[0]), (c, px(c, near)[0])]).y.value == pytest.approx(12)


# ---- degenerate geometry


def test_foot_at_or_near_the_horizon_is_refused():
    photo = shot(pick_px=3, pitch=(6, 0.5))
    top = px(photo, ahead(photo, 300, 0, 20))[0]
    with pytest.raises(AgentMapError, match="horizon"):
        photo.height(px(photo, ahead(photo, 300, 0, 3))[0], top)
    with pytest.raises(AgentMapError, match="degenerate"):
        photo.height(px(photo, ahead(photo, 200))[0], top)
    far = photo.height(*px(photo, ahead(photo, 60), ahead(photo, 60, 0, 10)))
    assert far.error > 1.5 and far.high - far.value > far.value - far.low


def test_wall_seen_edge_on():
    photo = shot("equirectangular", pick_px=3, heading=(30, 1), position_error=0.3)
    outline = (ahead(photo, 5, 0.2), ahead(photo, 30, 0.2))
    with pytest.raises(AgentMapError):
        photo.facade(outline=outline, outline_error=0.3).heights([px(photo, ahead(photo, 20, 0.2, 9))[0]])


def test_missing_knowledge_is_said():
    bare = Photo.of(4000, 3000, camera_height=1.6)
    with pytest.raises(AgentMapError, match="field of view"):
        bare.height((2000, 2500), (2000, 500))
    with pytest.raises(AgentMapError, match="no scale"):
        shot().__class__.of(4000, 3000, hfov=60).height((2000, 2500), (2000, 500))
    with pytest.raises(AgentMapError, match="outside"):
        shot().height((2000, 3500), (2000, 500))
    with pytest.raises(AgentMapError, match="side"):
        shot().height((1000, 2500), (3000, 500))
    with pytest.raises(AgentMapError, match="heading"):
        shot(heading=None).facade(outline=((0, 0), (1, 1)))
    with pytest.raises(AgentMapError, match="one of|exactly one"):
        shot().scaled()
    guess = Photo.of(4000, 3000, hfov=60, camera_height=(1.6, 0.1)).height((2000, 2980), (2000, 1000))
    assert guess.evidence == Evidence.ASSUMED and "pitch" in " ".join(guess.notes)


def test_the_budget_names_what_dominates():
    photo = shot(pick_px=1, camera_height=(HEIGHT, 0.5))
    got = photo.height(*px(photo, ahead(photo, 9), ahead(photo, 9, 0, 5)))
    assert "camera's height" in got.dominant
    assert got.error == pytest.approx(1.0, rel=0.05)  # 20 % of the scale is 20 % of the height
    from_far = photo.height(*px(photo, ahead(photo, 9), ahead(photo, 9, 0, 5)), distance=(9, 0.01))
    assert "camera's height" not in " ".join(from_far.budget)
    q = got.quantity("h1", Provenance(source="test", license=License(id="CC0-1.0")))
    assert q.value == got.value and "Limited by" in q.method


# ---- pictures


def test_from_view_and_from_file(tmp_path):
    from PIL import Image

    camera = Camera(position=LatLon(lat=48.86, lon=2.34), heading=20, hfov=360, projection="equirectangular")
    photo = Photo.from_view(camera, width=8000, height=4000)
    assert photo.heading == 20 and photo.assumed == ("pitch", "roll")
    exif = Image.Exif()
    exif.get_ifd(0x8769)[0xA405] = 26
    Image.new("RGB", (400, 300)).save(tmp_path / "a.jpg", exif=exif)
    phone = Photo.from_file(tmp_path / "a.jpg")
    assert phone.hfov == pytest.approx(67.3, abs=0.3) and phone.errors["hfov"] > 2
    xmp = (
        b'<x xmlns:GPano="g" GPano:ProjectionType="equirectangular" GPano:PoseHeadingDegrees="33.5" '
        b'GPano:PosePitchDegrees="-1.0"/>'
    )
    Image.new("RGB", (400, 200)).save(tmp_path / "b.jpg", xmp=xmp)
    pano = Photo.from_file(tmp_path / "b.jpg")
    assert (pano.heading, pano.pitch, pano.hfov) == (33.5, -1.0, 360) and pano.assumed == ("roll",)


# ---- a real street

# Rue de l'Arbre-Sec, Paris: pixels pointed at by eye in three panoramas of 12288 x 6144 (Panoramax,
# Immergis pour Ville de Paris, 8 May 2025, Licence Ouverte 2.0), their pitch and roll as found by
# `level`, and the height of the roof 0.75 m behind its edge in IGN LiDAR HD (Licence Ouverte 2.0). No
# picture is stored here.
LEVELS = {"a2c172f0": (1.41, 0.71), "bf5f76e4": (1.29, 1.04), "16ff98f7": (1.12, -0.04)}
STREET = [  # photo, eaves, two feet of the facade, foot to count from, laser height
    ("a2c172f0", (7800, 741), ((7430, 3470), (7870, 3558)), (7870, 3558), 19.9),
    ("a2c172f0", (9100, 462), ((8484, 3675), (9763, 3716)), (9216, 3743), 22.6),
    ("bf5f76e4", (9300, 448), ((8008, 3603), (9877, 3754)), (9062, 3781), 19.3),
    ("bf5f76e4", (10300, 593), ((9878, 3754), (11197, 3494)), (9878, 3754), 19.1),  # steep roof behind it
    ("16ff98f7", (9500, 416), ((8210, 3805), (10792, 3740)), (8210, 3805), 18.8),
    ("16ff98f7", (11000, 710), ((11295, 3592), (11674, 3421)), (11295, 3592), 16.1),
    ("bf5f76e4", (3000, 786), ((1112, 3443), (3376, 3825)), (3066, 3820), 15.8),  # steep roof behind it
    ("a2c172f0", (4000, 650), ((2820, 3814), (5266, 3467)), (3700, 3810), 14.8),
]


def test_real_eaves_against_laser():
    off, z = [], []
    for name, eaves, feet, foot, laser in STREET:
        pitch, roll = LEVELS[name]
        photo = Photo.of(
            12288,
            6144,
            projection="equirectangular",
            pitch=(pitch, 0.06),
            roll=(roll, 0.06),
            camera_height=(1.70, 0.10),  # from the same kerb points seen in two of the photos
            pick_px=6,
        )
        got = photo.facade(feet=feet).heights([eaves], foot=foot)[0]
        off.append(got.value - laser)
        z.append(off[-1] / got.error)
    assert np.median(np.abs(off)) < 2.0  # 1.7 m when written, mostly low: the laser grid blurs steep roofs
    assert np.abs(z).max() < 3
