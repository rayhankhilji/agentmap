import math
from datetime import UTC, datetime

import numpy as np
import pytest

from agentmap.core import AgentMapError, Camera, Frame, LatLon, License, Projection, Provenance, View
from agentmap.street import plan
from agentmap.street.place import Place

ORIGIN = LatLon(lat=48.86, lon=2.341)


def place_with(*rings, tops=None, streets=()) -> Place:
    place = Place(frame=Frame(origin=ORIGIN), streets=list(streets))
    a, b, top, owner, ring = [], [], [], [], []
    for i, r in enumerate(rings):
        r = np.array(r, float)
        ring.append(np.tile([sum(map(len, a)), len(r)], (len(r), 1)))
        a.append(r)
        b.append(np.roll(r, -1, axis=0))
        top.append(np.full(len(r), tops[i] if tops else math.inf))
        owner.append(np.full(len(r), i))
    if rings:
        place.a, place.b, place.ring = np.vstack(a), np.vstack(b), np.vstack(ring)
        place.top, place.owner = np.concatenate(top), np.concatenate(owner)
    return place


def pano(place, x, y, name=None, heading=0.0, density=34, pano=True, day=1):
    return View(
        id=name or f"p{x},{y}",
        camera=Camera(
            position=place.world(np.array([x, y], float)),
            heading=heading,
            projection=Projection.EQUIRECTANGULAR if pano else Projection.PERSPECTIVE,
            hfov=360 if pano else 60,
        ),
        provenance=Provenance(
            source="test", license=License(id="CC0-1.0"), captured_at=datetime(2025, 5, day, tzinfo=UTC)
        ),
        extra={"density": density, "sequence": f"s{day}"},
    )


BLOCK = [(5, 0), (25, 0), (25, 20), (5, 20)]  # anticlockwise, east of the origin


def test_walls_block_and_the_target_wall_does_not():
    place = place_with(BLOCK, tops=[10])
    eye = np.array([0.0, 10.0])
    assert place.clear(eye, np.array([[5, 10, 3]]))[0]
    assert not place.clear(eye, np.array([[30, 10, 3]]))[0]
    assert place.clear(eye, np.array([[30, 10, 100]]))[0]  # over the roof
    assert place.clear(eye, np.zeros((0, 3))).shape == (0,)
    assert place.inside(np.array([[10, 10], [0, 10]])).tolist() == [True, False]
    assert place.wall_ahead(eye, 90)[0] == pytest.approx(5)
    assert place.wall_ahead(eye, 270) is None


def test_the_facade_is_the_one_facing_the_camera_and_reads_left_to_right():
    place = place_with(BLOCK)
    f = place.facade(np.array([6.0, 10.0]), np.array([[-5.0, 10.0]]))
    assert f.width == pytest.approx(20) and f.outward == pytest.approx([-1, 0])
    # Standing in the west and looking east, left is north.
    assert f.left[1] > f.right[1]


def test_pilasters_belong_to_the_facade_and_courtyards_do_not_count():
    ring = [(0, 0), (8, 0), (8, -0.4), (9, -0.4), (9, 0), (20, 0), (20, 15), (0, 15)]
    court = [(5, 5), (5, 10), (15, 10), (15, 5)]  # a hole runs clockwise
    place = place_with(ring, court)
    f = place.facade(np.array([10.0, 4.0]), np.array([[10.0, -8.0]]))
    assert f.width == pytest.approx(20) and f.outward == pytest.approx([0, -1])


def test_a_walk_looks_both_ways_and_reports_the_stretch_nobody_photographed():
    place = place_with()
    views = [pano(place, 0, y) for y in range(0, 41, 4)] + [pano(place, 0, y) for y in range(80, 101, 4)]
    line = np.array([[0.0, 0.0], [0.0, 100.0]])
    shots, holes = plan.walk_shots(plan.Viewpoints(views, place), place, line, 5, ("left", "right"))
    first = shots[:2]
    assert [s.facts["side"] for s in first] == ["left", "right"]
    assert [round(s.heading) for s in first] == [270, 90]
    ((sides, a, b),) = holes
    assert sides == "left and right" and 45 <= a <= 50 and 70 <= b <= 75
    left = [s.source.id for s in shots if s.facts["side"] == "left"]
    assert len(left) == len(set(left))  # no picture twice


def test_the_way_goes_around_a_building():
    place = place_with(BLOCK)
    ring = (
        [(0, y) for y in range(-6, 28, 6)]
        + [(x, -6) for x in range(6, 31, 6)]
        + [(30, y) for y in range(0, 28, 6)]
    )
    vp = plan.Viewpoints([pano(place, *p) for p in ring], place)
    line = plan.route(vp, place, np.array([0.0, 10.0]), np.array([30.0, 10.0]))
    assert not place.inside(line).any()
    assert np.linalg.norm(np.diff(line, axis=0), axis=1).sum() > 45


def test_sights_know_occlusion_side_and_resolution():
    house, kiosk = BLOCK, [(-6, 8), (-4, 8), (-4, 12), (-6, 12)]
    place = place_with(house, kiosk)
    vp = plan.Viewpoints(
        [pano(place, 0, 10, "front"), pano(place, -15, 10, "behind the kiosk"), pano(place, 35, 10, "back")]
        + [pano(place, 0, 10, "looks away", heading=270, pano=False)],
        place,
    )
    f = place.facade(np.array([5.0, 10.0]), vp.xy)
    seen = {vp.views[s.index].id: s for s in plan.sights(vp, place, f, 60)}
    assert set(seen) == {"front", "behind the kiosk"}
    assert seen["front"].visible == 1 and seen["behind the kiosk"].visible < 0.8
    assert seen["front"].px_per_m == pytest.approx(34 * 57.3 / 5, rel=0.01)


def test_selection_prefers_new_dates_over_more_of_the_same():
    place = place_with(BLOCK)
    many = [pano(place, 0, 9 + i * 0.4, f"a{i}", day=1) for i in range(8)]
    vp = plan.Viewpoints([*many, pano(place, -3, 10, "other day", density=16, day=2)], place)
    f = place.facade(np.array([5.0, 10.0]), vp.xy)
    best = plan.spread(vp, plan.sights(vp, place, f, 60), 3)
    assert "other day" in {vp.views[s.index].id for s in best}


def test_street_names_match_however_they_are_written():
    line = np.array([[0.0, 0.0], [50.0, 0.0]])
    place = place_with(
        streets=[
            ("Rue de l’Évêque", line),
            ("Rue de l’Évêque", line + [50, 0]),
            ("Rue de l'Arbre Sec", line + [0, 90]),
            ("Rue Saint-Honoré", line + [0, 200]),
            ("Rue du 4 Septembre", line + [0, 300]),
            ("Main Street", line + [0, 400]),
        ]
    )
    assert len(place.street("rue de l'eveque", np.zeros(2))) == 3
    for written, mapped in {
        "Rue de l'Arbre-Sec": "Rue de l'Arbre Sec",
        "RUE DE L’ARBRE SEC": "Rue de l'Arbre Sec",
        "r. St-Honore": "Rue Saint-Honoré",
        "Main St.": "Main Street",
        "Rue de l'Abre Sec": "Rue de l'Arbre Sec",  # one letter missing
    }.items():
        assert place.named(written) == mapped
    assert place.named("Rue du 8 Septembre") is None  # a different number is a different street
    with pytest.raises(AgentMapError, match="nearest names are Rue de l'Arbre Sec") as e:
        place.street("Rue de l'Arbre Vert", np.zeros(2))
    assert "Main Street" not in str(e.value)


def test_the_part_of_a_street_between_two_others():
    line = np.array([[0.0, 0.0], [300.0, 0.0]])
    place = place_with(
        streets=[
            ("Long Street", line),
            ("First Street", np.array([[50.0, -40.0], [50.0, 40.0]])),
            ("Second Street", np.array([[200.0, 10.0], [200.0, 90.0]])),
            ("Far Street", np.array([[0.0, 500.0], [90.0, 500.0]])),
        ]
    )
    a, b = (place.crossing(line, n) for n in ("First Street", "Second Street"))
    part = plan.between(line, b, a)
    assert part[0] == pytest.approx([200, 0], abs=5) and part[-1] == pytest.approx([50, 0], abs=5)
    assert place.crossing(line, "Far Street") is None


def test_many_points_at_once_land_where_the_frame_puts_them():
    place = place_with()
    lat, lon = np.array([48.861, 48.857, 48.86]), np.array([2.345, 2.335, 2.341])
    one = [place.xy(LatLon(lat=a, lon=b)) for a, b in zip(lat, lon, strict=True)]
    assert place.many_xy(lat, lon) == pytest.approx(np.array(one), abs=1e-4)


def test_a_camera_in_an_underpass_is_told_from_one_on_the_street_above():
    place = place_with()
    place.tunnels = [np.array([[0.0, 0.0], [0.0, 40.0]])]
    place.roads = [
        np.array([[0.0, 40.0], [0.0, 200.0]]),  # the ramp and what follows
        np.array([[15.0, -200.0], [15.0, 200.0]]),  # the frontage road
    ]
    spots = np.array([[1.0, 20], [1.0, 80], [1.0, 180], [14.0, 20], [300.0, 0]])
    below = place.below_street(spots)
    assert "in a mapped" in below[0] and "way down" in below[1] and below[2:] == [None] * 3


def test_a_building_is_framed_whole_from_far_enough_back():
    place = place_with([(20, -15), (40, -15), (40, 15), (20, 15)], tops=[20])
    near = plan.framing(place, 0, np.array([10.0, 0.0]))
    far = plan.framing(place, 0, np.array([-20.0, 0.0]))
    assert far.heading == pytest.approx(90, abs=1) and far.visible == 1
    assert near.needed > 100 > far.needed  # ten metres before it, it does not fit
    half = far.hfov / 2
    assert half > np.degrees(np.arctan(15 / 40))  # both ends
    assert far.pitch + half * 0.7 > np.degrees(np.arctan((20 - 2.5) / 40))  # and the roof
    vp = plan.Viewpoints([pano(place, x, 0, f"x{x}") for x in (12, 0, -20)], place)
    i, framed = plan.vantage(vp, place, 0)
    assert vp.views[i].id != "x12" and framed.needed <= 100


def test_a_building_behind_another_is_no_vantage():
    wall = [(10, -60), (12, -60), (12, 60), (10, 60)]
    place = place_with([(20, -15), (40, -15), (40, 15), (20, 15)], wall, tops=[10, 40])
    vp = plan.Viewpoints([pano(place, 0, 0)], place)
    assert plan.vantage(vp, place, 0) is None


def test_a_direction_stored_without_its_sign_is_put_right():
    from agentmap.street.sources.panoramax import direction

    assert direction(42949663.11) == (pytest.approx(350.15, abs=0.01), None)
    assert direction(42949663)[0] == pytest.approx(350, abs=0.1)
    assert direction(-9.85) == (pytest.approx(350.15), None) and direction(90) == (90, None)
    assert direction(None) == (None, None)
    heading, doubt = direction(4321.0)
    assert heading == 1 and "4321" in doubt


def test_very_many_pictures_are_thinned_evenly_and_drives_stay_whole(monkeypatch):
    from agentmap.street.sources import base

    monkeypatch.setattr(base, "MANY", 400)
    # Ten drives along the same 500 m, a picture a metre; the first has the finest panoramas.
    drive, k = np.divmod(np.arange(5000), 500)
    lat, lon = 48.86 + k / 111_320, np.full(5000, 2.341)
    pano, density = drive < 5, np.where(drive == 0, 30.0, 10.0)
    keep = base.thinned(lat, lon, np.zeros(5000), pano, drive, density)
    assert keep.sum() == 400
    assert keep[drive == 0].sum() >= 99 and not keep[drive >= 5].any()
    first = k[keep & (drive == 0)]
    assert np.diff(first).max() <= 10  # nowhere a hole
    monkeypatch.setattr(base, "MANY", 5000)
    assert base.thinned(lat, lon, np.zeros(5000), pano, drive, density).all()


def test_a_tower_shows_above_the_houses_before_it():
    def behind(tower):
        near, far = [(-5, 10), (5, 10), (5, 20), (-5, 20)], [(-5, 60), (5, 60), (5, 70), (-5, 70)]
        return plan.rises(place_with(near, far, tops=[10, tower]), 1, np.zeros(2))

    assert behind(80) == 80
    assert behind(12) is None
    assert behind(np.inf) == np.inf  # not mapped


def _against_every_wall(place, eye, targets, eye_height=2.5, slack=1.0):
    """`Place.clear` wall by wall, without leaving any out."""
    seen = []
    for *xy, height in targets:
        d = np.array(xy) - eye
        length, free = np.linalg.norm(d), True
        for a, b, top in zip(place.a, place.b, place.top, strict=True):
            s, q = b - a, a - eye
            cross = d[0] * s[1] - d[1] * s[0]
            if cross == 0:
                continue
            t, u = (q[0] * s[1] - q[1] * s[0]) / cross, (q[0] * d[1] - q[1] * d[0]) / cross
            if 0 < t and t * length < length - slack and 0 <= u <= 1:
                free &= not eye_height + t * (height - eye_height) < top
        seen.append(free)
    return np.array(seen)


@pytest.mark.parametrize("gap", [0, 60], ids=["dense streets", "around a square"])
def test_sight_is_the_same_as_against_every_wall(gap):
    rng = np.random.default_rng(3)
    corners = [
        (x, y, rng.uniform(5, 8), 9)
        for x in range(-60, 60, 8)
        for y in range(-60, 60, 15)
        if max(abs(x + 4), abs(y + 4)) > gap / 2
    ]
    rings = [[(x, y), (x + w, y), (x + w, y + d), (x, y + d)] for x, y, w, d in corners]
    place = place_with(*rings, tops=rng.choice([4, 9, 15, np.inf], len(rings)).tolist())
    blocked = 0
    for reach in (3, 15, 60, 90):
        for _ in range(2):
            eye = rng.uniform(-20, 20, 2)
            targets = np.column_stack([eye + rng.uniform(-reach, reach, (50, 2)), rng.uniform(0, 20, 50)])
            seen = place.clear(eye, targets)
            assert (seen == _against_every_wall(place, eye, targets)).all()
            blocked += (~seen).sum()
    assert 40 < blocked < 360


def test_a_wall_that_only_touches_the_line_with_its_end_counts():
    # Lines along the axes, so that the box around eye and target has no width; the wall ends on them from either side.
    for wall in ([[0, 10], [5, 10]], [[-5, 10], [0, 10]], [[0, 10], [0.1, 40]]):
        for turned in (False, True):
            a, b = (np.array([p[::-1] if turned else p], float) + 0.1 for p in wall)
            place = Place(frame=Frame(origin=ORIGIN), a=a, b=b, top=np.array([9.0]))
            eye, target = np.array([0.1, 0.1]), np.array([[20.1, 0.1, 3] if turned else [0.1, 20.1, 3]])
            assert place.clear(eye, target).tolist() == _against_every_wall(place, eye, target).tolist() == [False]
    assert place.clear(eye, np.zeros((0, 3))).tolist() == []
