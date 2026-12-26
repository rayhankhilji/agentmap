"""The fronts of a street: which walls count, from where they are seen, and how they are drawn."""

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw
from test_plan import pano, place_with

from agentmap.core import Workspace
from agentmap.street import facades, plan
from agentmap.street.place import Facade

LINE = np.array([[0.0, 0.0], [0.0, 60.0]])  # northwards


def house(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def test_fronts_come_in_order_on_their_side_and_only_the_first_row_counts():
    place = place_with(
        house(8, 5, 18, 15),
        house(8, 15, 18, 40),
        house(20, 5, 28, 15),  # behind the first
        house(-18, 20, -8, 30),
        tops=[10, 12, 30, 9],
    )
    found = facades.along(place, LINE)
    assert [(w.side, w.from_m, w.to_m) for w in found] == [
        ("left", 20, 30),
        ("right", 5, 15),
        ("right", 15, 40),
    ]
    assert found[0].facade.facing == pytest.approx(270) and found[1].facade.facing == pytest.approx(90)
    pieces = found[2].pieces
    assert len(pieces) == 2 and sum(p.width for p in pieces) == pytest.approx(25)
    assert pieces[0].right == pytest.approx(pieces[1].left)


def test_cameras_stand_in_front_and_apart():
    place = place_with(house(8, 5, 18, 15), tops=[10])
    vp = plan.Viewpoints([pano(place, 0, y, f"p{y}") for y in range(0, 41)], place)
    chosen = facades.cameras(vp, place, facades.along(place, LINE)[0].facade)
    at = [vp.xy[s.index][1] for s in chosen]
    assert at[0] == pytest.approx(10, abs=1.5) and len(at) == 4
    assert min(abs(a - b) for i, a in enumerate(at) for b in at[:i]) > 3


def drawn(lean=0.0, sky=200):
    image = Image.new("RGB", (600, 1200), (170, 150, 130))
    draw = ImageDraw.Draw(image)
    for y in range(100, 1300, 90):
        for x in range(30, 600, 95):
            draw.rectangle((x, y, x + 45, y + 55), fill=(50, 55, 60))
        draw.rectangle((0, y + 70, 600, y + 74), fill=(230, 225, 215))
    image = image.rotate(-lean, resample=Image.Resampling.BICUBIC, fillcolor=(170, 150, 130))
    ImageDraw.Draw(image).rectangle((0, 0, 600, sky), fill=(215, 225, 240))
    return image


@pytest.mark.parametrize("lean", [0, 5, -8])
def test_a_leaning_house_is_measured(lean):
    assert facades.slant(drawn(lean)) == pytest.approx(lean, abs=1)


def test_the_roof_line_is_in_the_picture_if_there_is_sky():
    rows, roof = facades.skyline(drawn(sky=200), 100)
    assert roof and rows == pytest.approx(200, abs=25)
    assert facades.skyline(drawn(sky=0).crop((0, 105, 600, 1200)), 100)[1] is False


def test_wires_and_poles_are_not_the_roof_line():
    image = drawn(sky=700)
    draw = ImageDraw.Draw(image)
    draw.line((0, 100, 600, 180), fill=(40, 40, 40), width=5)
    draw.line((300, 0, 300, 700), fill=(60, 60, 60), width=20)
    assert facades.skyline(image, 100)[0] == pytest.approx(700, abs=25)


def test_deep_blue_and_the_unseen_zenith_are_sky():
    image = drawn(sky=700)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 600, 700), fill=(35, 75, 150))
    assert facades.skyline(image, 100)[0] == pytest.approx(700, abs=25)
    draw.rectangle((0, 0, 600, 300), fill=(4, 4, 6))
    assert facades.skyline(image, 100)[0] == pytest.approx(700, abs=25)


def test_a_wall_partly_behind_another_is_shown_where_it_is_free():
    near, far = house(6, 0, 16, 20), house(9, 10, 19, 40)
    place = place_with(near, far, tops=[10, 10])
    found = facades.along(place, np.array([[0.0, 0.0], [0.0, 40.0]]))
    spans = sorted((w.from_m, w.to_m) for w in found if w.side == "right")
    assert spans[0] == pytest.approx((0, 20), abs=0.6) and spans[1] == pytest.approx((20, 40), abs=0.6)
    late = max(found, key=lambda w: w.from_m)
    assert sorted((late.facade.left[1], late.facade.right[1])) == pytest.approx([20, 40], abs=0.6)


def test_a_picture_is_refused_with_the_reason():
    def told(**extra):
        return facades.fault(SimpleNamespace(extra=extra))

    sure = {"agree": 0.7, "clear": 0.5}
    assert told(slant=0.0, plumb=0.0, levelled=sure, seen_height_m=9)[0] < facades.FAULT
    assert told(slant=5.0, plumb=0.0, levelled=sure)[0] >= facades.WORST
    assert "upright" in told(slant=0.0, plumb=-6.0, levelled=sure)[1]
    assert "as high as a house" in told(slant=0.0, levelled=sure, seen_height_m=1.5)[1]
    assert told(slant=None, plumb=None, levelled={"agree": 0.28, "clear": 0.37})[0] >= facades.WORST


def test_a_flat_picture_says_where_in_it_the_front_is():
    place = place_with(house(8, 5, 18, 15), tops=[10])
    front = facades.along(place, LINE)[0].facade
    view = pano(place, 0, 10, "flat", heading=90, pano=False)
    shot = facades.aside(plan.Viewpoints([view], place), place, front, "x")
    a, b = shot.facts["part"]
    assert 0 <= a < 0.5 < b <= 1 and a + b == pytest.approx(1, abs=0.05)
    away = pano(place, 0, 10, "away", heading=270, pano=False)
    assert facades.aside(plan.Viewpoints([away], place), place, front, "x") is None


def test_one_gap_names_all_fronts_with_the_same_reason():
    fs = [SimpleNamespace(number=i, at=None) for i in range(3)]
    gaps = facades.missing([(fs[0], "far", ""), (fs[1], "lorry", "1 of 2 parts"), (fs[2], "far", "")])
    assert [g.what for g in gaps] == ["2 fronts: 0, 2", "front 1 (1 of 2 parts)"]


def test_pictures_that_differ_are_preferred_to_copies():
    place = place_with()
    same = [pano(place, 0, i * 0.1, f"a{i}") for i in range(50)]
    other = [pano(place, 40, 0, "far"), pano(place, 0, 0, "east", heading=90, pano=False)]
    views = [*same, *other]
    xy = np.array([place.xy(v.camera.position) for v in views])
    assert {views[i].id for i in plan.varied(xy, views, 3)} == {"a0", "far", "east"}


def test_a_point_inside_a_house_means_that_house():
    # The neighbour's front is nearer to the point than the own one.
    own, neighbour = [(8, 0), (30, 0), (30, 5), (8, 5)], [(8, 5.2), (30, 5.2), (30, 20), (8, 20)]
    place = place_with(own, neighbour, tops=[10, 10])
    eyes = np.array([[0.0, y] for y in range(-5, 26, 2)])
    front = place.facade(np.array([24.0, 4.0]), eyes)
    assert sorted((front.left[1], front.right[1])) == pytest.approx([0, 5], abs=0.1)


def test_brightness_is_evened_without_changing_the_colour():
    dark = Image.new("RGB", (300, 600), (60, 50, 40))
    lit = np.asarray(facades._evened(dark, 50), float)[300, 150]
    assert lit.mean() > 65 and lit / lit.mean() == pytest.approx(np.array([60, 50, 40]) / 50, abs=0.03)
    bright = Image.new("RGB", (300, 600), (200, 190, 180))
    assert facades._evened(bright, 50) is bright


def test_side_streets_are_named_on_the_side_they_leave():
    place = place_with()
    place.streets = [
        ("Main", np.array([[0.0, 0.0], [0.0, 60.0]])),
        ("Lane", np.array([[0.0, 30.0], [40.0, 30.0]])),
    ]
    right = place.leaving(place.streets[0][1], "right", "Main")
    assert {n for _, n in right} == {"Lane"} and right[0][0] == pytest.approx(30, abs=1)
    assert place.leaving(place.streets[0][1], "left", "Main") == []


def test_a_wall_in_a_bend_takes_no_more_of_the_street_than_its_width():
    # The street runs round a house on three sides, so the ends of its front are nearest to far parts of the way.
    place = place_with([(0, 0), (20, 0), (20, 20), (0, 20)], tops=[10])
    line = np.array([[-6.0, 40.0], [-6.0, -8.0], [26.0, -8.0], [26.0, 40.0]])
    for w in facades.along(place, line):
        assert w.to_m - w.from_m <= 1.2 * w.facade.width + 0.1


def test_names_are_written_with_letters_the_font_has(monkeypatch):
    from agentmap.street import sheet

    monkeypatch.setattr(sheet, "_font", lambda _: SimpleNamespace(getname=lambda: ("Aileron", "Regular")))
    assert sheet.plain("Boulevard Frédéric") == "Boulevard Frederic"
    monkeypatch.setattr(sheet, "_font", lambda _: SimpleNamespace(getname=lambda: ("DejaVu Sans", "Book")))
    assert sheet.plain("Boulevard Fre\u0301de\u0301ric") == "Boulevard Frédéric"


def test_a_hedge_is_told_from_a_wall():
    rng = np.random.default_rng(1)
    leaves = Image.fromarray(rng.integers(20, 160, (75, 75, 3), np.uint8)).resize((300, 300))
    picture = Image.new("RGB", (300, 500), (120, 180, 250))
    hedge = picture.copy()
    hedge.paste(leaves, (0, 200))
    assert facades.leafy(hedge, 0.03) > 0.6
    wall = picture.copy()
    wall.paste((150, 120, 100), (0, 120, 300, 500))
    for x in range(20, 280, 60):
        for y in range(150, 440, 70):
            wall.paste((30, 30, 40), (x, y, x + 30, y + 45))
    assert facades.leafy(wall, 0.03) < 0.1


def test_fronts_get_their_building_and_the_others_are_named():
    from agentmap.street.models import Front

    # Two houses face the way along x = 0; a third stands at an angle to it.
    place = place_with(
        [(4, 0), (14, 0), (14, 10), (4, 10)],
        [(4, 10), (14, 10), (14, 20), (4, 20)],
        [(5, 24), (12, 20.5), (14, 25), (7, 28)],
        tops=[10, 10, 10],
    )
    height = SimpleNamespace(
        value=12.34, error=2.0, evidence=SimpleNamespace(value="derived"), method="4 floors"
    )
    buildings = [SimpleNamespace(id=f"house {n}", height=height if n == 0 else None) for n in range(3)]
    at = {n: place.world(np.array([4.0, 5.0 + 10 * n])) for n in (0, 1)}
    fronts = [
        Front(number=n, side="right", from_m=10 * n, to_m=10 * n + 10, at=at[n], facing=90, width_m=10)
        for n in (0, 1)
    ]
    line = np.array([[0.0, 0.0], [0.0, 40.0]])
    gaps = facades.name_buildings(fronts, place, line, buildings)
    assert [f.building for f in fronts] == ["house 0", "house 1"]
    assert fronts[0].height_m == 12.3 and fronts[0].height_from == "derived: 4 floors, ± 2.0 m"
    assert fronts[1].height_from is None
    assert len(gaps) == 1 and "house 2" in gaps[0].what


def test_a_side_broken_up_by_buttresses_is_still_a_side():
    teeth = [(x + dx, y) for x in range(0, 40, 4) for dx, y in ((0, 0), (1, 0), (1, -2), (3, -2), (3, 0))]
    place = place_with([*teeth, (40, 0), (40, 20), (0, 20)], tops=[15])
    sides = place.sides(np.array([20.0, 10.0]))
    assert sorted(s.facing % 360 for s in sides) == pytest.approx([0, 90, 180, 270], abs=4)
    south = next(s for s in sides if s.outward[1] < -0.9)
    assert not south.flat and south.width == pytest.approx(40, abs=0.5) and south.outward[1] < -0.99


def test_nearly_white_walls_are_drawn_apart_but_white_stays_white():
    tones = np.repeat(np.array([[120, 200, 225, 240, 255]], np.uint8), 200, 0).repeat(40, 1)
    image = Image.fromarray(np.stack([tones] * 3, 2))
    before, after = (np.asarray(i, int)[-1, ::40, 0] for i in (image, facades._evened(image, 20)))
    assert after[-1] == 255 and after[0] >= 115
    assert after[3] - after[1] > before[3] - before[1] and (np.diff(after) > 0).all()


def test_a_view_from_the_side_holds_the_front_from_the_ground_up():
    def aside(width, *spots):
        place = place_with([(0, 0), (0, -10), (width, -10), (width, 0)], tops=[12])
        front = Facade(np.array([float(width), 0.0]), np.array([0.0, 0.0]), 12.0)
        vp = plan.Viewpoints([pano(place, x, y, f"p{x}") for x, y in spots], place)
        return facades.aside(vp, place, front, "000-aside")

    shot = aside(12, (20, 12))
    assert shot and shot.hfov < 101
    half = np.degrees(np.arctan(np.tan(np.radians(shot.hfov / 2)) * 0.75))
    assert shot.pitch - half < -np.degrees(np.arctan(2.5 / 14)) and shot.pitch + half > 10
    assert aside(45, (20, 5)) is None  # forty-five metres of wall from five metres: one balcony


def test_plants_are_told_by_their_colour():
    leaves, stone = (Image.new("RGB", (300, 300), c) for c in ((40, 75, 30), (170, 160, 150)))
    assert facades.green(leaves) > 0.9 and facades.green(stone) == 0
    x = {"slant": 0, "plumb": 0, "levelled": {"clear": 0.2, "agree": 0.9}, "seen_height_m": 9}
    assert facades.fault(SimpleNamespace(extra=x | {"green": 0.65}))[0] >= facades.WORST
    assert facades.fault(SimpleNamespace(extra=x | {"green": 0.27}))[0] < facades.WORST


def test_a_side_view_of_pavement_is_not_a_front(tmp_path, monkeypatch):
    ws = Workspace(tmp_path)
    path = ws.write("street", "x.jpg", b"")
    Image.new("RGB", (400, 300)).save(ws.path(path))
    view = SimpleNamespace(path=path, extra={"part": (0.2, 0.8)})
    monkeypatch.setattr(facades.seen, "available", lambda: True)
    for upper, good in (("wall", True), ("other", False)):
        monkeypatch.setattr(
            facades.seen,
            "kinds",
            lambda cells, u=upper: [u] * (len(cells) * 2 // 3) + ["other"] * (len(cells) // 3),
        )
        assert facades.mostly_wall(ws, view) is good


def test_a_picture_without_a_wall_is_no_front(tmp_path, monkeypatch):
    ws = Workspace(tmp_path)
    path = ws.write("street", "x.jpg", b"")
    Image.new("RGB", (400, 400), (150, 140, 130)).save(ws.path(path))
    monkeypatch.setattr(facades.seen, "available", lambda: True)
    monkeypatch.setattr(facades, "slant", lambda im: 0)

    def judged(*rows, high=10):
        """`rows`: the share of wall in each row of pieces, from the pavement up."""
        left = list(rows)
        monkeypatch.setattr(facades, "skyline", lambda im, metre: (400 - round((high + 1) * metre), True))

        def kinds(cells, sure=0.0):
            if sure:
                return ["other"] * len(cells)
            half, out = len(cells) // 2, []
            for _ in range(2):
                walls = round(left.pop(0) * half)
                out += ["wall"] * walls + ["vehicle"] * (half - walls)
            return out

        monkeypatch.setattr(facades.seen, "kinds", kinds)
        x = {"metres_per_pixel": 0.025, "levelled": {"clear": 0.2, "agree": 0.9}}
        view = SimpleNamespace(id="a", path=path, extra=x)
        facades.judge(ws, [view])
        grade, why = facades.fault(view)
        return why if grade >= facades.WORST else None, left

    assert judged(1, 1, 9, 9) == (None, [9, 9])  # the upper rows are not looked at in vain
    assert judged(0, 0.2, 1, 1)[0] is None  # a shop front below a wall
    assert judged(0, 0.2, 0, 0)[0] == facades.BARE
    assert judged(0.2, 0.2, 0, 0, high=22)[0] is None


def test_a_front_is_kept_with_more_of_its_neighbours_than_the_preview_shows(tmp_path):
    ws, px = Workspace(tmp_path), 0.02
    shown = plan.beside(4.0)
    assert shown == 0.6 and plan.beside(20.0) == pytest.approx(0.8)
    view = pano(place_with([]), 0, 0)
    view.path = ws.write("street", "p.jpg", b"")
    view.width, view.height = 260, 300
    view.extra["metres_per_pixel"] = px
    Image.new("RGB", (260, 300), (120, 110, 100)).save(ws.path(view.path))  # 4 m of wall, 60 cm on each side
    path, _, wide, more = facades.join(ws, [view], [4.0], "f")
    assert Image.open(ws.path(wide)).width == 260 and more == pytest.approx((0.44, 0.44), abs=0.02)
    assert Image.open(ws.path(path)).width == pytest.approx(4.0 * 1.08 / px, abs=2)
