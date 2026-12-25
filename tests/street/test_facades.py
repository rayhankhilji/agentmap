"""The fronts of a street: which walls count, from where they are seen, and how they are drawn."""

import numpy as np
import pytest
from PIL import Image, ImageDraw
from test_plan import pano, place_with

from agentmap.street import facades, plan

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
    assert at[0] == pytest.approx(10, abs=1.5) and len(at) == 3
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
    rows, roof = facades._sky(drawn(sky=200), 100)
    assert roof and rows == pytest.approx(201, abs=4)
    assert facades._sky(drawn(sky=0).crop((0, 105, 600, 1200)), 100)[1] is False


def test_pictures_that_differ_are_preferred_to_copies():
    place = place_with()
    same = [pano(place, 0, i * 0.1, f"a{i}") for i in range(50)]
    other = [pano(place, 40, 0, "far"), pano(place, 0, 0, "east", heading=90, pano=False)]
    views = [*same, *other]
    xy = np.array([place.xy(v.camera.position) for v in views])
    assert {views[i].id for i in plan.varied(xy, views, 3)} == {"a0", "far", "east"}
