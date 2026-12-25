"""Both sides of every street: which pictures are chosen for which piece, before any is downloaded."""

import csv
import io
from types import SimpleNamespace

import numpy as np
import pytest
from test_plan import pano, place_with

from agentmap.street import district, plan

EAST = [(8, 0), (20, 0), (20, 60), (8, 60)]
WAY = district.Way("Test Street", np.array([[0.0, 0.0], [0.0, 60.0]]))


def planned(views, limit=100, way=WAY):
    place = place_with(EAST, tops=[12])
    parts = district.pieces(place, [way], 200)
    vp = plan.Viewpoints(views(place), place)
    district.match(vp, place, parts)
    return place, vp, parts, district.choose(parts, limit)


def test_a_street_is_cut_into_pieces_with_two_sides():
    _, _, parts, chosen = planned(lambda place: [])
    assert len(parts) == 12 and not chosen
    assert {(p.side, p.building) for p in parts} == {("left", None), ("right", 0)}
    right = next(p for p in parts if p.side == "right")
    assert right.target == pytest.approx([8, 5], abs=0.1) and right.normal == pytest.approx([-1, 0], abs=0.01)


def test_few_panoramas_do_for_many_pieces():
    _, vp, parts, chosen = planned(lambda place: [pano(place, 0, y, f"p{y}") for y in range(0, 61, 5)])
    assert len(chosen) == len(parts)
    assert len({i for i, *_ in chosen.values()}) < len(vp)
    one = planned(lambda place: [pano(place, 0, y, f"p{y}") for y in range(0, 61, 5)], limit=1)[3]
    assert len({i for i, *_ in one.values()}) == 1 and len(one) > 2


def test_a_flat_picture_shows_only_what_it_looks_at_and_a_wall_hides_what_is_behind():
    _, _, parts, chosen = planned(lambda place: [pano(place, -4, 25, heading=90, pano=False)])
    assert chosen and {parts[k].side for k in chosen} == {"right"}
    behind = planned(lambda place: [pano(place, 24, 25)])[3]
    assert not behind


def test_each_view_is_aimed_at_what_it_was_chosen_for():
    place, vp, parts, chosen = planned(lambda place: [pano(place, 0, 25)])
    shots = district.shots(vp, place, [WAY], parts, chosen)
    assert sorted(k for _, members in shots for k in members) == sorted(chosen)
    heading = {parts[members[0]].side: shot.heading for shot, members in shots}
    assert heading["right"] == pytest.approx(90, abs=25) and heading["left"] == pytest.approx(270, abs=25)


def test_the_index_is_a_plain_table():
    rows = [{"street": "Rue de l’Évêque, haut", "label": "front"}, {"street": "x", "label": "none"}]
    assert list(csv.DictReader(io.StringIO(district.table(rows).decode()))) == rows


def test_a_flat_picture_is_made_once_whatever_it_shows():
    place, vp, parts, chosen = planned(lambda place: [pano(place, 0, 2, heading=0, pano=False)])
    shots = district.shots(vp, place, [WAY], parts, chosen)
    assert len(shots) == 1 and sorted(shots[0][1]) == sorted(chosen) and len(chosen) > 1


def test_a_house_in_passing_is_not_a_front():
    house, open_side = (SimpleNamespace(building=b) for b in (0, None))
    assert district.label(house, 10, 20, 0.1) == "front"
    assert district.label(house, 10, 70, 0.1) == "partly"  # along the street
    assert district.label(house, 10, 20, 0.8) == "partly"  # at the edge of the picture
    assert district.label(open_side, 10, 20, 0.1) == "no building"
