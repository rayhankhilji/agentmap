"""Both sides of every street in an area: which few pictures show the most of them, decided before any download."""

from __future__ import annotations

import csv
import io
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from agentmap.core import LatLon

from . import plan
from .place import Place, joined
from .shots import Shot

NOT_STREETS = {
    "footway",
    "steps",
    "cycleway",
    "path",
    "sidewalk",
    "crosswalk",
    "corridor",
    "platform",
    "bridleway",
}
STEP = 10.0  # metres of street per piece
WALL = 25.0  # how far from the centreline a building still belongs to the street
ASIDE = 8.0  # where a side is looked at if there is none
REACH = 35.0
WORTH = 0.3  # what another picture has to add; a piece shown squarely and sharply counts 1


@dataclass
class Piece:
    """Ten metres of one side of a street."""

    street: int
    side: str
    from_m: float
    to_m: float
    target: np.ndarray  # the wall, or a point beside the road
    normal: np.ndarray  # from there towards the street
    building: int | None
    options: list[tuple[float, int, float, float, float]] = field(
        default_factory=list
    )  # quality, picture, metres, angle to the wall, and off the middle of the picture as a share of its half width


@dataclass
class Way:
    name: str
    line: np.ndarray


def surroundings(center: LatLon, radius_m: float) -> tuple[Place, list[Way], list]:
    """Ground's map as a `Place`, its streets with their pieces joined, and its buildings in the order of owners."""
    from agentmap.ground import around

    found = around(center, radius_m + 40)
    place = Place(frame=found.frame)
    a, b, top, owner, ring = [], [], [], [], []
    for n, building in enumerate(found.buildings):
        corners = place.many_xy(*np.array(building.ring, float).T)
        x, y = corners.T
        if (x * np.roll(y, -1) - y * np.roll(x, -1)).sum() < 0:
            corners = corners[::-1]
        first = sum(map(len, a))
        a.append(corners)
        b.append(np.roll(corners, -1, axis=0))
        value = building.height.value if building.height else None
        top.append(np.full(len(corners), value or math.inf))
        owner.append(np.full(len(corners), n))
        ring.append(np.tile([first, len(corners)], (len(corners), 1)))
    if a:
        place.a, place.b, place.ring = np.vstack(a), np.vstack(b), np.vstack(ring)
        place.top, place.owner = np.concatenate(top), np.concatenate(owner)
    named: dict[str, list[np.ndarray]] = {}
    ways: list[Way] = []
    for s in found.streets:
        if s.kind in NOT_STREETS or len(s.line) < 2:
            continue
        if s.name:
            named.setdefault(s.name, []).append(np.array(s.line, float))
        else:
            ways.append(Way("", np.array(s.line, float)))
    for name, lines in named.items():
        ways += [Way(name, line) for line in joined(lines)]
    ways.sort(key=lambda w: (not w.name, w.name, float(np.linalg.norm(w.line, axis=1).min())))
    count = 0
    for w in ways:
        if not w.name:
            count += 1
            w.name = f"unnamed {count}"
    return place, ways, found.buildings


def pieces(place: Place, ways: Sequence[Way], radius: float) -> list[Piece]:
    out = []
    for n, w in enumerate(ways):
        length = float(np.linalg.norm(np.diff(w.line, axis=0), axis=1).sum())
        for s in plan.steps(w.line, STEP / 2)[1::2]:
            if np.linalg.norm(s.point) > radius:
                continue
            for side, turn in (("left", -90), ("right", 90)):
                heading = s.heading + turn
                away = np.array([math.sin(math.radians(heading)), math.cos(math.radians(heading))])
                hit = place.wall_ahead(s.point, heading, WALL)
                far, building = (hit[0], int(place.owner[hit[1]])) if hit else (ASIDE, None)
                normal = -away
                if hit:
                    along = place.b[hit[1]] - place.a[hit[1]]
                    normal = np.array([along[1], -along[0]]) / max(float(np.linalg.norm(along)), 1e-9)
                    normal = -away if normal @ away > -0.3 else normal
                end = min(s.at_m + STEP / 2, length)
                out.append(Piece(n, side, s.at_m - STEP / 2, end, s.point + far * away, normal, building))
    return out


def thin(vp: plan.Viewpoints) -> np.ndarray:
    """One picture per four metres and direction: the best of many at the same spot."""
    turned = np.where(vp.pano, -1, (vp.heading // 45).astype(int))
    keys = np.column_stack([np.round(vp.xy / 4).astype(int), turned])
    order = np.argsort(vp.cost(), kind="stable")
    _, first = np.unique(keys[order], axis=0, return_index=True)
    chosen = order[first]
    return chosen[vp.outside[chosen]]


def match(vp: plan.Viewpoints, place: Place, all_pieces: Sequence[Piece]) -> None:
    """Fill in, for every piece, the pictures that show it and how well."""
    if not len(vp) or not all_pieces:
        return
    targets = np.array([p.target for p in all_pieces])
    normals = np.array([p.normal for p in all_pieces])
    newest = vp.year.max()
    for i in thin(vp):
        toward = targets - vp.xy[i]
        away = np.linalg.norm(toward, axis=1)
        near = np.flatnonzero((away > 2.5) & (away < REACH))
        aside = np.zeros(len(targets))
        if not vp.pano[i]:
            aside = plan.turn(plan.heading_of(toward), vp.heading[i]) / (vp.hfov[i] / 2)
            near = near[aside[near] < 0.9]
        if not len(near):
            continue
        square = -(toward[near] * normals[near]).sum(1) / away[near]
        near, square = near[square > 0.1], square[square > 0.1]
        near_targets = np.column_stack([targets[near], np.full(len(near), 3.0)])
        seen = place.clear(vp.xy[i], near_targets, slack=1.5) if len(near) else []
        doubt = 0.6 if (vp.views[i].extra.get("heading_error_deg") or 0) > 45 else 1.0
        age = 0.5 ** ((newest - vp.year[i]) / 15)
        for k, sees, s in zip(near, seen, square, strict=True):
            if sees:
                px = vp.density[i] * 57.3 / away[k]
                detail = min(1.0, math.log2(1 + px / 10) / 4)
                value = detail * (0.25 + 0.75 * s) * doubt * age * (1 - 0.5 * float(aside[k]))
                angle = math.degrees(math.acos(min(1.0, s)))
                all_pieces[k].options.append((float(value), int(i), float(away[k]), angle, float(aside[k])))


def choose(all_pieces: Sequence[Piece], limit: int) -> dict[int, tuple[int, float, float, float]]:
    """For each piece that any picture shows: (picture, metres, angle, off the middle), from as few pictures as do well.

    Greedy: always the picture that adds most to what the ones before it show.
    """
    shows: dict[int, list[tuple[int, float, float, float, float]]] = {}
    for k, p in enumerate(all_pieces):
        for value, i, *how in p.options:
            shows.setdefault(i, []).append((k, value, *how))
    best = np.zeros(len(all_pieces))
    result: dict[int, tuple[int, float, float, float]] = {}
    gain = {i: sum(v for _, v, *_ in rows) for i, rows in shows.items()}
    taken = 0
    while gain and taken < limit:
        i = max(gain, key=gain.get)
        now = sum(max(0.0, v - best[k]) for k, v, *_ in shows[i])
        fresh = any(best[k] == 0 for k, *_ in shows[i])
        if now < gain[i] - 1e-9:
            gain[i] = now  # gains only shrink; look again whether it is still the best
            continue
        del gain[i]
        if now < WORTH and not fresh:  # the last picture of a piece is worth having however poor
            continue
        taken += 1
        for k, value, *how in shows[i]:
            if value > best[k]:
                best[k] = value
                result[k] = i, *how
    return result


def label(piece: Piece, away: float, angle: float, aside: float) -> str:
    """What a picture is for this piece. A front is one that a person would say they see, not glimpse in passing."""
    if piece.building is None:
        return "no building"
    return "front" if angle <= 45 and aside <= 0.5 and away <= 30 else "partly"


def shots(
    vp: plan.Viewpoints, place: Place, ways: Sequence[Way], all_pieces: Sequence[Piece], chosen: dict
) -> list[tuple[Shot, list[int]]]:
    """One view per panorama, street and side, aimed at the pieces it is to show, and one of each flat picture.

    In order of street, side, metres.
    """
    groups: dict[tuple[int, int, str], list[int]] = {}
    for k in sorted(chosen):
        i = chosen[k][0]
        towards = (all_pieces[k].street, all_pieces[k].side) if vp.pano[i] else ()
        groups.setdefault((i, *towards), []).append(k)
    out = []
    for (i, *_), members in groups.items():
        street, side = all_pieces[members[0]].street, all_pieces[members[0]].side
        mine = [all_pieces[k] for k in members]
        toward = np.array([p.target for p in mine]) - vp.xy[i]
        away = np.linalg.norm(toward, axis=1)
        ways_to = plan.heading_of(toward)
        middle = float(np.degrees(np.angle(np.exp(1j * np.radians(ways_to)).mean())))
        # Five metres of wall to either side of each target.
        half = float((plan.turn(ways_to, middle) + np.degrees(np.arctan(5 / away))).max())
        view, name = vp.views[i], f"{ways[street].name}_{side}_{mine[0].from_m:04.0f}m"
        name = "".join(c if c.isalnum() or c in "_-" else "-" for c in name)
        if vp.pano[i]:
            owners = [p.building for p in mine if p.building is not None]
            tops = [place.top[place.owner == o].max() for o in owners]
            height = min([t for t in tops if math.isfinite(t)], default=9.0)
            pitch = math.degrees(math.atan2(min(height, 15.0) - 2.5, float(away.min()))) / 2
            hfov = min(max(2 * half, 60.0), 105.0)
            shot = Shot(view, name, middle % 360, round(min(max(pitch, 2.0), 25.0), 1), hfov, 1000, 750)
        else:
            shot = Shot(view, name, width=1200)
        out.append((street, side, mine[0].from_m, shot, members))
    out.sort(key=lambda t: t[:3])
    return [(shot, members) for *_, shot, members in out]


def table(rows: Sequence[dict]) -> bytes:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode("utf-8")
