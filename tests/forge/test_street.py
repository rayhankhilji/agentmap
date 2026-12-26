"""A made-up street of three houses, photographed by a camera that stood lower, and further aside, than recorded."""

import math
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from agentmap.core import (
    AgentMapError,
    Camera,
    Evidence,
    Frame,
    Gap,
    LatLon,
    License,
    Provenance,
    View,
    Workspace,
)
from agentmap.forge.above import Laid
from agentmap.forge.geo import Geo, Part
from agentmap.forge.load import load_glb
from agentmap.forge.paving import Paved
from agentmap.forge.scene import Fact, Material, Node
from agentmap.forge.street import _stretch, _whole_way, credits, photographed, save, street
from agentmap.ground.model import Building, Polygon, Quantity, Raster, Road
from agentmap.ground.model import Scene as Survey
from agentmap.street.models import Front, Fronts

CENTER = LatLon(lat=50, lon=3)
PX = 0.02
RIDGE, EAVES = 13.0, 9.0
FOOT = 1.8  # metres of pavement in the pictures, where 1.0 is assumed


def made(name, licence="etalab-2.0", share=False):
    return Provenance(
        source=name,
        url=f"https://example.org/{name}",
        license=License(id=licence, attribution=name, share_alike=share),
    )


def wall(x0, x1, top, aside=0.0):
    """The wall from x0 to x1 as `fronts` would draw it, 4 % wider: one painted street, seen `aside` metres off."""
    width = x1 - x0
    x = x0 - 0.04 * width + aside + PX * np.arange(round(1.08 * width / PX))
    y = (top + FOOT + 1.0) - PX * np.arange(round((top + FOOT + 1.0) / PX)) - FOOT
    x, y = np.meshgrid(x, y)
    tone = np.array([[150, 90, 70], [190, 170, 130], [120, 130, 150]])[np.clip(x // 6, 0, 2).astype(int)]
    dark = ((x % 1.7) < 0.8) & ((y % 3) > 1) & ((y % 3) < 2.4) & (((x // 1.7) * 7 + y // 3) % 5 > 0)
    dark |= (np.abs(x % 6 - 0.15) < 0.05) & ((y + x // 6) % 2.3 < 1.4)
    picture = np.where(dark[..., None], 45, tone)
    grain = np.random.default_rng(1).integers(-14, 14, x.shape)[..., None]
    picture = np.where((y < 0)[..., None], 105 + grain, picture)
    return np.where((y > top)[..., None], [150, 190, 235], picture).astype(np.uint8)


@pytest.fixture(autouse=True)
def finder(monkeypatch):
    """Stands in for the models that look for people: covers one place in the first metre above the pavement."""
    asked = []

    def blur(picture, *, panorama, careful, below):
        asked.append((picture.size, panorama, careful, below))
        out = np.array(picture)
        out[-120:-100, 60:80] = 0
        return SimpleNamespace(picture=Image.fromarray(out), faces=1, plates=0)

    monkeypatch.setattr("agentmap.finds.blur.blur", blur)
    return asked


@pytest.fixture
def place(tmp_path):
    ws = Workspace(tmp_path)
    frame = Frame(origin=CENTER)
    houses = [
        Building(
            id=f"h{k}",
            polygons=[Polygon(outer=[[6 * k, 0], [6 * k + 6, 0], [6 * k + 6, 12], [6 * k, 12]])],
            ground_z=0,
            height=Quantity(
                id="h",
                what="height",
                value=RIDGE,
                evidence=Evidence.MEASURED,
                error=0.2,
                provenance=made("laser"),
            ),
            provenance=made("map"),
        )
        for k in range(4)
    ]
    z = np.full((101, 101), np.nan, np.float32)
    x, y = np.meshgrid(np.arange(101) * 0.5 - 25, np.arange(101) * 0.5 - 25)
    inside = (x >= 0) & (x <= 24) & (y >= 0) & (y <= 12)
    z[:] = 0
    z[inside] = np.minimum(RIDGE, EAVES + 0.8 * y[inside])
    ws.path("ground").mkdir(parents=True, exist_ok=True)
    np.save(ws.path("ground/surface.npy"), z)
    grid = Raster(
        kind="surface", path="ground/surface.npy", x0=-25, y0=-25, step=0.5, shape=z.shape, native_step=0.5,
        provenance=made("laser"),
    )  # fmt: skip
    survey = Survey(
        id="s", frame=frame, center=CENTER, size_m=(50, 50), buildings=houses, roads=[], trees=[], things=[], areas=[],
        lines=[], terrain=None, surface=grid,
    )  # fmt: skip
    fronts, views = [], []
    # The third photograph is of a much taller house; nobody photographed the fourth wall.
    for k, (top, aside) in enumerate([(EAVES, 0.0), (EAVES, 0.18), (EAVES + 7, 0.0)]):
        path = ws.write("street", f"f/{k:03d}_left.jpg", b"")
        Image.fromarray(wall(6 * k, 6 * k + 6, top, aside)).save(ws.path(path), quality=95)
        views.append(
            View(
                id=f"street:{k}", camera=Camera(position=CENTER), path=f"street/f/{k:03d}-0a_x.jpg",
                provenance=made(f"someone {k}", "CC-BY-SA-4.0" if k else "etalab-2.0", bool(k)), extra={"distance_m": 8.0},
            )
        )  # fmt: skip
        fronts.append(front(frame, k, preview=path, metres_per_pixel=PX, scale_measured=True, license="x"))
    fronts.append(front(frame, 3))
    gaps = [Gap(what="front 3", why="the nearest panorama is more than 30 m away", where=CENTER)]
    return ws, survey, Fronts(count=3, street="Rue", fronts=fronts, views=views, gaps=gaps)


def front(frame, k, **more):
    return Front(
        number=k, side="left", from_m=6 * k, to_m=6 * k + 6, at=frame.to_world((6 * k + 3, 0, 0)), facing=0, width_m=6,
        building=f"h{k}", **more,
    )  # fmt: skip


def test_photographs_hang_where_they_were_taken(place):
    ws, survey, fronts = place
    model, placed = street(survey, fronts, ws)
    first, second, other, bare = placed
    # The pavement line is found in the picture, and the roof edge then agrees with the laser.
    assert first.foot_cm == pytest.approx(100 * (FOOT - 1), abs=5)
    assert abs(first.misfit_cm) < 60 and first.edge_laser_m == pytest.approx(EAVES + 0.4, abs=0.3)
    # The second was seen 18 cm aside. Its seam with the first tells; together they close it.
    assert second.aside_cm - first.aside_cm == pytest.approx(18, abs=4) and abs(first.seam_cm) <= 4
    panel = model.root.find("front_000 [h0]").geo.parts["front_000"]
    assert panel.v[:, 0].min() == pytest.approx(0, abs=0.02) and panel.v[:, 0].max() == pytest.approx(
        6, abs=0.02
    )
    assert panel.v[:, 1] == pytest.approx(-0.02) and panel.v[:, 2].max() == pytest.approx(EAVES, abs=0.25)
    # One metre on the wall is one metre in the picture.
    assert np.ptp(panel.uv, axis=0) == pytest.approx(np.ptp(panel.v[:, [0, 2]], axis=0), abs=1e-6)
    a, b, c = (panel.v[panel.f[:, k]] for k in range(3))
    assert (np.cross(b - a, c - a)[:, 1] < 0).all()  # seen from the street


def test_walls_without_a_fitting_photograph_stay_plain_and_say_why(place):
    ws, survey, fronts = place
    model, (_, _, other, bare) = street(survey, fronts, ws)
    assert "roof edge" in other.plain and other.misfit_cm > 450
    assert bare.plain == "the nearest panorama is more than 30 m away"
    assert {n.name for n in model.root.find("fronts").children} == {"front_000 [h0]", "front_001 [h1]"}
    assert "more than 30 m" in model.root.find("building [h3]").extra["front"]


def test_a_flat_lid_comes_down_to_the_street(place):
    ws, survey, fronts = place
    model, _ = street(survey, fronts, ws)
    house = model.root.find("building [h0]")
    v = np.vstack([p.v for p in house.geo.parts.values()]) + house.matrix[:3, 3]
    front, back = v[np.abs(v[:, 1]) < 0.01], v[np.abs(v[:, 1] - 12) < 0.01]
    assert front[:, 2].max() == pytest.approx(EAVES, abs=0.5) and back[:, 2].max() == pytest.approx(
        RIDGE, abs=0.01
    )


def test_the_file_says_whose_photograph_is_on_which_wall(place):
    ws, survey, fronts = place
    model, placed = street(survey, fronts, ws)
    path, text = save(model, placed, ws)
    said = ws.path(text).read_text()
    assert "SHARE-ALIKE" in said and "someone 1, CC-BY-SA-4.0" in said and "front 3" in said
    assert "SHARE-ALIKE" not in credits(model, placed[:1])
    back = load_glb(ws.path(path))
    panel = back.root.find("front_001 [h1]")
    assert panel.extra["share_alike"] is True and panel.extra["credit"] == "someone 1"
    assert back.materials["front_001"].unlit and back.materials["front_001"].pictures == ("street:1",)


def road(name, *line):
    return Road(id=name, name=name, kind="street", line=[list(q) for q in line], provenance=made("map"))


def test_one_call_takes_the_street_nearest_to_the_middle(place, monkeypatch):
    ws, survey, fronts = place
    survey = survey.model_copy(
        update={
            "roads": [
                road("Far", (-25, 20), (25, 20)),
                road("Near", (-25, -4), (0, -4)),
                road("Near", (0, -4), (25, -4)),
            ]
        }
    )
    fronts, asked = fronts.model_copy(update={"length_m": 30.0}), {}
    monkeypatch.setattr(
        "agentmap.street.api.fronts", lambda start, **k: asked.update(k, start=start) or fronts
    )
    monkeypatch.setattr("agentmap.forge.above.lay", lambda *_: Laid(why_not="no open picture"))
    laid = Paved(length_m=28.0, pictures=7, off_cm=3.0, camera_m=2.0)
    monkeypatch.setattr("agentmap.forge.paving.along", lambda *a: asked.update(paved=a[4:6]) or laid)
    made_of = photographed(survey, ws, length_m=30)
    assert (
        asked["paved"] == ("Near", pytest.approx(30 + 2 * 8))
        and "28 m of the street's ground are" in made_of.said()
    )
    a, b = (survey.frame.to_local(asked[k])[:2] for k in ("start", "to"))
    assert asked["street"] == "Near" and abs(b[0] - a[0]) == pytest.approx(30, abs=0.1)
    assert (made_of.fronts, made_of.with_photo, sum(made_of.plain.values())) == (
        4,
        2,
        2,
    ) and made_of.share_alike
    assert (
        "2 of 4 fronts along" in made_of.said()
        and "of Rue have" in made_of.said()
        and "Roofs and ground plain: no open picture" in made_of.said()
    )
    assert "1 are plain because" in made_of.said() and "1 for other reasons" in made_of.said()
    assert load_glb(ws.path(made_of.model_glb)).root.find("front_000 [h0]")
    assert "30 m (of 49 m in this square" in made_of.said()


def test_the_next_call_goes_on_where_the_last_one_stopped(place, monkeypatch):
    ws, survey, fronts = place
    survey = survey.model_copy(update={"roads": [road("Rue", (-25, -4), (25, -4))]})
    asked, laid = [], []

    def fetch(start, *, to, **_):
        asked.append([round(survey.frame.to_local(p)[0], 1) for p in (start, to)])
        return fronts

    def pave(model, scene, ws, ends, *_):
        key = f"pano {len(laid)}"
        laid.append(ends)
        fact = Fact(Evidence.OBSERVED, (key,))
        tile = Geo({"paving_0": Part(np.eye(3) + len(laid), np.array([[0, 1, 2]]), np.eye(3)[:, :2])})
        look = np.full((4, 4, 3), 10 * len(laid), np.uint8)
        model.paint(Material("paving_0", texture=look, size=(0.08, 0.08), pictures=(key,), fact=fact))
        model.root.add(Node("paving", kind="paving").add(Node("paving_0", tile, kind="street", fact=fact)))
        model.sources[key] = made(key)
        return Paved(length_m=9.0, pictures=1, off_cm=3.0, camera_m=2.0, keys=[key])

    monkeypatch.setattr("agentmap.street.api.fronts", fetch)
    monkeypatch.setattr("agentmap.forge.above.lay", lambda *_: Laid(why_not="no open picture"))
    monkeypatch.setattr("agentmap.forge.paving.along", pave)
    first = photographed(survey, ws, length_m=20)
    assert asked == [[-10, 10]] and first.length_m == pytest.approx(20)
    assert "20 m (of 49 m in this square; the same call again adds more)" in first.said()
    whole = photographed(survey, ws)
    assert sorted(asked[1:]) == [[-24.5, -10], [10, 24.5]] and len(laid) == 3
    assert "along 49 m of" in whole.said() and whole.paving["length_m"] == 27
    assert (whole.fronts, whole.with_photo) == (4, 2)  # each piece showed the same houses
    text = ws.path(whole.credits).read_text()
    assert all(f"pano {k}" in text for k in range(3)) and "nearest panorama is more than 30 m" in text
    # Now everything is known, and nothing is fetched or laid again.
    again = photographed(survey, ws)
    assert len(asked) == len(laid) == 3 and again.said() == whole.said()
    tiles = {k: m for k, m in load_glb(ws.path(again.model_glb)).materials.items() if "paving" in k}
    assert sorted(int(np.median(m.texture)) for m in tiles.values()) == pytest.approx([10, 20, 30], abs=2)


def test_a_piece_whose_ground_was_not_finished_is_laid_by_the_next_call(place, monkeypatch):
    ws, survey, fronts = place
    survey = survey.model_copy(update={"roads": [road("Rue", (-25, -4), (25, -4))]})
    tried = []

    def silent(*_):
        tried.append(1)
        raise AgentMapError("the service is silent")

    monkeypatch.setattr("agentmap.street.api.fronts", lambda *a, **k: fronts)
    monkeypatch.setattr("agentmap.forge.above.lay", lambda *_: Laid(why_not="no open picture"))
    monkeypatch.setattr("agentmap.forge.paving.along", silent)
    assert "No close paving: the service is silent" in photographed(survey, ws).said()
    photographed(survey, ws)
    assert len(tried) == 2


def test_a_square_in_pieces_is_taken_whole_and_not_its_tram_or_nearest_stub(place):
    _, survey, _ = place
    pieces = [((0, -20), (0, 0)), ((0, 0), (0, 22)), ((0, 0), (-6, 1))]
    roads = [road("Market", *p) for p in pieces]
    tram = road("Market", (1, -24), (1, 24)).model_copy(update={"kind": "rail:tram"})
    ends, name, long = _stretch(survey.model_copy(update={"roads": [roads[2], tram, *roads[:2]]}), math.inf)
    assert name == "Market" and long == pytest.approx(42, abs=0.5)
    assert abs(survey.frame.to_local(ends[0])[0]) < 0.1
    ways = [_whole_way(survey.model_copy(update={"roads": r}))[0] for r in (roads, roads[::-1])]
    assert list(ways[0].coords) == list(ways[1].coords)


def test_no_front_at_all_is_said_in_words(place, monkeypatch):
    ws, survey, fronts = place
    none = fronts.model_copy(
        update={"count": 0, "fronts": [], "gaps": [Gap(what="building fronts", why="none mapped")]}
    )
    monkeypatch.setattr("agentmap.street.api.fronts", lambda *a, **k: none)
    monkeypatch.setattr("agentmap.forge.above.lay", lambda *_: Laid(why_not="no open picture"))
    survey = survey.model_copy(update={"roads": [road("Rue", (-25, -4), (25, -4))]})
    said = photographed(survey, ws).said()
    assert said.startswith("No front has a photograph: no house stands within 30 m") and "0 of 0" not in said


def test_a_place_without_streets_still_gives_its_blocks(place, monkeypatch):
    ws, survey, _ = place
    monkeypatch.setattr("agentmap.forge.above.lay", lambda *_: Laid(why_not="no open picture"))
    got = photographed(survey, ws)
    assert got.fronts == 0 and "no named street" in got.said() and ws.path(got.model_glb).exists()
    with pytest.raises(AgentMapError, match="nothing to save"):
        photographed(survey.model_copy(update={"buildings": []}), ws)


def test_half_a_metre_behind_the_wall_may_still_be_street(place):
    ws, survey, fronts = place
    z = np.load(ws.path("ground/surface.npy"))
    z[(np.arange(101) * 0.5 - 25 >= 0) & (np.arange(101) * 0.5 - 25 < 1)] = (
        0  # the grid lies badly to the walls
    )
    np.save(ws.path("ground/surface.npy"), z)
    _, placed = street(survey, fronts, ws)
    assert not placed[0].plain and placed[0].edge_laser_m == pytest.approx(EAVES + 0.8, abs=0.3)


def test_where_many_photographs_fail_none_is_trusted(place):
    ws, survey, fronts = place
    good, bad = fronts.fronts[1], fronts.fronts[2]
    many = [f.model_copy(update={"number": 10 + k}) for k, f in enumerate([good] * 6 + [bad] * 3)]
    _, placed = street(survey, fronts.model_copy(update={"fronts": many}), ws)
    assert all(p.plain for p in placed) and "3 of the 9 photographs" in placed[0].plain
    _, placed = street(survey, fronts.model_copy(update={"fronts": many[:7]}), ws)
    assert not any(p.plain for p in placed[:6]) and placed[6].plain


def test_no_photograph_hangs_that_was_not_looked_through_for_people(place, finder, monkeypatch):
    ws, survey, fronts = place
    model, placed = street(survey, fronts, ws)
    assert [p.covered for p in placed] == [1, 1, 0, 0] and len(finder) == 2
    (_, height), panorama, careful, row = finder[0]
    assert careful and not panorama and (height - row.row) * PX == pytest.approx(FOOT + 3, abs=0.1)
    assert (height - row.people_from) * PX == pytest.approx(FOOT + 5, abs=0.1)
    assert (model.materials["front_000"].texture[-115, 70] == 0).all()
    assert "Faces, heads and number plates" in credits(model, placed)

    def fails(*_, **__):
        raise AgentMapError("no network")

    again, placed = street(survey, fronts, ws)  # known from the first time
    assert len(finder) == 2 and [p.covered for p in placed] == [1, 1, 0, 0]
    assert (again.materials["front_000"].texture == model.materials["front_000"].texture).all()

    def forget():
        shutil.rmtree(ws.path("files/forge/covers"))

    forget()
    monkeypatch.setattr("agentmap.finds.blur.blur", fails)
    model, placed = street(survey, fronts, ws)
    assert "front_000" not in model.materials and "could not be looked for: no network" in placed[0].plain

    def everywhere(picture, **_):
        return SimpleNamespace(picture=Image.new("RGB", picture.size), faces=1, plates=0)

    monkeypatch.setattr("agentmap.finds.blur.blur", everywhere)
    model, placed = street(survey, fronts, ws)
    assert "front_000" not in model.materials and "most of it" in placed[0].plain


def test_a_call_that_runs_out_of_time_keeps_what_it_has(place, monkeypatch):
    ws, survey, fronts = place
    left = iter([200, 10])
    monkeypatch.setattr("agentmap.forge.street.time_left", lambda: next(left))
    model, placed = street(survey, fronts, ws)
    assert not placed[0].plain and "no time was left" in placed[1].plain
    assert "front_000" in model.materials and "front_001" not in model.materials
