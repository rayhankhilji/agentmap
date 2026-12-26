"""A made-up aerial photograph in which every roof leans by a known amount."""

import numpy as np
import pytest

from agentmap.core import Evidence, Frame, LatLon, License, Provenance, Workspace
from agentmap.forge import above
from agentmap.ground import blocks
from agentmap.ground.model import Building, Polygon, Quantity, Scene
from agentmap.overhead.api import Picture
from agentmap.overhead.sources import catalog

CENTER = LatLon(lat=50, lon=3)
LEAN = (0.06, -0.10)  # metres east and north for each metre up
ROOF, GROUND = (180, 90, 60), (120, 125, 130)


@pytest.fixture
def town(tmp_path, monkeypatch):
    def made(name):
        return Provenance(source=name, license=License(id="etalab-2.0", attribution=name))

    houses = []
    for k in range(16):
        x, y, tall = -44 + 24 * (k % 4), -44 + 24 * (k // 4), 8 + 1.5 * (k % 5)
        ring = [[x, y], [x + 11 + k % 3, y], [x + 11 + k % 3, y + 9], [x, y + 9]]
        height = Quantity(
            id="h", what="height", value=tall, evidence=Evidence.MEASURED, error=0.2, provenance=made("laser")
        )
        houses.append(
            Building(
                id=f"h{k}", polygons=[Polygon(outer=ring)], ground_z=0, height=height, provenance=made("map")
            )
        )
    scene = Scene(
        id="s", frame=Frame(origin=CENTER), center=CENTER, size_m=(120, 120), buildings=houses, roads=[], trees=[], things=[],
        areas=[], lines=[], terrain=None, surface=None,
    )  # fmt: skip

    def picture(window, **_):
        x, y = window.grid()
        rgb = np.full((*window.shape, 3), GROUND, np.uint8)
        for b in houses:
            (x0, y0), (x1, y1) = b.polygons[0].outer[0], b.polygons[0].outer[2]
            e, n = np.array(LEAN) * b.height.value
            rgb[(x > x0 + e) & (x < x1 + e) & (y > y0 + n) & (y < y1 + n)] = ROOF
        grain = np.random.default_rng(1).normal(0, 12, window.shape)[..., None]
        rgb = np.clip(rgb + grain, 0, 255).astype(np.uint8)
        source = next(s for s in catalog() if s.id == "fr-ign-bdortho").model_copy(update={"gsd_m": gsd[0]})
        return Picture(window, rgb, np.ones(window.shape, np.uint8), [source])

    gsd = [0.05]
    monkeypatch.setattr(above, "WIDEST", 1400)
    monkeypatch.setattr("agentmap.overhead.picture", picture)
    return Workspace(tmp_path), scene, gsd


def seen(model, name):
    """Colours of the picture at the middle of each triangle of a node."""
    out = []
    for material, p in model.root.find(name).geo.parts.items():
        if material.endswith("from_above"):
            m = model.materials[material]
            c = p.uv[p.f].mean(1) / m.size
            h, w = m.texture.shape[:2]
            out.append(m.texture[((1 - c[:, 1]) * h).astype(int), (c[:, 0] * w).astype(int)])
    return np.vstack(out)


def test_roofs_take_their_pixels_from_where_they_lean_to(town):
    ws, scene, _ = town
    model = blocks.model(scene, ws)
    laid = above.lay(model, scene, ws)
    assert laid.lean_m_per_10m == pytest.approx(
        10 * np.hypot(*LEAN), abs=0.2
    ) and laid.leans_towards == pytest.approx(149, abs=6)
    assert laid.left_cm < 30 < laid.off_cm
    house = model.root.find("building [h7]")
    assert set(house.geo.parts) == {"roof_from_above", "height_measured"}  # walls stay as they were
    roof = house.geo.parts["roof_from_above"]
    move = (roof.uv - 70 - (roof.v + house.matrix[:3, 3])[:, :2])[np.unique(roof.f)]
    assert move == pytest.approx(
        np.array(LEAN) * scene.buildings[7].height.value + np.zeros_like(move), abs=0.25
    )
    assert np.abs(seen(model, "building [h7]").astype(int) - ROOF).max() < 60
    assert not model.check() and any("bdortho" in k for k in model.sources)


def test_ground_behind_a_leaning_house_stays_plain(town):
    ws, scene, _ = town
    model = blocks.model(scene, ws)
    laid = above.lay(model, scene, ws)
    assert 0.01 < laid.ground_hidden < 0.1
    floor = model.materials["ground_from_above"].texture
    (x0, y0), (x1, _) = scene.buildings[5].polygons[0].outer[:2]
    n, middle = len(floor), (x0 + x1) / 2
    spot = floor[int((70 - (y0 - 0.4)) / 140 * n), int((middle + 70) / 140 * n)]
    assert tuple(spot) == above.HIDDEN


def test_a_coarse_picture_is_not_laid(town):
    ws, scene, gsd = town
    gsd[0] = 10
    model = blocks.model(scene, ws)
    assert (
        "10 m per pixel" in above.lay(model, scene, ws).why_not and "roof_from_above" not in model.materials
    )
