import numpy as np
import pytest
from PIL import Image, ImageDraw

from agentmap.core import Camera, License, Provenance, View, Workspace
from agentmap.finds import match, pictures

pytest.importorskip("cv2")


def facade(seed):
    im, rng = Image.new("RGB", (1200, 900), (200, 190, 170)), np.random.default_rng(seed)
    draw = ImageDraw.Draw(im)
    for x, y, w, h, c in rng.integers((0, 0, 8, 8, 0), (1150, 850, 60, 60, 255), (400, 5)):
        draw.rectangle((x, y, x + w, y + h), fill=(int(c), int(255 - c), int(x) % 255))
    return im


def test_the_same_facade_from_elsewhere_is_tied_and_passes_its_name_on(tmp_path):
    ws = Workspace(tmp_path)
    slanted = facade(1).transform(
        (1200, 900), Image.Transform.PERSPECTIVE, (1.1, 0.12, -40, 0.03, 1.15, -30, 0.0001, 0.00005)
    )
    shots = {"front": facade(1), "side": slanted, "other": facade(2)}
    views = []
    for name, im in shots.items():
        im.save(tmp_path / f"{name}.png")
        origin = Provenance(source="t", license=License(id="CC0-1.0"))
        views.append(
            View(id=name, camera=Camera(), provenance=origin, path=f"{name}.png", extra={"shows": []})
        )
    views[0].extra["shows"] = [
        {"place": "Q1", "name": "Town hall", "certainty": "stated", "because": "filed"}
    ]
    pictures._tie(ws, views, None)
    front, side, other = views
    assert front.extra["same_subject"] == ["side"] and side.extra["same_subject"] == ["front"]
    assert side.extra["shows"][0]["name"] == "Town hall" and side.extra["shows"][0]["certainty"] == "matched"
    assert other.extra == {"shows": []}


def test_names_are_not_passed_on_when_ties_disagree_or_along_chains():
    ties = {(0, 2): 50, (1, 2): 50, (2, 3): 50, (0, 4): 50}
    assert match.spread_labels(5, ties, {0: "a", 1: "b"}) == {4: ("a", 1)}
