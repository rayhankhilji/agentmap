"""Headings measured from how consecutive pictures of a drive differ."""

import math

import numpy as np
import pytest

from agentmap.core import Camera, LatLon, License, Provenance, View
from agentmap.street import motion

pytest.importorskip("cv2")
HFOV = 70
SIZE = (720, 1280)


def scene():
    """Coloured boards standing on both sides of a street that runs along +z, and one across its end."""
    rng = np.random.default_rng(3)
    return [
        (x + rng.uniform(-3, 3), rng.uniform(-6, 1), z, rng.integers(0, 255, (12, 12)).astype(np.uint8))
        for z in np.arange(95, 8, -1.2)
        for x in (-14, 14, rng.uniform(-30, 30) if z > 60 else 17)
    ]


def photo(boards, at, right):
    """What a camera at z = `at` sees that looks `right` degrees right of the street."""
    import cv2

    h, w = SIZE
    f = w / 2 / math.tan(math.radians(HFOV) / 2)
    a = math.radians(right)
    out = np.full(SIZE, 128, np.uint8)
    for x, y, z, face in boards:
        corners = np.array([[x + dx, y + dy, z - at] for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        side = corners[:, 0] * math.cos(a) - corners[:, 2] * math.sin(a)
        deep = corners[:, 0] * math.sin(a) + corners[:, 2] * math.cos(a)
        if deep.min() < 4:
            continue
        spots = np.stack([w / 2 + f * side / deep, h / 2 + f * corners[:, 1] / deep], 1).astype(np.float32)
        m = cv2.getPerspectiveTransform(np.float32([[0, 0], [12, 0], [12, 12], [0, 12]]), spots)
        cv2.warpPerspective(face, m, (w, h), out, cv2.INTER_NEAREST, cv2.BORDER_TRANSPARENT)
    return out


@pytest.mark.parametrize("right", [0, 9, -25])
def test_the_angle_between_view_and_travel(right):
    boards = scene()
    found = motion.sideways(photo(boards, 0, right), photo(boards, 4, right), HFOV)
    assert found == pytest.approx(
        right, abs=3
    )  # what one pair is good for; a drive takes the median of several


def test_standing_still_tells_nothing():
    picture = photo(scene(), 0, 0)
    assert motion.sideways(picture, picture, HFOV) is None


def drive(count, heading=None):
    """Eastwards, 15 m from photo to photo."""
    return [
        View(
            id=f"kartaview:{i}",
            camera=Camera(position=LatLon(lat=0, lon=i * 15 / 111_320), heading=heading),
            provenance=Provenance(source="kartaview", source_id=str(i), license=License(id="CC-BY-SA-4.0")),
            extra={"sequence": "d", "index": i, "renditions": [{"width": 1280, "url": f"https://x.org/{i}"}]},
        )
        for i in range(count)
    ]


class Files:
    withheld = 0

    def __init__(self, root):
        self.root = root

    def file(self, url, **_):
        from PIL import Image

        path = self.root / f"{url.rsplit('/', 1)[1]}.png"
        Image.new("L", SIZE[::-1]).save(path)
        return path


def test_a_drive_without_headings_gets_them(tmp_path, monkeypatch):
    monkeypatch.setattr(motion, "sideways", lambda *_: 9.0)
    aimed = motion.aim(Files(tmp_path), drive(8), lambda key: 65)
    assert [v.camera.heading for v in aimed] == [99] * 8 and aimed[0].camera.hfov == 65
    assert "measured" in aimed[0].extra["heading_from"] and aimed[0].extra["heading_error_deg"] >= 6


def test_pairs_that_disagree_leave_the_heading_unknown(tmp_path, monkeypatch):
    angles = iter([0, 40, -40, 80, 10, -70, 25] * 2)
    monkeypatch.setattr(motion, "sideways", lambda *_: float(next(angles)))
    assert all(v.camera.heading is None for v in motion.aim(Files(tmp_path), drive(8), lambda key: None))


def test_recorded_headings_stay(tmp_path, monkeypatch):
    monkeypatch.setattr(motion, "sideways", lambda *_: pytest.fail("not needed"))
    views = drive(8, heading=5)
    assert motion.aim(Files(tmp_path), views, lambda key: None) == views
