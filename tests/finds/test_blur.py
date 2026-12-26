"""Offline: the detectors are replaced, and no picture here shows a person."""

from __future__ import annotations

import hashlib
import io
import lzma
import math
import sys
import threading
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from agentmap.core import AgentMapError
from agentmap.finds import blur as b

cv2 = pytest.importorskip("cv2")


def noise(height: int, width: int, seed: int = 1) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (height, width, 3), np.uint8)


@pytest.fixture
def found(monkeypatch):
    """Set `faces` and `plates` to what the detectors shall find in every picture they are given."""

    class Found:
        faces: list = []
        plates: list = []

    monkeypatch.setattr(b, "_faces", lambda image, below=None: Found.faces)
    monkeypatch.setattr(b, "_plates", lambda image: Found.plates)
    return Found


def box(left, top, right, bottom, score=0.9):
    return b._Box(left, top, right, bottom, score)


def test_covers_what_was_found_and_leaves_the_rest(found):
    found.faces, found.plates = [box(40, 40, 70, 80)], [box(200, 100, 260, 120)]
    before = noise(200, 300)
    done = b.blur(Image.fromarray(before))
    after = np.asarray(done.picture)
    assert (done.faces, done.plates) == (1, 1)
    assert "yunet" in done.version and done.seconds >= 0
    changed = np.any(before != after, axis=2)
    assert changed[40:80, 40:70].mean() > 0.99 and changed[100:120, 200:260].mean() > 0.99
    changed[25:95, 28:82] = changed[92:128, 182:278] = False
    assert not changed.any()


def test_the_tiniest_box_and_one_over_the_edge_are_covered(found):
    found.faces = [box(50, 50, 52, 53), box(-10, 90, 6, 120)]
    before = noise(100, 100)
    after = np.asarray(b.blur(Image.fromarray(before)).picture)
    assert np.any(before != after, axis=2)[50:53, 50:52].all()
    assert np.any(before != after, axis=2)[92:, :5].mean() > 0.95


@pytest.mark.parametrize(("kind", "values"), [("faces", 9), ("plates", 1)])
def test_cannot_be_undone(found, kind, values):
    """Pictures that differ in every pixel but share a few coarse averages come out identical there."""
    setattr(found, kind, [box(30, 30, 130, 130)])
    flat = np.full((160, 160, 3), 120, np.uint8)
    fine = flat.copy()
    fine[::2, ::2] = fine[1::2, 1::2] = 90
    fine[1::2, ::2] = fine[::2, 1::2] = 150
    one, other = (np.asarray(b.blur(Image.fromarray(p)).picture) for p in (flat, fine))
    assert (one[30:130, 30:130] == other[30:130, 30:130]).all()

    colours = b._averages(noise(120, 90), 3 if kind == "faces" else 1)
    assert colours.shape[0] * colours.shape[1] == values
    assert len(np.unique(colours)) <= 16


def test_small_regions_give_fewer_values_not_their_own_pixels():
    assert b._averages(noise(9, 9), 3).shape == (1, 1, 3)
    assert b._averages(noise(16, 40), 3).shape == (2, 3, 3)


def test_files_lose_metadata_and_thumbnail(found, tmp_path):
    found.faces = [box(20, 20, 60, 60)]
    source = noise(100, 160)
    thumbnail = io.BytesIO()
    Image.fromarray(source).resize((80, 50)).save(thumbnail, "JPEG")
    exif = Image.Exif()
    exif[0x010E] = "SECRET-DESCRIPTION"
    exif[0x0112] = 6  # lies on its side
    # A thumbnail lives in the second directory of EXIF; appended data stands in for one here.
    body = exif.tobytes() + thumbnail.getvalue()
    original = tmp_path / "original.jpg"
    Image.fromarray(source).save(original, exif=body, comment=b"SECRET-COMMENT")
    assert original.read_bytes().count(b"\xff\xd8\xff") == 2

    target = tmp_path / "out" / "covered.jpg"
    b.blur_file(original, target)
    data = target.read_bytes()
    assert data.count(b"\xff\xd8\xff") == 1
    assert b"SECRET" not in data and b"Exif" not in data
    assert [p.name for p in target.parent.iterdir()] == ["covered.jpg"]
    with Image.open(target) as im:
        assert im.size == (100, 160)  # upright


def test_a_file_can_be_replaced_and_a_failure_writes_nothing(found, tmp_path, monkeypatch):
    path = tmp_path / "a.png"
    Image.fromarray(noise(60, 60)).save(path)
    found.faces = [box(10, 10, 40, 40)]
    b.blur_file(path, path)
    assert [p.name for p in tmp_path.iterdir()] == ["a.png"]

    def broken(image, below=None):
        raise AgentMapError("no detector")

    monkeypatch.setattr(b, "_faces", broken)
    with pytest.raises(AgentMapError):
        b.blur_file(path, tmp_path / "b.jpg")
    with pytest.raises(AgentMapError, match="use .jpg"):
        b.blur_file(path, tmp_path / "b.gif")
    (tmp_path / "text.jpg").write_text("not a picture")
    with pytest.raises(AgentMapError, match="cannot read text.jpg"):
        b.blur(tmp_path / "text.jpg")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.png", "text.jpg"]


def test_directions_and_places_are_inverse():
    for view in b._views(2048):
        x, y = np.meshgrid(np.linspace(1, view.size - 1, 9), np.linspace(1, view.size - 1, 9))
        back = b._places(view, *b._directions(view, x, y))
        assert np.allclose(back[0], x, atol=1e-3) and np.allclose(back[1], y, atol=1e-3)


def test_views_leave_no_gap():
    """Every direction lies well inside some view, so nothing is only seen cut in two."""
    rng = np.random.default_rng(4)
    longitude, latitude = rng.uniform(-math.pi, math.pi, 20000), np.arcsin(rng.uniform(-1, 1, 20000))
    inside = np.zeros(20000, bool)
    for view in b._views(2048):
        x, y = b._places(view, longitude, latitude)
        margin = 0.04 * view.size
        inside |= (x > margin) & (x < view.size - margin) & (y > margin) & (y < view.size - margin)
    assert inside[latitude < math.radians(75)].all()


def bright(image: np.ndarray, below=None) -> list:
    """Stands in for a detector: the box around everything pure red."""
    y, x = np.nonzero((image[..., 0] > 200) & (image[..., 1] < 60) & (image[..., 2] < 60))
    return [box(x.min(), y.min(), x.max() + 1, y.max() + 1)] if len(x) > 20 else []


@pytest.mark.parametrize("place", ["middle", "seam", "ground"])
def test_panorama_covers_the_seam_and_the_ground(monkeypatch, place):
    monkeypatch.setattr(b, "_faces", bright)
    monkeypatch.setattr(b, "_plates", lambda image: [])
    height, width = 1024, 2048
    picture = np.full((height, width, 3), 100, np.uint8)
    spot = np.zeros((height, width), bool)
    if place == "middle":
        spot[480:530, 1000:1040] = True
    elif place == "seam":
        spot[480:530, :20] = spot[480:530, -20:] = True
    else:
        spot[1000:] = True
    picture[spot] = (255, 0, 0)
    done = b.blur(Image.fromarray(picture))
    after = np.asarray(done.picture)
    assert done.faces == 1  # seen in several views, one thing all the same
    assert not (after[spot] == (255, 0, 0)).all(axis=1).any()
    changed = np.any(after != picture, axis=2)
    assert changed.mean() < (0.06 if place == "ground" else 0.01)


def test_only_a_wide_two_to_one_picture_is_taken_for_a_panorama(found, monkeypatch):
    calls = []
    monkeypatch.setattr(b, "_panorama", lambda image, out, careful: calls.append(image.shape) or (0, 0))
    b.blur(Image.new("RGB", (1280, 640)))
    b.blur(Image.new("RGB", (2400, 1600)))
    b.blur(Image.new("RGB", (2400, 1200)), panorama=False)
    assert not calls
    b.blur(Image.new("RGB", (2400, 1200)))
    b.blur(Image.new("RGB", (1280, 640)), panorama=True)
    assert len(calls) == 2


def test_yunet_boxes_come_back_in_pixels_of_the_picture(monkeypatch):
    class Session:
        def get_outputs(self):
            return [type("O", (), {"name": f"{n}_{s}"}) for s in (8, 16, 32) for n in ("cls", "obj", "bbox")]

        def run(self, _, given):
            height, width = given["input"].shape[2:]
            out = []
            for s in (8, 16, 32):
                n = (height // s) * (width // s)
                score, places = np.zeros((1, n, 1), np.float32), np.zeros((1, n, 4), np.float32)
                if s == 8:  # row 5, column 10: the middle at (84, 44), 16 wide and 24 high
                    score[0, 5 * (width // s) + 10] = 0.81
                    places[0, 5 * (width // s) + 10] = (0.5, 0.5, math.log(2), math.log(3))
                out += [score, score, places]
            return out

    monkeypatch.setattr(b, "_session", lambda name: Session())
    (got,) = b._yunet(noise(100, 150), 2.0)
    assert np.allclose(got[:4], (38, 16, 46, 28), atol=1e-3) and got.score == pytest.approx(0.81)


def test_faces_in_a_very_large_picture_are_searched_in_parts(monkeypatch):
    parts = []
    monkeypatch.setattr(b, "_faces_in", lambda part: parts.append(part.shape) or [box(10, 20, 30, 40)])
    got = b._yunet(np.zeros((1000, 3000, 3), np.uint8), 1.0)
    assert parts == [(1000, 2560, 3)] * 2
    assert [g[:4] for g in got] == [(10, 20, 30, 40), (450, 20, 470, 40)]


def test_large_boxes_need_a_higher_score_and_come_from_a_smaller_scale(monkeypatch):
    answers = {
        0.5: [box(0, 0, 200, 240, 0.5), box(300, 0, 500, 240, 0.3)],
        1.0: [box(600, 0, 620, 25, 0.3), box(800, 0, 1000, 240, 0.9)],
        2.0: [box(700, 0, 710, 12, 0.26), box(600, 400, 700, 520, 0.9)],
    }
    monkeypatch.setattr(b, "_yunet", lambda image, scale: answers[scale])
    kept = b._faces(np.zeros((960, 1280, 3), np.uint8))
    assert sorted(k.left for k in kept) == [0, 600, 700]


def test_from_a_row_down_less_certainty_is_enough(monkeypatch):
    answer = [
        box(10, 100, 20, 112, 0.15),
        box(40, 600, 50, 612, 0.15),
        box(70, 495, 80, 507, 0.15),
        box(300, 600, 370, 680, 0.15),
    ]
    monkeypatch.setattr(b, "_yunet", lambda image, scale: answer)
    picture = np.zeros((960, 1280, 3), np.uint8)
    assert b._faces(picture) == []
    kept = b._faces(picture, b.Below(500, 0.1))
    assert sorted(k.left for k in kept) == [40, 70]
    with pytest.raises(AgentMapError, match="flat"):
        b.blur(Image.new("RGB", (200, 100)), panorama=True, below=b.Below(50))


def test_tiles_reach_every_pixel_and_overlap():
    for length in (1, 640, 641, 1216, 1217, 3000):
        starts = b._starts(length)
        assert starts[0] == 0 and starts[-1] == max(0, length - 640)
        assert all(d <= 640 - 64 for d in np.diff(starts))


def test_careful_adds_heads_only_where_no_face_was_found():
    people = [box(100, 100, 160, 300), box(400, 100, 460, 300)]
    heads = b._heads(people, [box(120, 105, 140, 130)])
    assert len(heads) == 1
    assert heads[0].left == 400 and heads[0].top < 100 and 130 < heads[0].bottom < 150


@pytest.fixture
def served(monkeypatch, tmp_path):
    """Addresses and what they answer; the model for faces is `b"right"` under the licence `b"terms"`."""
    pytest.importorskip("onnxruntime")
    monkeypatch.setenv("AGENTMAP_CACHE", str(tmp_path))
    sums = [hashlib.sha256(x).hexdigest() for x in (b"right", b"terms")]
    monkeypatch.setitem(b._FILES, "faces", b._File("model", sums[0], "licence", sums[1]))
    answers = {"model": b"right", "licence": b"terms"}

    def download(url, path, max_bytes):
        if url not in answers:
            raise AgentMapError("no network")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(answers[url])

    monkeypatch.setattr(b, "download", download)
    monkeypatch.setattr("onnxruntime.InferenceSession", lambda path, *a, **k: path)
    b._load.cache_clear()
    yield answers
    b._load.cache_clear()


def test_a_weak_face_let_in_from_below_does_not_uncover_a_head(monkeypatch):
    weak, sure = box(110, 510, 120, 522, 0.15), box(410, 510, 420, 522, 0.6)
    monkeypatch.setattr(b, "_yunet", lambda image, scale: [weak, sure])
    monkeypatch.setattr(b, "_people", lambda image: [box(100, 500, 150, 700), box(400, 500, 450, 700)])
    monkeypatch.setattr(b, "_plates", lambda image: [])
    faces, _ = b._detect(np.zeros((960, 1280, 3), np.uint8), True, b.Below(400, 0.1))
    assert len(faces) == 3 and sorted(f.left for f in faces)[1] == 107  # two faces and one whole head
    assert [f.left for f in faces][-1] == 100


def test_people_and_plates_are_looked_for_from_a_row_down_and_never_fill_a_front(monkeypatch):
    seen = []
    monkeypatch.setattr(b, "_yunet", lambda image, scale: [box(110, 510, 120, 522, 0.6)])
    monkeypatch.setattr(
        b,
        "_people",
        lambda image: seen.append(image.shape) or [box(100, 100, 150, 300), box(0, 0, 1280, 560)],
    )
    monkeypatch.setattr(b, "_plates", lambda image: [box(300, 10, 340, 20), box(0, 0, 1280, 500)])
    picture = np.zeros((960, 1280, 3), np.uint8)
    faces, plates = b._detect(picture, True, b.Below(700, people_from=400))
    assert seen == [(560, 1280, 3)]
    assert len(faces) == 1 and [(p.top, p.bottom) for p in plates] == [(407.5, 422.5)]
    assert len(b._detect(picture, True)[1]) == 2  # a picture that is no front stays as careful as it was


def test_release_lets_the_detectors_go(monkeypatch):
    b._load.cache_clear()
    monkeypatch.setattr(b, "_load", cache(lambda name: object()))
    first = b._session("faces")
    assert b._session("faces") is first
    b.release()
    assert b._session("faces") is not first


def test_a_wrong_model_file_is_refused(served, tmp_path):
    served["model"] = b"wrong"
    with pytest.raises(AgentMapError, match="not the expected file"):
        b._session("faces")
    assert not list(tmp_path.rglob("*.onnx"))


def test_the_licence_lies_beside_the_model(served, tmp_path):
    path = b._session("faces")
    (text,) = tmp_path.rglob("*.LICENSE.txt")
    assert text.read_bytes() == b"terms" and path == str(text).replace(".LICENSE.txt", ".onnx")


def test_no_model_comes_without_its_licence_but_one_already_here_works_offline(served, tmp_path):
    del served["licence"]
    with pytest.raises(AgentMapError, match="no network"):
        b._session("faces")
    assert not list(tmp_path.rglob("*.onnx"))
    served["licence"] = b"terms"
    b._session("faces")
    next(tmp_path.rglob("*.LICENSE.txt")).unlink()
    served.clear()
    b._load.cache_clear()
    assert b._session("faces").endswith(".onnx")


def test_the_graph_of_the_plate_model_reads_the_weights_of_the_entry(served, tmp_path, monkeypatch):
    graph = lzma.decompress(Path(b.__file__).with_name(b._FILES["plates"].graph).read_bytes())
    assert b._FILES["plates"].sha256[:16].encode() + b".safetensors" in graph and len(graph) < 2_000_000
    sums = [hashlib.sha256(x).hexdigest() for x in (b"right", b"terms")]
    monkeypatch.setitem(served, "a/model.safetensors", b"right")
    entry = b._File("a/model.safetensors", sums[0], "licence", sums[1], "plates.onnx.xz")
    monkeypatch.setitem(b._FILES, "plates", entry)
    path = Path(b._session("plates"))
    assert path.read_bytes() == graph and path.with_suffix(".safetensors").read_bytes() == b"right"
    assert len(list(path.parent.iterdir())) == 3


@pytest.mark.parametrize("missing", ["cv2", "onnxruntime"])
def test_without_the_extra_it_says_so_and_preparing_is_quiet(monkeypatch, missing, capfd):
    monkeypatch.setitem(sys.modules, missing, None)
    monkeypatch.setattr(b, "download", lambda *a, **k: pytest.fail("fetched for nothing"))
    b._load.cache_clear()
    thread = threading.Thread(target=b.prepare)
    thread.start()
    thread.join()
    assert capfd.readouterr() == ("", "")
    for options in ({}, {"careful": True}, {"panorama": True}):
        with pytest.raises(AgentMapError, match="agentmap\\[finds\\]"):
            b.blur(Image.new("RGB", (400, 200)), **options)


def test_plates_come_back_in_pixels_of_the_picture_without_tall_slivers(monkeypatch):
    tiles = []

    def seen(tile):
        """The first look is at the whole picture, the second at its only tile."""
        tiles.append(tile.shape)
        return [box(100, 100, 140, 120), box(300, 100, 320, 220)] if len(tiles) == 1 else []

    monkeypatch.setattr(b, "_plates_in", seen)
    (got,) = b._plates(np.zeros((320, 480, 3), np.uint8))
    assert np.allclose(got[:4], (75, 50, 105, 60))  # and not the tall one
    assert tiles == [(640, 640, 3)] * 2


def test_wide_plates_need_a_higher_score():
    assert b._is_plate(box(0, 0, 40, 12, 0.06)) and not b._is_plate(box(0, 0, 60, 18, 0.06))
    assert b._is_plate(box(0, 0, 60, 18, 0.12)) and not b._is_plate(box(0, 0, 200, 50, 0.12))


def test_boxes_of_the_plate_model_come_back_in_pixels_of_its_tile(monkeypatch):
    class Session:
        def run(self, _, given):
            assert given["images"].shape == (1, 3, 640, 640) and given["images"].max() == 1
            return np.float32([[[0.0]]]), np.float32([[[0.5, 0.25, 0.1, 0.05]]])

    monkeypatch.setattr(b, "_session", lambda name: Session())
    (got,) = b._plates_in(np.full((640, 640, 3), 255, np.uint8))
    assert np.allclose(got, (288, 144, 352, 176, 0.5), atol=1e-3)


@pytest.mark.parametrize(
    ("size", "most"), [((720, 1280), 2), ((960, 1280), 4), ((480, 640), 1), ((3000, 4000), 35)]
)
def test_plates_are_searched_near_full_size_in_few_tiles(size, most):
    scale = b._tile_scale(*size)
    assert 0.85 <= scale <= 1.25
    assert len(b._starts(round(size[0] * scale))) * len(b._starts(round(size[1] * scale))) <= most
