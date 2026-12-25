from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from agentmap.core import AgentMapError
from agentmap.finds import frames

pytestmark = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs the ffmpeg programs"
)


def scenery(path: Path, seed: int, size=(3000, 400)) -> Path:
    rng = np.random.default_rng(seed)
    image = Image.new("RGB", size, (150, 170, 190))
    draw = ImageDraw.Draw(image)
    for _ in range(size[0] // 3):
        x, y, w, h = rng.integers(0, size[0]), rng.integers(0, size[1]), *rng.integers(12, 60, 2)
        draw.rectangle((x, y, x + w, y + h), fill=tuple(int(c) for c in rng.integers(20, 240, 3)))
    image.save(path)
    return path


def ffmpeg(*args) -> None:
    subprocess.run(["ffmpeg", "-y", "-v", "error", *map(str, args)], check=True)


@pytest.fixture(scope="module")
def walk(tmp_path_factory) -> Path:
    """30 frames a second: 1 s still, 3 s moving 300 pixels a second, then a cut and 1 s of another scene."""
    folder = tmp_path_factory.mktemp("walk")
    a, b = scenery(folder / "a.png", 1), scenery(folder / "b.png", 2)
    graph = (
        "[0:v]crop=640:360:x='300*clip(t-1,0,3)':y=20[a];[1:v]crop=640:360:x=100:y=20[b];"
        "[a][b]concat=n=2:v=1:a=0,format=yuv420p[v]"
    )
    source = ["-loop", 1, "-r", 30]
    ffmpeg(
        *(*source, "-t", 4, "-i", a, *source, "-t", 1, "-i", b, "-filter_complex", graph, "-map", "[v]"),
        *("-c:v", "libx264", "-preset", "ultrafast", "-crf", 18, folder / "walk.mp4"),
    )
    return folder / "walk.mp4"


@pytest.fixture(scope="module")
def found(walk, tmp_path_factory) -> list[frames.Frame]:
    return frames.extract(walk, tmp_path_factory.mktemp("frames"))


def test_frames_are_chosen_by_movement(found):
    first = [f for f in found if f.segment == 0]
    # Nothing while standing; then 900 pixels at 65 to 85 % of 640 make 4 to 9 more.
    assert sum(f.t < 1 for f in found) == 1
    assert 5 <= len(first) <= 10
    for a, b in zip(first, first[1:], strict=False):
        moved = 300 * (min(b.t, 4) - max(a.t, 1))
        assert 0.6 <= b.overlap <= 0.9 and b.overlap == pytest.approx(1 - moved / 640, abs=0.04)
    assert {f.segment for f in found} == {0, 1}
    assert next(f for f in found if f.segment == 1).t == pytest.approx(4, abs=0.5)
    assert next(f for f in found if f.segment == 1).overlap is None
    assert all(f.path.exists() and Image.open(f.path).size == (640, 360) for f in found)


def test_each_file_shows_the_moment_it_claims(walk, found):
    scene = np.asarray(Image.open(walk.with_name("a.png")).convert("L"), float)
    for frame in found:
        if frame.segment == 0:
            x = round(300 * max(0.0, frame.t - 1))
            seen = np.asarray(Image.open(frame.path).convert("L"), float)
            right, wrong = (np.abs(scene[20:380, x + d : x + d + 640] - seen).mean() for d in (0, 20))
            assert right < 6 < wrong


def test_a_part_and_a_limit(walk, tmp_path):
    part = frames.extract(walk, tmp_path / "part", start=1.5, end=3)
    assert part and all(1.5 <= f.t <= 3.05 for f in part)
    few = frames.extract(walk, tmp_path / "few", max_frames=3)
    assert len(few) == 3 and few[0].t < few[1].t < few[2].t


def test_variable_frame_rate_keeps_true_times(walk, tmp_path):
    uneven = tmp_path / "uneven.mkv"
    # Every third frame only during the walk, and the file starts at 7 s instead of 0.
    keep = "select='lt(t,1.5)+not(mod(n,3))',setpts=PTS+7/TB"
    ffmpeg("-i", walk, "-vf", keep, "-fps_mode", "vfr", "-c:v", "libx264", "-preset", "ultrafast", uneven)
    scene = np.asarray(Image.open(walk.with_name("a.png")).convert("L"), float)
    chosen = [f for f in frames.extract(uneven, tmp_path / "out") if f.segment == 0]
    offset = chosen[0].t if chosen[0].t > 5 else 0
    assert len(chosen) > 4
    for frame in chosen[1:]:
        x = round(300 * (frame.t - (7 if offset else 0) - 1))
        seen = np.asarray(Image.open(frame.path).convert("L"), float)
        assert np.abs(scene[20:380, x : x + 640] - seen).mean() < 8


def test_rotation_is_applied(walk, tmp_path):
    turned = tmp_path / "turned.mp4"
    ffmpeg("-display_rotation", 90, "-i", walk, "-c", "copy", turned)
    info = frames.probe(turned)
    assert (info.width, info.height) == (360, 640)
    assert Image.open(frames.extract(turned, tmp_path / "out")[0].path).size == (360, 640)


def test_probe_reads_what_phones_write(walk, tmp_path):
    phone = tmp_path / "phone.mov"
    tags = {
        "com.apple.quicktime.location.ISO6709": "+48.8606+002.3376+035.000/",
        "com.apple.quicktime.creationdate": "2024-05-01T14:30:00+0200",
        "com.apple.quicktime.make": "Apple",
        "com.apple.quicktime.model": "Phone",
    }
    given = [x for k, v in tags.items() for x in ("-metadata", f"{k}={v}")]
    ffmpeg("-i", walk, "-c", "copy", "-movflags", "use_metadata_tags", *given, phone)
    info = frames.probe(phone)
    assert info.location.lat == pytest.approx(48.8606) and info.make == "Apple"
    assert info.created.isoformat() == "2024-05-01T14:30:00+02:00"
    assert info.fps == 30 and info.duration_s == pytest.approx(5, abs=0.1)


def test_files_that_are_no_video(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"nothing" * 100)
    with pytest.raises(AgentMapError, match="bad.mp4") as e:
        frames.probe(bad)
    assert str(tmp_path) not in str(e.value)
    # A playlist in disguise must not make ffmpeg open other files.
    bad.write_text(f"#EXTM3U\n#EXTINF:1,\n{tmp_path}/other.ts\n")
    with pytest.raises(AgentMapError):
        frames.probe(bad)
    with pytest.raises(AgentMapError, match="no such file"):
        frames.probe(tmp_path / "missing.mp4")


def pick(overlap: float | None, sharpness: float = 0.7, segment: int = 0) -> frames.Pick:
    return frames.Pick(0, 0.0, sharpness, segment, overlap)


def test_thinning_takes_the_most_redundant_first():
    picks = [pick(None), pick(0.7), pick(0.95), pick(0.9), pick(0.65), pick(None, segment=1)]
    left = frames.thin(picks, 5)
    assert [p.overlap for p in left] == [None, 0.7, 0.855, 0.65, None]
    assert len(frames.thin(picks, 1)) == 1


def test_blurred_frames_go_unless_they_hold_the_segment_together():
    sharp = [pick(None), pick(0.8), pick(0.8, 0.2), pick(0.8), pick(0.8)]
    assert [p.overlap for p in frames._tidy(sharp)] == [None, 0.8, 0.64, 0.8]
    needed = [pick(None), pick(0.8), pick(0.65, 0.2), pick(0.65), pick(0.8)]
    assert frames._tidy(needed) == needed
    assert frames._tidy([pick(None, 0.1), pick(0.8), pick(0.8)])[0].overlap is None


def test_hdr_becomes_ordinary_brightness_and_colour():
    def code(signal: float) -> np.ndarray:
        return np.full((1, 1, 3), round(signal * 65535), np.uint16)

    # BT.2408: 75 % HLG and 58 % PQ are diffuse white; 38 % of either is an 18 % grey card.
    for transfer, white, grey in (("hlg", 0.75, 0.38), ("pq", 0.58, 0.38)):
        assert frames.to_sdr(code(white), transfer).mean() == pytest.approx(237, abs=4)
        assert frames.to_sdr(code(grey), transfer).mean() == pytest.approx(103, abs=8)
        assert frames.to_sdr(code(0), transfer).max() == 0
        assert frames.to_sdr(code(1), transfer).min() >= 253
    ramp = np.repeat(np.linspace(0, 65535, 500).astype(np.uint16)[None, :, None], 3, 2)
    assert (np.diff(frames.to_sdr(ramp, "hlg")[0, :, 1].astype(int)) >= 0).all()
