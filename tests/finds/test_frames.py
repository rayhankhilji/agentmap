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
    # One for each half second of movement; a pause counts from a second after the camera stops.
    assert sum(f.t < 0.8 for f in found) <= 2
    assert 5 <= len(first) <= 9
    for a, b in zip(first, first[1:], strict=False):
        moved = 300 * (max(b.t, 1) - max(a.t, 1))
        assert b.overlap >= 0.5 and b.overlap == pytest.approx(1 - moved / 640, abs=0.04)
    assert {f.segment for f in found} == {0, 1}
    assert next(f for f in found if f.segment == 1).t == pytest.approx(4, abs=0.5)
    assert next(f for f in found if f.segment == 1).overlap is None
    assert all(f.path.exists() and Image.open(f.path).size == (640, 360) for f in found)


def test_a_quick_turn_is_followed(walk):
    scene = np.asarray(Image.open(walk.with_name("a.png")).convert("L"))
    a, b = (frames._Look(scene[20:380, x : x + 640].tobytes(), (360, 640)) for x in (300, 460))
    link = frames._link(a, b)
    assert link == pytest.approx(np.array([[0, 0], [-0.25, 0]]), abs=0.005)
    assert frames._link(a, frames._Look(scene[20:380, 2000:2640].tobytes(), (360, 640))) is None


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
        x = round(300 * max(0, frame.t - (7 if offset else 0) - 1))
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


def surveyed(shift, sharpness=None, segment=None) -> frames.Survey:
    """Ten looks a second, with the picture moving sideways as given."""
    n = len(shift)
    return frames.Survey(
        pts=np.arange(n),
        t=np.arange(n) / 10,
        sharpness=np.full(n, 0.7) if sharpness is None else sharpness,
        segment=np.zeros(n, int) if segment is None else segment,
        zoom=np.zeros((n, 2)),
        shift=np.stack([shift, np.zeros(n)], 1),
        size=np.array([1.0, 0.75]),
        blank=0,
    )


def test_even_in_time_but_not_while_standing():
    walk = np.concatenate([np.arange(50), np.full(100, 49), np.arange(49, 99)]) * 0.03
    [picks] = frames.choose([surveyed(walk)])
    times = np.array([p.t for p in picks])
    assert ((times > 6) & (times < 14)).sum() <= 1
    before = np.diff(times[times < 4])
    assert before == pytest.approx(0.5, abs=0.11)


def test_a_quick_turn_adds_frames():
    turn = np.concatenate(
        [np.arange(30) * 0.01, 0.3 + np.arange(10) * 0.3, np.full(30, 3.0) + np.arange(30) * 0.01]
    )
    [picks] = frames.choose([surveyed(turn)])
    assert all(p.overlap >= 0.5 for p in picks[1:])
    assert sum(3 <= p.t < 4 for p in picks) >= 5


def test_looking_ahead_is_told_from_looking_aside():
    def told(slide: float, segment=None) -> set[bool | None]:
        seen = surveyed(np.arange(60) * slide, segment=segment)
        seen.zoom += np.arange(60)[:, None] * 0.01
        return {p.ahead for p in frames.choose([seen])[0]}

    assert told(0.001) == {True}
    assert told(0.01) == {False}  # growing, but sliding as much: half to the side
    assert told(0.0, segment=np.arange(60) // 15) == {None}  # 1.5 seconds are too short to tell


def test_a_limit_spreads_frames_over_all_videos():
    walk = np.arange(300) * 0.02
    a, b = frames.choose([surveyed(walk), surveyed(walk[:100])], 20)
    assert 18 <= len(a) + len(b) <= 20 and len(a) == pytest.approx(3 * len(b), abs=2)
    cuts = surveyed(walk, segment=np.arange(300) // 10)
    [few] = frames.choose([cuts], 7)
    assert len(few) == 7 and few[0].t < 1 and few[-1].t > 29


def test_the_sharpest_near_by_is_taken_and_blurred_stretches_are_not():
    sharpness = np.where(np.arange(100) % 3 == 1, 0.7, 0.4)
    [picks] = frames.choose([surveyed(np.arange(100) * 0.02, sharpness)])
    assert all(p.sharpness == 0.7 for p in picks)
    sharpness = np.where((np.arange(100) > 40) & (np.arange(100) < 55), 0.2, 0.7)
    [picks] = frames.choose([surveyed(np.arange(100) * 0.02, sharpness)])
    assert all(p.sharpness == 0.7 for p in picks)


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
