from __future__ import annotations

import hashlib
import shutil
import subprocess
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from PIL import ExifTags, Image, ImageCms, ImageDraw

from agentmap.core import AgentMapError, License, Provenance, View, Workspace
from agentmap.finds.footage import Footage, import_footage

E, G = ExifTags.Base, ExifTags.GPS
START = datetime(2024, 5, 1, 12, tzinfo=UTC)
STEP = 1.4 / 111_320  # a walker's second, in degrees of latitude
video = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs the ffmpeg programs")


def scene(seed: int, size=(800, 600)) -> Image.Image:
    rng = np.random.default_rng(seed)
    image = Image.new("RGB", size, (150, 170, 190))
    draw = ImageDraw.Draw(image)
    for _ in range(size[0] // 3):
        x, y, w, h = rng.integers(0, size[0]), rng.integers(0, size[1]), *rng.integers(12, 60, 2)
        draw.rectangle((x, y, x + w, y + h), fill=tuple(int(c) for c in rng.integers(20, 240, 3)))
    return image


def photo(path, seed, *, second=0, zone="+00:00", gps=None, orientation=1, **save):
    exif = Image.Exif()
    exif[E.Orientation] = orientation
    exif[E.Make], exif[E.Model] = "Maker", "One"
    shot = exif.get_ifd(ExifTags.IFD.Exif)
    shot[E.DateTimeOriginal] = (START + timedelta(seconds=second)).strftime("%Y:%m:%d %H:%M:%S")
    shot[E.BodySerialNumber] = "SERIAL-123"
    if zone:
        shot[E.OffsetTimeOriginal] = zone
    if gps:
        exif.get_ifd(ExifTags.IFD.GPSInfo).update(
            {
                G.GPSLatitudeRef: "N",
                G.GPSLatitude: (gps[0], 0.0, 0.0),
                G.GPSLongitudeRef: "E",
                G.GPSLongitude: (gps[1], 0.0, 0.0),
                G.GPSImgDirectionRef: "T",
                G.GPSImgDirection: 45.0,
            }
        )
    scene(seed).save(path, exif=exif, quality=92, **save)


def gpx(path, seconds):
    points = "".join(
        f'<trkpt lat="{48 + s * STEP}" lon="2"><time>{(START + timedelta(seconds=s)).isoformat()}</time></trkpt>'
        for s in seconds
    )
    path.write_text(f"<gpx><trk><trkseg>{points}</trkseg></trk></gpx>")
    return path


@pytest.fixture
def folder(tmp_path):
    path = tmp_path / "my pictures"
    path.mkdir()
    return path


@pytest.fixture
def ws(tmp_path):
    return Workspace(tmp_path / "ws")


def digests(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}


def test_a_folder_of_photos(folder, ws, tmp_path):
    photo(folder / "b.jpg", 1, second=0, gps=(48.5, 2.5))
    photo(folder / "a.jpg", 2, second=10)
    photo(folder / "c.jpg", 3, second=20, orientation=6)
    scene(1).resize((400, 300)).save(folder / "sent-by-messenger.jpg", quality=40)
    shutil.copy(folder / "a.jpg", folder / "a copy.jpg")
    (folder / "broken.jpg").write_bytes(b"\xff\xd8\xff\xe0 no")
    (folder / "raw.dng").write_bytes(b"II*")
    (folder / "letter.pdf").write_bytes(b"%PDF")
    (folder / ".hidden.jpg").write_bytes(b"x")
    before = digests(folder)
    result = import_footage(ws, folder)

    views = {v.id: v for v in ws.all("views", View)}
    ordered = [views[i] for i in result.view_ids]
    assert [v.extra["file"] for v in ordered] == ["b.jpg", "a.jpg", "c.jpg"]  # by time, not by name
    assert [v.extra["order"] for v in ordered] == [0, 1, 2]
    assert result.dropped == {"not a photo or video": 1, "identical file": 1, "same picture again": 1}
    assert {r.file for r in result.rejected} == {"broken.jpg", "raw.dng"}
    first, second, third = ordered
    assert first.camera.heading == 45 and first.extra["heading_source"] == "device"
    assert first.extra["position_source"] == "exif" and first.extra["camera_model"] == "Maker One"
    assert second.camera.position is None and second.camera.heading is None
    assert (third.width, third.height) == (600, 800) == Image.open(ws.path(third.path)).size
    assert first.provenance.license.id == "LicenseRef-user-provided"
    assert [g.what for g in result.gaps] == ["position of 2 of 3 photos"]

    assert digests(folder) == before
    for file in ws.root.rglob("*"):
        if file.is_file():
            body = file.read_bytes()
            assert b"SERIAL-123" not in body and str(tmp_path / "my pictures").encode() not in body


def test_running_twice_changes_nothing(folder, ws):
    photo(folder / "a.jpg", 1)
    photo(folder / "b.jpg", 2)
    first = import_footage(ws, folder)
    lines = (ws.root / "records" / "views.jsonl").read_text()
    assert import_footage(ws, folder) == first
    assert (ws.root / "records" / "views.jsonl").read_text() == lines
    assert len(ws.all("footage", Footage)) == 1
    again = import_footage(ws, folder, max_views=1)  # other options are another selection of the same views
    assert again.id != first.id and set(again.view_ids) <= set(first.view_ids)
    assert again.dropped["over max_views"] == 1


def test_photos_are_placed_on_a_track(folder, ws):
    photo(folder / "a.jpg", 1, second=10)
    photo(folder / "b.jpg", 2, second=500)
    gpx(folder / "walk.gpx", range(0, 60))
    result = import_footage(ws, folder)
    inside, after = (ws.get("views", View, i) for i in result.view_ids)
    assert (
        inside.camera.position.lat == pytest.approx(48 + 10 * STEP)
        and inside.extra["position_source"] == "gpx"
    )
    assert inside.camera.heading is None  # walking north does not mean photographing north
    assert after.camera.position is None


def test_a_time_without_a_zone_is_not_guessed(folder, ws):
    photo(folder / "a.jpg", 1, second=7210, zone=None)
    track = gpx(folder.parent / "walk.gpx", range(0, 60))
    unknown = import_footage(ws, folder, track=track)
    view = ws.get("views", View, unknown.view_ids[0])
    assert view.camera.position is None and view.provenance.captured_at is None
    assert view.extra["captured_local"] == "2024-05-01T14:00:10"
    assert "clock_offset_s" in unknown.gaps[0].why
    known = import_footage(ws, folder, track=track, clock_offset_s=-7200)
    assert ws.get("views", View, known.view_ids[0]).camera.position.lat == pytest.approx(48 + 10 * STEP)


def test_footage_from_the_emirates_works_and_says_that_it_stays_here(folder, ws):
    photo(folder / "a.jpg", 1, gps=(24, 54))  # open desert
    photo(folder / "b.jpg", 2, gps=(48, 2))
    result = import_footage(ws, folder)
    assert len(result.view_ids) == 2
    assert all(ws.path(ws.get("views", View, i).path).exists() for i in result.view_ids)
    assert ws.get("views", View, result.view_ids[0]).camera.position.lat == 24
    said = [g.why for g in result.gaps if g.what == "sharing this footage"]
    assert said == [
        "Footage from the United Arab Emirates stays on this machine and cannot be shared through Agent Map."
    ]
    (folder / "a.jpg").unlink()
    assert not any(g.what == "sharing this footage" for g in import_footage(ws, folder).gaps)


@video
def test_a_video_that_only_knows_its_start_in_the_emirates(film, ws):
    there = film.with_name("there.mp4")
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        film,
        "-c",
        "copy",
        "-metadata",
        "location=+24.0000+054.0000/",
        there,
    ]
    subprocess.run(command, check=True)
    result = import_footage(ws, there)
    assert result.view_ids and result.sources[0].start_location.lat == 24
    assert result.gaps[0].what == "sharing this footage"


def test_open_material_keeps_its_licence(folder, ws):
    photo(folder / "a.jpg", 1)
    given = Provenance(source="archive", url="https://example.org/1", license=License(id="CC-BY-4.0"))
    view = ws.get("views", View, import_footage(ws, folder, license=given).view_ids[0])
    assert view.provenance.license.id == "CC-BY-4.0" and view.provenance.url == "https://example.org/1"


def test_wide_colours_are_converted(folder, ws):
    # An sRGB profile keeps values, so a picture whose profile is broken or plain comes out as it went in.
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    photo(folder / "a.jpg", 1, icc_profile=profile)
    photo(folder / "b.jpg", 2, icc_profile=b"nonsense")
    for id in import_footage(ws, folder).view_ids:
        view = ws.get("views", View, id)
        given, made = (
            np.asarray(Image.open(p), float) for p in (folder / view.extra["file"], ws.path(view.path))
        )
        assert np.abs(given - made).mean() < 2 and "icc_profile" not in Image.open(ws.path(view.path)).info


def test_nothing_to_use_says_why(folder, ws):
    with pytest.raises(AgentMapError, match="no photo or video"):
        import_footage(ws, folder)
    (folder / "x.jpg").write_bytes(b"no")
    with pytest.raises(AgentMapError, match="x.jpg"):
        import_footage(ws, folder)
    with pytest.raises(AgentMapError, match="no such file"):
        import_footage(ws, folder / "missing")


SIDEWAYS = "crop=640:360:x='300*t':y=20"
AHEAD = "zoompan=z='1.25*exp(0.3*on/30)':x='(iw-iw/zoom)/2':y='(ih-ih/zoom)/2':d=1:s=640x360:fps=30"


@pytest.fixture
def film(folder, request):
    """Four seconds of moving past a scene, or towards it, begun ten seconds into the walk."""
    motion = getattr(request, "param", SIDEWAYS)
    scene(4, (2400, 400) if motion == SIDEWAYS else (1600, 900)).save(folder / "scene.png")
    began = (START + timedelta(seconds=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
    path = folder / "film.mp4"
    source = ["-loop", "1", "-r", "24", "-t", "4", "-i", folder / "scene.png"]
    encode = ["-vf", f"{motion},format=yuv420p", "-c:v", "libx264", "-preset", "ultrafast"]
    tags = ["-metadata", f"creation_time={began}", "-metadata", "location=+48.0000+002.0000/"]
    subprocess.run(["ffmpeg", "-v", "error", *map(str, [*source, *encode, *tags, path])], check=True)
    (folder / "scene.png").unlink()
    return path


@video
@pytest.mark.parametrize("film", [AHEAD], indirect=True)
def test_a_filmed_walk_with_a_track_can_be_walked(film, ws):
    result = import_footage(ws, film, track=gpx(film.with_name("walk.gpx"), range(0, 60)))
    views = [ws.get("views", View, i) for i in result.view_ids]
    assert len(views) > 3 and result.segments[0].continuous
    for i, v in enumerate(views):
        # The file keeps its start in whole seconds, so half a second is added.
        assert v.camera.position.lat == pytest.approx(48 + (10.5 + v.extra["t"]) * STEP, abs=1e-7)
        assert v.camera.heading == pytest.approx(0, abs=0.1) or v.camera.heading == pytest.approx(
            360, abs=0.1
        )
        assert v.extra["heading_source"] == "travel_direction"
        assert (v.extra["sequence"], v.extra["index"]) == (v.extra["video_id"], i)
        assert (v.provenance.captured_at - START).total_seconds() == pytest.approx(10 + v.extra["t"])
    assert any("direction of travel" in g.why for g in result.gaps)


@video
def test_walking_past_is_not_looking_ahead(film, ws):
    result = import_footage(ws, film, track=gpx(film.with_name("walk.gpx"), range(0, 60)))
    view = ws.get("views", View, result.view_ids[2])
    assert view.camera.position and view.camera.heading is None and "heading_source" not in view.extra
    assert min(view.extra["travel_direction"], 360 - view.extra["travel_direction"]) < 0.1
    assert any("elsewhere than ahead" in g.why for g in result.gaps)


@video
def test_where_recording_started_is_not_where_the_frames_are(film, ws):
    photo(film.with_name("photo.jpg"), 9, second=0)
    result = import_footage(ws, film.parent)
    views = [ws.get("views", View, i) for i in result.view_ids]
    assert views[0].extra["file"] == "photo.jpg" and len(result.segments) == 2
    assert all(v.camera.position is None and v.camera.heading is None for v in views)
    source = next(s for s in result.sources if s.kind == "video")
    assert source.start_location.lat == 48
    assert any("only says where recording started" in g.why for g in result.gaps)


@video
def test_a_subtitle_file_beside_the_video_places_it(film, ws):
    cues = "".join(
        f"{s}\n00:00:0{s},000 --> 00:00:0{s},900\n[latitude: {48 + s * STEP}] [longitude: 2.0] [gb_yaw: 90.0]\n\n"
        for s in range(6)
    )
    film.with_suffix(".SRT").write_text(cues)
    view = ws.get("views", View, import_footage(ws, film).view_ids[-1])
    assert view.extra["position_source"] == "embedded_track"
    assert view.camera.heading == 90 and view.extra["heading_source"] == "device"
