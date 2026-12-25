from __future__ import annotations

import struct
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from PIL import ExifTags, Image

from agentmap.core import AgentMapError, LatLon, distance
from agentmap.finds import geotags

E, G = ExifTags.Base, ExifTags.GPS


def tagged(tmp_path, *, gps=None, shot=None, base=None, size=(400, 300)):
    """A JPEG with the given EXIF fields, opened again."""
    exif = Image.Exif()
    exif.update(base or {})
    exif.get_ifd(ExifTags.IFD.GPSInfo).update(gps or {})
    exif.get_ifd(ExifTags.IFD.Exif).update(shot or {})
    path = tmp_path / "photo.jpg"
    Image.new("RGB", size).save(path, exif=exif)
    return Image.open(path)


GPS = {
    G.GPSLatitudeRef: "S",
    G.GPSLatitude: (33.0, 51.0, 24.0),
    G.GPSLongitudeRef: "E",
    G.GPSLongitude: (151.0, 12.0, 36.0),
    G.GPSAltitudeRef: b"\x00",
    G.GPSAltitude: 12.5,
    G.GPSImgDirectionRef: "T",
    G.GPSImgDirection: 271.5,
    G.GPSHPositioningError: 4.5,
}


def test_a_phone_photo_tells_place_direction_and_time(tmp_path):
    shot = {
        E.DateTimeOriginal: "2024:05:01 14:30:00",
        E.OffsetTimeOriginal: "+10:00",
        E.FocalLengthIn35mmFilm: 26,
    }
    tags = geotags.photo_tags(tagged(tmp_path, gps=GPS, shot=shot, base={E.Make: "Maker", E.Model: "One"}))
    camera = tags.camera
    assert (camera.position.lat, camera.position.lon) == pytest.approx((-33.85667, 151.21), abs=1e-5)
    assert (camera.position.alt, tags.altitude_is) == (12.5, "sea_level")
    assert (camera.heading, camera.position_error_m) == (271.5, 4.5)
    assert camera.hfov == pytest.approx(67.3, abs=0.1)  # 4:3 cuts less off the sides than 3:2
    assert tags.taken_at.astimezone(UTC) == datetime(2024, 5, 1, 4, 30, tzinfo=UTC)
    assert (tags.make, tags.model) == ("Maker", "One")


def test_what_is_not_recorded_stays_unknown(tmp_path):
    shot = {E.DateTimeOriginal: "2024:05:01 14:30:00"}
    tags = geotags.photo_tags(tagged(tmp_path, shot=shot, gps={**GPS, G.GPSImgDirectionRef: "M"}))
    assert tags.taken_at is None and tags.taken_local == datetime(2024, 5, 1, 14, 30)
    assert tags.camera.heading is None and tags.heading_magnetic == 271.5
    assert tags.camera.hfov is None
    utc = {G.GPSDateStamp: "2024:05:01", G.GPSTimeStamp: (4.0, 30.0, 1.0)}
    tags = geotags.photo_tags(tagged(tmp_path, shot=shot, gps=utc))
    assert tags.taken_at == datetime(2024, 5, 1, 4, 30, 1, tzinfo=UTC)
    assert tags.camera.position is None


def test_nonsense_in_exif_is_ignored(tmp_path):
    zero = {**GPS, G.GPSLatitude: (0.0, 0.0, 0.0), G.GPSLongitude: (0.0, 0.0, 0.0)}
    assert geotags.photo_tags(tagged(tmp_path, gps=zero)).camera.position is None
    assert geotags.photo_tags(tagged(tmp_path, gps={**GPS, G.GPSStatus: "V"})).camera.position is None
    shot = {E.DateTimeOriginal: "0000:00:00 00:00:00", E.FocalLengthIn35mmFilm: 0}
    tags = geotags.photo_tags(tagged(tmp_path, shot=shot))
    assert tags.taken_local is None and tags.camera.hfov is None


def test_a_focal_length_does_not_describe_a_cropped_picture(tmp_path):
    shot = {E.FocalLengthIn35mmFilm: 26, E.ExifImageWidth: 4000, E.ExifImageHeight: 3000}
    assert geotags.photo_tags(tagged(tmp_path, shot=shot)).camera.hfov  # only made smaller
    assert geotags.photo_tags(tagged(tmp_path, shot=shot, size=(400, 200))).camera.hfov is None
    upright = geotags.photo_tags(tagged(tmp_path, shot=shot, base={E.Orientation: 6}))
    assert upright.camera.hfov == pytest.approx(53.1, abs=0.2)


@pytest.mark.parametrize(
    ("text", "lat", "lon", "alt"),
    [
        ("+48.8606+002.3376+035.000/", 48.8606, 2.3376, 35),
        ("-33.8568+151.2153/", -33.8568, 151.2153, None),
        ("+4851.636-00220.256/", 48.8606, -2.3376, None),
        ("+485138.2+0022015.4/", 48.86061, 2.33761, None),
    ],
)
def test_quicktime_locations(text, lat, lon, alt):
    found = geotags.iso6709(text)
    assert (found.lat, found.lon) == pytest.approx((lat, lon), abs=1e-5) and found.alt == alt


def test_quicktime_locations_that_say_nothing():
    assert all(geotags.iso6709(t) is None for t in (None, "", "somewhere", "+00.0000+000.0000/", "+95+010/"))


START = datetime(2024, 5, 1, 12, tzinfo=UTC)


def write_gpx(path, points):
    """Points are (seconds, lat, lon)."""
    body = "".join(
        f'<trkpt lat="{lat}" lon="{lon}"><ele>30</ele><time>{(START + timedelta(seconds=s)).isoformat()}</time></trkpt>'
        for s, lat, lon in points
    )
    path.write_text(
        f'<gpx xmlns="http://www.topografix.com/GPX/1/1"><trk><trkseg>{body}</trkseg></trk></gpx>'
    )
    return path


def test_a_doubtful_clock_costs_what_the_track_covers_in_that_time(tmp_path):
    step = 10 / 111_320  # ten metres of latitude: standing until second 10, then driving at 10 m/s
    rows = [(s, 48 + max(0, s - 10) * step, 2) for s in range(31)]
    track, t0 = geotags.gpx(write_gpx(tmp_path / "d.gpx", rows)), START.timestamp()
    cost = lambda s: track.at(t0 + s, 2).error_m - track.at(t0 + s).error_m  # noqa: E731
    assert cost(5) == 0
    assert cost(9.5) == pytest.approx(15, abs=0.3)  # still standing, but two seconds later it was driving
    assert cost(20) == pytest.approx(20, abs=0.3)


def test_a_gpx_track_is_interpolated_and_never_extended(tmp_path):
    step = 1.4 / 111_320  # a walker's second, in degrees of latitude
    track = geotags.gpx(
        write_gpx(tmp_path / "w.gpx", [(0, 48, 2), (10, 48 + 10 * step, 2), (70, 48 + 70 * step, 2)])
    )
    t0 = START.timestamp()
    assert track.at(t0 - 1) is None and track.at(t0 + 71) is None
    on, near, far = (track.at(t0 + s) for s in (10, 12, 40))
    assert on.gap_s == 0 and on.error_m < near.error_m < far.error_m
    assert far.error_m == pytest.approx(geotags.GPS_ERROR_M + 15, abs=0.2)
    assert distance(LatLon(lat=48, lon=2), far.at) == pytest.approx(56, abs=0.5)


def test_direction_of_travel_needs_travel(tmp_path):
    step = 1.4 / 111_320
    walk = [(s, 48.0, 2 + s * step / np.cos(np.radians(48))) for s in range(30)]
    wait = [(s, 48.0 + 1e-6 * (s % 3), walk[-1][2]) for s in range(30, 90)]
    track = geotags.gpx(write_gpx(tmp_path / "w.gpx", walk + wait))
    t0 = START.timestamp()
    assert track.course(t0 + 15) == pytest.approx(90, abs=0.5)
    assert track.course(t0 + 60) is None  # standing
    assert track.course(t0 + 200) is None  # after the end
    assert track.heading(t0 + 15) is None  # a logger does not know where the camera looks


def test_unusable_gpx_files_say_why(tmp_path):
    path = tmp_path / "x.gpx"
    for body, why in [
        ("<gpx><trk>", "cannot read"),
        ('<gpx><trkpt lat="1" lon="2"/></gpx>', "with a time"),
        ('<!DOCTYPE g [<!ENTITY a "b">]><gpx/>', "entities"),
    ]:
        path.write_text(body)
        with pytest.raises(AgentMapError, match=why):
            geotags.gpx(path)


def klv(key: str, kind: str, size: int, count: int, body: bytes) -> bytes:
    head = key.encode() + (kind.encode() or b"\0") + struct.pack(">BH", size, count)
    return head + body + b"\0" * (-len(body) % 4)


def nest(key: str, body: bytes) -> bytes:
    return klv(key, "", 1, len(body), body)


def gps5(points, fix=3, precision=150, clock=b"240501120000.500"):
    rows = b"".join(struct.pack(">5i", int(a * 1e7), int(b * 1e7), 35000, 1400, 1400) for a, b in points)
    stream = (
        klv("GPSF", "L", 4, 1, struct.pack(">I", fix))
        + klv("GPSU", "U", 16, 1, clock)
        + klv("GPSP", "S", 2, 1, struct.pack(">H", precision))
        + klv("SCAL", "l", 4, 5, struct.pack(">5i", 10**7, 10**7, 1000, 1000, 100))
        + klv("GPS5", "l", 20, len(points), rows)
    )
    return nest("DEVC", klv("DVNM", "c", 6, 1, b"Camera") + nest("STRM", stream))


def test_gopro_gps5():
    points = [(33.0 + i * 1e-5, -117.0) for i in range(10)]
    track = geotags.gopro([(0.0, 1.0, gps5(points, fix=0)), (1.0, 1.0, gps5(points))])
    assert track.clock == "video" and track.starts_at == datetime(2024, 5, 1, 11, 59, 59, 500000, tzinfo=UTC)
    assert track.at(0.5) is None  # no fix yet
    found = track.at(1.35)
    assert (found.at.lat, found.at.lon, found.at.alt) == pytest.approx((33.000035, -117.0, 35.0), abs=1e-6)
    assert found.error_m == pytest.approx(1.5 * geotags.GPS_ERROR_M, abs=0.2)
    assert geotags.gopro([(0.0, 1.0, gps5(points, precision=9999))]) is None  # the receiver knows nothing


def test_gopro_gps9():
    row = (int(33.5e7), int(-117.5e7), 35000, 1400, 140, 8887, 43_200_000, 120, 3)
    stream = (
        klv("TYPE", "c", 1, 9, b"lllllllSS")
        + klv("SCAL", "l", 4, 9, struct.pack(">9i", 10**7, 10**7, 1000, 1000, 100, 1, 1000, 100, 1))
        + klv("GPS9", "?", 32, 2, struct.pack(">7iHH", *row) * 2)
    )
    track = geotags.gopro([(0.0, 1.0, nest("DEVC", nest("STRM", stream)))])
    assert tuple(track.points[0]) == pytest.approx((33.5, -117.5, 35.0))
    assert track.starts_at == datetime(2024, 5, 1, 12, tzinfo=UTC)


def test_damaged_telemetry_is_no_position():
    whole = gps5([(33.0, -117.0)] * 4)
    assert geotags.gopro([(0.0, 1.0, whole[:60])]) is None
    assert geotags.gopro([(0.0, 1.0, bytes(range(256)))]) is None


def test_dji_subtitles_old_and_new():
    new = (
        "1\n00:00:00,000 --> 00:00:00,033\n<font>[iso: 100] [latitude: 25.3575] [longitude: 55.3880] "
        "[rel_alt: 1.5 abs_alt: 21.4] [gb_yaw: -90.0 gb_pitch: 0.0]</font>\n\n"
        "2\n00:00:01,000 --> 00:00:01,033\n[latitude: 25.3576] [longitude: 55.3880] [rel_alt: 1 abs_alt: 21.0]\n"
    )
    track = geotags.dji(new)
    assert tuple(track.points[0]) == pytest.approx((25.3575, 55.3880, 21.4))
    assert track.heading(0.1) == 270 and track.clock == "video"
    old = "1\n00:00:00,000 --> 00:00:01,000\nF/2.8, GPS (55.3880, 25.3575, 15), D 1.2m\n"
    assert tuple(geotags.dji(old).points[0][:2]) == pytest.approx((25.3575, 55.3880))
    assert geotags.dji("1\n00:00:00,000 --> 00:00:01,000\nHello\n") is None
