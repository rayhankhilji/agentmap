"""Read where and when a picture was taken from what cameras and loggers write down.

Pure parsers: photo EXIF, GPX files, GoPro telemetry (GPMF), DJI subtitles, QuickTime location strings. What a
file does not say stays None. A local time without its offset is reported as local and never turned into UTC.
"""

from __future__ import annotations

import math
import re
import struct
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import numpy as np
from PIL import ExifTags, Image
from pydantic import BaseModel, Field

from agentmap.core import AgentMapError, Camera, LatLon, bearing, distance

# Typical accuracy of phone-grade GPS under open sky (gps.gov). Between tall buildings it is worse.
GPS_ERROR_M = 4.9
# How far a walker strays from the straight line between two fixes, per second to the nearer one.
_WANDER_M_PER_S = 0.5
_USELESS_DOP = 20  # receivers write 99.99 while they have no idea
_FILM_DIAGONAL = math.hypot(36, 24)


class PhotoTags(BaseModel):
    camera: Camera = Field(default_factory=Camera)
    taken_at: datetime | None = Field(default=None, description="With time zone, or None")
    taken_local: datetime | None = Field(default=None, description="Camera clock, zone not recorded")
    altitude_is: str | None = Field(default=None, description="'sea_level' or 'ellipsoid'")
    heading_magnetic: float | None = Field(default=None, description="Degrees from magnetic north")
    make: str | None = None
    model: str | None = None


@dataclass(frozen=True)
class Fix:
    at: LatLon
    error_m: float
    gap_s: float  # seconds to the nearest recorded fix; 0 when recorded at this very moment


@dataclass(frozen=True)
class Track:
    """Timed positions. Times are POSIX seconds, or seconds into the video when `clock` is 'video'."""

    times: np.ndarray
    points: np.ndarray  # lat, lon, alt (NaN when unknown)
    errors: np.ndarray
    headings: np.ndarray  # where the camera looked, degrees from true north; NaN when not recorded
    clock: str = "utc"
    starts_at: datetime | None = None  # for a video clock: the moment of second 0, by GPS time
    altitude_is: str | None = None

    @classmethod
    def build(cls, rows: Iterable[tuple], **kw) -> Track | None:
        """From (time, lat, lon, alt, error, heading) rows in any order; None when no row is usable."""
        good = {
            t: (lat, lon, *(math.nan if x is None else x for x in (alt, error, heading)))
            for t, lat, lon, alt, error, heading in rows
            if abs(lat) <= 90 and abs(lon) <= 180 and (lat, lon) != (0, 0)
        }
        if not good:
            return None
        times = np.array(sorted(good))
        table = np.array([good[t] for t in times])
        return cls(times, table[:, :3], table[:, 3], table[:, 4], **kw)

    def at(self, t: float, doubt_s: float = 0.0) -> Fix | None:
        """Position at time `t`, on the straight line between fixes. None outside the recorded time.

        `doubt_s` is how wrong `t` may be, either way; how far the track gets in that time adds to the error.

        The error grows with the time to the nearest fix: half a metre per second for a walker, 30 % of the
        distance covered for anything faster.
        """
        if not self.times[0] <= t <= self.times[-1]:
            return None
        j = int(np.clip(np.searchsorted(self.times, t), 1, max(1, len(self.times) - 1)))
        i = j - 1
        if len(self.times) == 1:
            i = j = 0
        t0, t1 = self.times[i], self.times[j]
        f = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
        lat, lon, alt = self.points[i] * (1 - f) + self.points[j] * f
        gap = float(min(t - t0, t1 - t))
        speed = 0.0
        if t1 > t0:
            a, b = (LatLon(lat=self.points[k][0], lon=self.points[k][1]) for k in (i, j))
            speed = distance(a, b) / float(t1 - t0)
        error = float(self.errors[i] * (1 - f) + self.errors[j] * f)
        error += max(_WANDER_M_PER_S, 0.3 * speed) * gap
        where = LatLon(lat=float(lat), lon=float(lon), alt=None if math.isnan(alt) else float(alt))
        if doubt_s:
            # Not the speed at this moment: whoever stands now may have been driving two seconds ago.
            ends = (float(np.clip(t + s, self.times[0], self.times[-1])) for s in (-doubt_s, doubt_s))
            error += max(speed * doubt_s, *(distance(where, self.at(end).at) for end in ends))
        return Fix(where, round(error, 1), round(gap, 3))

    def heading(self, t: float) -> float | None:
        """Where the camera looked, as the device recorded it within a second of `t`."""
        i = int(np.abs(self.times - t).argmin())
        value = float(self.headings[i])
        return None if math.isnan(value) or abs(self.times[i] - t) > 1 else value % 360

    def course(self, t: float) -> float | None:
        """Direction of travel around `t`: from where the carrier was some seconds before to some after.

        None when standing or nearly so, when the way covered is not clearly more than the wandering of the
        receiver, or when fixes are too far apart to tell.
        """
        here = self.at(t)
        if here is None or here.gap_s > 5:
            return None
        enough = max(8.0, here.error_m / 2)
        for half in range(2, 9):
            a, b = (self.at(float(np.clip(t + s, self.times[0], self.times[-1]))) for s in (-half, half))
            if (way := distance(a.at, b.at)) >= enough:
                return bearing(a.at, b.at) if way >= half else None
        return None


# Photos -------------------------------------------------------------------------------------------------------


def _number(value: Any) -> float | None:
    try:
        x = float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return x if math.isfinite(x) else None


def _text(value: Any) -> str | None:
    if isinstance(value, bytes):
        value = value.decode("ascii", "ignore")
    return value.replace("\0", "").strip() or None if isinstance(value, str) else None


def _degrees(parts: Any, ref: Any, negative: str) -> float | None:
    try:
        d, m, s = (_number(p) for p in parts)
    except (TypeError, ValueError):
        return None
    if d is None or m is None:
        return None
    value = d + m / 60 + (s or 0) / 3600
    return -value if (_text(ref) or "").upper().startswith(negative) else value


def _moment(text: Any, offset: Any = None) -> datetime | None:
    """An EXIF date; aware only when the offset is given and valid."""
    try:
        when = datetime.strptime((_text(text) or "")[:19], "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None
    if when.year < 1990:
        return None
    found = re.fullmatch(r"([+-])(\d\d):?(\d\d)", _text(offset) or "")
    if found:
        shift = timedelta(hours=int(found[2]), minutes=int(found[3]))
        if shift <= timedelta(hours=14):
            return when.replace(tzinfo=timezone(-shift if found[1] == "-" else shift))
    return when


def hfov_from_35mm(focal: float, width: int, height: int) -> float:
    """Horizontal field of view for a 35 mm equivalent focal length, which is defined on the diagonal."""
    across = _FILM_DIAGONAL * width / math.hypot(width, height)
    return math.degrees(2 * math.atan(across / 2 / focal))


def photo_tags(image: Image.Image) -> PhotoTags:
    """What the EXIF block of an opened, not yet rotated picture says. Broken fields are left out."""
    exif = image.getexif()
    try:
        shot, gps = exif.get_ifd(ExifTags.IFD.Exif), exif.get_ifd(ExifTags.IFD.GPSInfo)
    except Exception:  # a damaged block; Pillow raises whatever it stumbled over
        shot, gps = {}, {}
    E, G = ExifTags.Base, ExifTags.GPS
    tags = PhotoTags(make=_text(exif.get(E.Make)), model=_text(exif.get(E.Model)))

    when = _moment(shot.get(E.DateTimeOriginal), shot.get(E.OffsetTimeOriginal))
    if when and when.tzinfo:
        tags.taken_at = when
    else:
        tags.taken_local = when
        day, clock = _text(gps.get(G.GPSDateStamp)), gps.get(G.GPSTimeStamp)
        try:
            h, m, s = (float(x) for x in clock)
            start = datetime.strptime(day or "", "%Y:%m:%d").replace(tzinfo=UTC)
            tags.taken_at = start + timedelta(hours=h, minutes=m, seconds=s)
        except (TypeError, ValueError, ZeroDivisionError):
            pass

    camera = tags.camera
    lat = _degrees(gps.get(G.GPSLatitude), gps.get(G.GPSLatitudeRef), "S")
    lon = _degrees(gps.get(G.GPSLongitude), gps.get(G.GPSLongitudeRef), "W")
    # Status V means the receiver had no fix; 0, 0 is what software writes for "nothing".
    void = (_text(gps.get(G.GPSStatus)) or "A") == "V"
    if lat is not None and lon is not None and not void and (lat, lon) != (0, 0):
        if abs(lat) <= 90 and abs(lon) <= 180:
            alt, ref = _number(gps.get(G.GPSAltitude)), gps.get(G.GPSAltitudeRef, 0)
            ref = ref[0] if isinstance(ref, bytes) and ref else ref
            if alt is not None:
                alt = -alt if ref in (1, 3) else alt
                tags.altitude_is = "ellipsoid" if ref in (2, 3) else "sea_level"
            camera.position = LatLon(lat=lat, lon=lon, alt=alt)
            error = _number(gps.get(G.GPSHPositioningError))
            camera.position_error_m = error if error and error > 0 else None

    heading = _number(gps.get(G.GPSImgDirection))
    if heading is not None and 0 <= heading <= 360:
        if (_text(gps.get(G.GPSImgDirectionRef)) or "") == "T":
            camera.heading = heading % 360
        elif _text(gps.get(G.GPSImgDirectionRef)) == "M":
            tags.heading_magnetic = heading % 360

    # A focal length describes the whole sensor picture: useless once the picture has been cropped.
    focal = _number(shot.get(E.FocalLengthIn35mmFilm))
    full = _number(shot.get(E.ExifImageWidth)), _number(shot.get(E.ExifImageHeight))
    w, h = image.size
    cropped = False
    if all(full):
        shape = max(full) / min(full)
        cropped = abs(shape / (max(w, h) / min(w, h)) - 1) > 0.01
    if focal and focal > 0 and not cropped:
        if exif.get(E.Orientation) in (5, 6, 7, 8):
            w, h = h, w
        camera.hfov = round(hfov_from_35mm(focal, w, h), 2)
    return tags


# Videos and loggers -------------------------------------------------------------------------------------------


def iso6709(text: str | None) -> LatLon | None:
    """A QuickTime location such as +48.8606+002.3376+035.000/ in degrees, or with minutes and seconds."""
    parts = re.match(r"([+-]\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)?", text or "")
    if not parts:
        return None

    def angle(part: str, whole: int) -> float:
        digits = part[1:].split(".")[0]
        value, extra = float(part[1:]), len(digits) - whole
        if extra == 2:
            value = value // 100 + value % 100 / 60
        elif extra == 4:
            value = value // 10000 + value // 100 % 100 / 60 + value % 100 / 3600
        return -value if part[0] == "-" else value

    lat, lon = angle(parts[1], 2), angle(parts[2], 3)
    if abs(lat) > 90 or abs(lon) > 180 or (lat, lon) == (0, 0):
        return None
    return LatLon(lat=lat, lon=lon, alt=float(parts[3]) if parts[3] else None)


def gpx(path: str | Path) -> Track:
    """The timed points of a GPX file. GPX times are UTC by definition."""
    name = Path(path).name
    try:
        body = Path(path).read_bytes()
        if b"<!ENTITY" in body:
            raise AgentMapError(f"{name} defines XML entities, which a GPX file has no use for")
        root = ElementTree.fromstring(body)
    except (OSError, ElementTree.ParseError) as e:
        raise AgentMapError(f"cannot read GPX file {name}: {e}") from e
    rows = []
    for point in root.iterfind(".//{*}trkpt"):
        lat, lon = _number(point.get("lat")), _number(point.get("lon"))
        try:
            when = datetime.fromisoformat((point.findtext("{*}time") or "").strip())
        except ValueError:
            continue
        if lat is None or lon is None:
            continue
        when = when if when.tzinfo else when.replace(tzinfo=UTC)
        dilution = _number(point.findtext("{*}hdop")) or 1.0
        rows.append(
            (
                when.timestamp(),
                lat,
                lon,
                _number(point.findtext("{*}ele")),
                GPS_ERROR_M * max(1.0, dilution),
                None,
            )
        )
    track = Track.build(rows, altitude_is="sea_level")
    if track is None:
        raise AgentMapError(f"{name} has no track points with a time, so photos cannot be placed along it")
    return track


_GPMF_NUMBERS = {"b": "b", "B": "B", "s": "h", "S": "H", "l": "i", "L": "I", "f": "f", "d": "d"}


def _gpmf(data: bytes) -> Iterator[tuple[str, str, int, int, bytes]]:
    """The key, type, sample size, repeat and payload of each entry at one level."""
    at = 0
    while at + 8 <= len(data):
        key, kind, size, repeat = struct.unpack_from(">4scBH", data, at)
        if key == b"\0\0\0\0":
            return
        length = size * repeat
        yield (
            key.decode("latin-1"),
            kind.decode("latin-1") if kind != b"\0" else "",
            size,
            repeat,
            data[at + 8 : at + 8 + length],
        )
        at += 8 + (length + 3) // 4 * 4


def _gps_streams(data: bytes) -> Iterator[dict[str, tuple[str, int, int, bytes]]]:
    for _, kind, _, _, body in _gpmf(data):
        if kind == "":
            entries = {key: rest for key, *rest in _gpmf(body)}
            if "GPS5" in entries or "GPS9" in entries:
                yield entries
            yield from _gps_streams(body)


def gopro(packets: Iterable[tuple[float, float, bytes]]) -> Track | None:
    """GPS from GoPro telemetry packets, each (start in the video, duration, payload).

    HERO5 to HERO11 write GPS5, with fix and precision once per packet; HERO11 and HERO13 write GPS9, with both
    per sample. Samples taken without a fix are left out. None when there is no GPS in it.
    """
    rows: list[tuple] = []
    starts_at, altitude_is = None, None
    for start, duration, payload in packets:
        streams = list(_gps_streams(payload))
        newer = [s for s in streams if "GPS9" in s]
        for entries in newer or streams[:1]:
            key = "GPS9" if "GPS9" in entries else "GPS5"
            kind, size, count, body = entries[key]
            form = kind if key == "GPS5" else _text(entries.get("TYPE", ("", 0, 0, b""))[3]) or "lllllllSS"
            form = form * 5 if key == "GPS5" else form
            layout = ">" + "".join(_GPMF_NUMBERS.get(c, "") for c in form)
            scale_kind, _, scales, scale_body = entries.get("SCAL", ("l", 4, 0, b""))
            columns = 5 if key == "GPS5" else 9
            if struct.calcsize(layout) != size or len(body) < size * count or scales not in (1, columns):
                continue
            scale = struct.unpack(f">{scales}{_GPMF_NUMBERS.get(scale_kind, 'i')}", scale_body)
            table = np.array(list(struct.iter_unpack(layout, body[: size * count])), dtype=float)
            if not len(table) or 0 in scale:
                continue
            table /= np.array(scale if scales > 1 else scale * columns)
            times = start + np.arange(count) * duration / count
            if key == "GPS5":
                fix = struct.unpack(">I", entries["GPSF"][3][:4])[0] if "GPSF" in entries else 0
                precision = struct.unpack(">H", entries["GPSP"][3][:2])[0] / 100 if "GPSP" in entries else 1
                fixes, precisions = np.full(count, fix), np.full(count, precision)
                clock = _text(entries["GPSU"][3]) if "GPSU" in entries else None
                try:
                    now = datetime.strptime(clock or "", "%y%m%d%H%M%S.%f").replace(tzinfo=UTC)
                except ValueError:
                    now = None
            else:
                precisions, fixes = table[:, 7], table[:, 8]
                now = datetime(2000, 1, 1, tzinfo=UTC) + timedelta(days=table[0, 5], seconds=table[0, 6])
            if "GPSA" in entries:
                altitude_is = "sea_level" if entries["GPSA"][3][:3] == b"MSL" else None
            for t, row, ok, p in zip(times, table, fixes, precisions, strict=True):
                if ok >= 2 and p < _USELESS_DOP:
                    alt = float(row[2]) if ok >= 3 else None
                    rows.append((float(t), row[0], row[1], alt, GPS_ERROR_M * max(1.0, float(p)), None))
                    if starts_at is None and now and now.year > 2010:
                        starts_at = now - timedelta(seconds=float(times[0]))
    return Track.build(rows, clock="video", starts_at=starts_at, altitude_is=altitude_is)


_CUE = re.compile(r"(\d+):(\d\d):(\d\d)[,.](\d{3})\s*-->")
_DJI_PAIR = re.compile(r"\[?\s*lat\w*\s*:\s*([+-]?[\d.]+)\s*\]?.*?lon\w*\s*:\s*([+-]?[\d.]+)", re.S | re.I)
_DJI_OLD = re.compile(r"GPS\s*\(\s*([+-]?[\d.]+)\s*,\s*([+-]?[\d.]+)", re.I)  # longitude comes first


def dji(subtitles: str) -> Track | None:
    """Positions from the subtitles DJI drones and cameras write, beside or inside the video."""
    rows = []
    cues = list(_CUE.finditer(subtitles))
    for cue, after in zip(cues, [*cues[1:], None], strict=True):
        text = subtitles[cue.end() : after.start() if after else None]
        h, m, s, ms = map(int, cue.groups())
        if pair := _DJI_PAIR.search(text):
            lat, lon = _number(pair[1]), _number(pair[2])
        elif pair := _DJI_OLD.search(text):
            lon, lat = _number(pair[1]), _number(pair[2])
        else:
            continue
        height = re.search(r"abs_alt\s*:\s*([+-]?[\d.]+)", text)
        yaw = re.search(r"gb_yaw\s*:\s*([+-]?[\d.]+)", text)  # of the camera, not the aircraft
        if lat is not None and lon is not None:
            alt = _number(height[1]) if height else None
            rows.append(
                (
                    h * 3600 + m * 60 + s + ms / 1000,
                    lat,
                    lon,
                    alt,
                    GPS_ERROR_M,
                    _number(yaw[1]) if yaw else None,
                )
            )
    return Track.build(rows, clock="video", altitude_is="sea_level")
