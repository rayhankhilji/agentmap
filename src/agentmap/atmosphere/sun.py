"""Where the sun and the moon stand, and what kind of light that means: any place, any time.

Angles are degrees; azimuth is clockwise from true north; vectors are east, north, up, as in `core.geo`.
Low-level functions take arrays of unix time, so a whole year is one call.

Methods
  Sun     VSOP87D (Bretagnon & Francou 1988, IMCCE), the 29 terms above 5e-6; aberration, nutation.
  Moon    ELP-2000/82 as abridged by Meeus, Astronomical Algorithms (1998), chapter 47, terms above 0.001 deg.
  Earth   Sidereal time, nutation and obliquity from Meeus chapters 12 and 22; the WGS84 ellipsoid, so the
          position is topocentric. The moon moves by up to one degree because of that.
  Air     Refraction by Saemundsson (1986), scaled for pressure and temperature as in the NREL SPA report
          (Reda & Andreas, NREL/TP-560-34302). Within a degree of the horizon real air can differ by 0.1 deg
          and more. Below -1 deg the value at -1 deg is kept, where "apparent" has no physical meaning.

Compared with JPL Horizons (DE441) at 200 moments in 1950-2100 over five cities, the largest separation on
the sky was 0.003 deg for the sun and 0.006 deg for the moon; see tests/atmosphere/test_sun.py. UT1-UTC, under
0.9 s or 0.004 deg, is taken as zero. Before 1900 and after 2100 the clock error (delta T) grows unchecked.
Hills and buildings are not considered: sunrise is for a flat horizon.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, time, tzinfo
from enum import StrEnum
from typing import Literal
from zoneinfo import ZoneInfo

import numpy as np
from pydantic import BaseModel, Field

from ..core import AgentMapError, Evidence, Frame, LatLon

AU_KM = 149597870.7
SUNRISE = -0.8333  # centre of the sun when its upper edge appears: 34' of refraction and a radius of 16'
CIVIL, NAUTICAL, ASTRONOMICAL = -6.0, -12.0, -18.0
GOLDEN = 6.0  # a photographers' convention, not a physical boundary

# TT - UT1 in seconds (IERS / USNO). Constant after the last entry: the future is unknown.
_DELTA_T = np.array(
    [(1900, -2.8), (1910, 10.4), (1920, 21.2), (1930, 24.0), (1940, 24.3), (1950, 29.1), (1955, 31.1),
     (1960, 33.2), (1965, 35.7), (1970, 40.2), (1975, 45.5), (1980, 50.5), (1985, 54.3), (1990, 56.9),
     (1995, 60.8), (2000, 63.8), (2005, 64.7), (2010, 66.1), (2015, 67.6), (2020, 69.4), (2025, 69.1)]
)  # fmt: skip

# VSOP87D, Earth: amplitude (1e-8 rad or au), phase (rad), frequency (rad per 1000 years), per power of time.
_LONGITUDE = [
    np.array(
        [(175347046, 0, 0), (3341656, 4.66926, 6283.0758), (34894, 4.62610, 12566.1517),
         (3497, 2.74412, 5753.3849),
         (3418, 2.82887, 3.5231), (3136, 3.62767, 77713.7715), (2676, 4.41808, 7860.4194),
         (2343, 6.13516, 3930.2097), (1324, 0.74246, 11506.7698), (1273, 2.03710, 529.6910),
         (1199, 1.10963, 1577.3435), (990, 5.23268, 5884.9268), (902, 2.04505, 26.2983),
         (857, 3.50849, 398.1490),
         (780, 1.17883, 5223.6939), (753, 2.53339, 5507.5532), (505, 4.58293, 18849.2275)]
    ),
    np.array([(628331966747, 0, 0), (206059, 2.67823, 6283.0758)]),
    np.array([(52919, 0, 0)]),
]  # fmt: skip
_RADIUS = [
    np.array(
        [(100013989, 0, 0), (1670700, 3.09846, 6283.0758), (13956, 3.05525, 12566.1517),
         (3084, 5.19847, 77713.7715), (1628, 1.17388, 5753.3849), (1576, 2.84685, 7860.4194),
         (925, 5.45292, 11506.7698), (542, 4.56409, 3930.2097)]
    ),
    np.array([(103019, 1.10749, 6283.0758)]),
]  # fmt: skip

# Meeus table 47.A: multiples of D, M, M', F; then longitude (1e-6 deg, sine) and distance (m, cosine).
_MOON_LR = np.array(
    [(0, 0, 1, 0, 6288774, -20905355), (2, 0, -1, 0, 1274027, -3699111), (2, 0, 0, 0, 658314, -2955968),
     (0, 0, 2, 0, 213618, -569925), (0, 1, 0, 0, -185116, 48888), (0, 0, 0, 2, -114332, -3149),
     (2, 0, -2, 0, 58793, 246158), (2, -1, -1, 0, 57066, -152138), (2, 0, 1, 0, 53322, -170733),
     (2, -1, 0, 0, 45758, -204586), (0, 1, -1, 0, -40923, -129620), (1, 0, 0, 0, -34720, 108743),
     (0, 1, 1, 0, -30383, 104755), (2, 0, 0, -2, 15327, 10321), (0, 0, 1, 2, -12528, 0),
     (0, 0, 1, -2, 10980, 79661), (4, 0, -1, 0, 10675, -34782), (0, 0, 3, 0, 10034, -23210),
     (4, 0, -2, 0, 8548, -21636), (2, 1, -1, 0, -7888, 24208), (2, 1, 0, 0, -6766, 30824),
     (1, 0, -1, 0, -5163, -8379), (1, 1, 0, 0, 4987, -16675), (2, -1, 1, 0, 4036, -12831),
     (2, 0, 2, 0, 3994, -10445), (4, 0, 0, 0, 3861, -11650), (2, 0, -3, 0, 3665, 14403),
     (0, 1, -2, 0, -2689, -7003), (2, 0, -1, 2, -2602, 0), (2, -1, -2, 0, 2390, 10056),
     (1, 0, 1, 0, -2348, 6322), (2, -2, 0, 0, 2236, -9884), (0, 1, 2, 0, -2120, 5751), (0, 2, 0, 0, -2069, 0),
     (2, -2, -1, 0, 2048, -4950), (2, 0, 1, -2, -1773, 4130), (2, 0, 0, 2, -1595, 0),
     (4, -1, -1, 0, 1215, -3958), (0, 0, 2, 2, -1110, 0), (2, 0, -1, -2, 0, 8752)]
)  # fmt: skip

# Meeus table 47.B: multiples of D, M, M', F; then latitude (1e-6 deg, sine).
_MOON_B = np.array(
    [(0, 0, 0, 1, 5128122), (0, 0, 1, 1, 280602), (0, 0, 1, -1, 277693), (2, 0, 0, -1, 173237),
     (2, 0, -1, 1, 55413), (2, 0, -1, -1, 46271), (2, 0, 0, 1, 32573), (0, 0, 2, 1, 17198),
     (2, 0, 1, -1, 9266), (0, 0, 2, -1, 8822), (2, -1, 0, -1, 8216), (2, 0, -2, -1, 4324),
     (2, 0, 1, 1, 4200), (2, 1, 0, -1, -3359), (2, -1, -1, 1, 2463), (2, -1, 0, 1, 2211),
     (2, -1, -1, -1, 2065), (0, 1, -1, -1, -1870), (4, 0, -1, -1, 1828), (0, 1, 0, 1, -1794),
     (0, 0, 0, 3, -1749), (0, 1, -1, 1, -1565), (1, 0, 0, 1, -1491), (0, 1, 1, 1, -1475),
     (0, 1, 1, -1, -1410), (0, 1, 0, -1, -1344), (1, 0, 0, -1, -1335), (0, 0, 3, 1, 1107),
     (4, 0, 0, -1, 1021)]
)  # fmt: skip


class Phase(StrEnum):
    """The kind of light, by the sun's geometric elevation."""

    DAY = "day"  # above 6
    GOLDEN = "golden"  # -0.8333 (sunrise, sunset) to 6
    CIVIL = "civil twilight"  # -6 to -0.8333
    NAUTICAL = "nautical twilight"  # -12 to -6
    ASTRONOMICAL = "astronomical twilight"  # -18 to -12
    NIGHT = "night"  # below -18


class Celestial(BaseModel):
    """The sky over one place at one moment. Degrees; azimuth clockwise from true north."""

    place: LatLon
    when: datetime
    sun_azimuth: float
    sun_elevation: float = Field(description="Geometric: as if there were no air")
    sun_apparent_elevation: float = Field(description="With refraction for pressure_hpa and temperature_c")
    moon_azimuth: float
    moon_elevation: float = Field(description="Geometric, seen from this place, not from the Earth's centre")
    moon_apparent_elevation: float
    moon_distance_km: float = Field(description="From this place")
    moon_illuminated_fraction: float
    moon_phase: str = Field(description="The four exact phases last a day, 6 degrees either side")
    moon_bright_limb: float = Field(
        description="Where the lit edge points as one looks at the moon: 0 up, 90 right, 180 down, 270 left"
    )
    phase: Phase
    shadow_direction: float | None = Field(description="Where shadows fall; None when the sun is down")
    shadow_length_per_metre: float | None = Field(description="On level ground; None when the sun is down")
    pressure_hpa: float
    temperature_c: float
    evidence: Evidence = Evidence.DERIVED


class SunTimes(BaseModel):
    """One solar day: the events around the noon that belongs to a local date, in the requested time zone.

    None means that it does not happen that day. At high latitude sunset and dusk can fall after midnight and
    sunrise and dawn before the previous one; the full dates are given.
    """

    dawn: datetime | None = Field(description="Sun rises through -6, civil dawn")
    sunrise: datetime | None = Field(description="Upper edge on a flat horizon, sun at -0.8333")
    golden_morning_end: datetime | None = Field(description="Sun rises through 6; golden since sunrise")
    noon: datetime = Field(description="Sun on the meridian")
    noon_elevation: float
    golden_evening_start: datetime | None = Field(description="Sun sinks through 6; golden until sunset")
    sunset: datetime | None
    dusk: datetime | None = Field(description="Sun sinks through -6, civil dusk")
    sun_stays: Literal["up", "down"] | None = Field(description="Set on days without sunrise and sunset")


class SunMatch(BaseModel):
    """A spell in which the sun shone from the wanted direction, resolved to 5 seconds."""

    start: datetime
    end: datetime
    best: datetime
    separation: float = Field(description="Degrees between the sun and the wanted direction at `best`")


# --- positions, vectorised over unix time -------------------------------------------------------------------


def _series(powers: list[np.ndarray], tau: np.ndarray) -> np.ndarray:
    total = np.zeros_like(tau)
    for k, terms in enumerate(powers):
        for amplitude, phase, frequency in terms:
            total += amplitude * 1e-8 * np.cos(phase + frequency * tau) * tau**k
    return total


def _centuries(unix) -> tuple[np.ndarray, np.ndarray]:
    """Days of universal time and centuries of terrestrial time since J2000."""
    unix = np.atleast_1d(np.asarray(unix, dtype=float))
    days = unix / 86400 - 10957.5
    return days, (days + np.interp(2000 + days / 365.25, *_DELTA_T.T) / 86400) / 36525


def _nutation(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nutation in longitude and true obliquity, degrees, to about 0.5 arc seconds."""
    node = np.radians(125.04452 - 1934.136261 * t)
    sun, moon = np.radians(280.4665 + 36000.7698 * t), np.radians(218.3165 + 481267.8813 * t)
    psi = -17.20 * np.sin(node) - 1.32 * np.sin(2 * sun) - 0.23 * np.sin(2 * moon) + 0.21 * np.sin(2 * node)
    eps = 9.20 * np.cos(node) + 0.57 * np.cos(2 * sun) + 0.10 * np.cos(2 * moon) - 0.09 * np.cos(2 * node)
    return psi / 3600, 23.4392911 - 0.0130042 * t + eps / 3600


def _sun(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apparent geocentric longitude without nutation (deg) and distance (km). Latitude is under 1.2"."""
    radius = _series(_RADIUS, t / 10)
    return np.degrees(_series(_LONGITUDE, t / 10)) + 180 - (20.4898 / radius + 0.0903) / 3600, radius * AU_KM


def _moon(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apparent geocentric longitude without nutation, latitude (deg) and distance (km)."""
    mean = 218.3164477 + 481267.88123421 * t - 0.0015786 * t**2 + t**3 / 538841
    d = 297.8501921 + 445267.1114034 * t - 0.0018819 * t**2 + t**3 / 545868
    m = 357.5291092 + 35999.0502909 * t - 0.0001536 * t**2
    mm = 134.9633964 + 477198.8675055 * t + 0.0087414 * t**2 + t**3 / 69699
    f = 93.2720950 + 483202.0175233 * t - 0.0036539 * t**2 - t**3 / 3526000
    a1, a2, a3 = 119.75 + 131.849 * t, 53.09 + 479264.290 * t, 313.45 + 481266.484 * t
    shrink = 1 - 0.002516 * t - 0.0000074 * t**2  # the Earth's orbit is getting rounder

    def sin(x):
        return np.sin(np.radians(x))

    def terms(table):
        weight = shrink ** np.abs(table[:, 1:2])
        return weight, np.radians(table[:, :4] @ np.array([d, m, mm, f]))

    weight, angle = terms(_MOON_LR)
    lon = _MOON_LR[:, 4] @ (weight * np.sin(angle)) + 3958 * sin(a1) + 1962 * sin(mean - f) + 318 * sin(a2)
    distance = 385000.56 + _MOON_LR[:, 5] @ (weight * np.cos(angle)) / 1000
    weight, angle = terms(_MOON_B)
    lat = _MOON_B[:, 4] @ (weight * np.sin(angle)) - 2235 * sin(mean) + 382 * sin(a3)
    lat += 175 * sin(a1 - f) + 175 * sin(a1 + f) + 127 * sin(mean - mm) - 115 * sin(mean + mm)
    return mean + lon / 1e6, lat / 1e6, distance


def _local(place: LatLon, days, t, lon, lat, distance) -> np.ndarray:
    """Ecliptic position to a vector (3, n) in km: east, north, up from the place."""
    psi, eps = _nutation(t)
    # The place's own sidereal time, so that x points to where its meridian crosses the equator.
    turn = 280.46061837 + 360.98564736629 * days + 0.000387933 * t**2 + psi * np.cos(np.radians(eps))
    lon, lat, eps, turn = np.radians([lon + psi, np.broadcast_to(lat, t.shape), eps, turn + place.lon])
    x, y, z = np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)
    y, z = y * np.cos(eps) - z * np.sin(eps), y * np.sin(eps) + z * np.cos(eps)
    x, y = x * np.cos(turn) + y * np.sin(turn), y * np.cos(turn) - x * np.sin(turn)
    s, c = np.sin(np.radians(place.lat)), np.cos(np.radians(place.lat))
    earth_centre = Frame(origin=place).to_local(LatLon(lat=0, lon=0, alt=-6378137.0)) / 1000
    return np.array([y, c * z - s * x, c * x + s * z]) * distance + earth_centre[:, None]


def sun_vector(place: LatLon, unix) -> np.ndarray:
    """From the place to the sun, km, as an array (3, n): east, north, up. No refraction."""
    days, t = _centuries(unix)
    lon, distance = _sun(t)
    return _local(place, days, t, lon, 0.0, distance)


def moon_vector(place: LatLon, unix) -> np.ndarray:
    """From the place to the moon, km, as an array (3, n): east, north, up. No refraction."""
    days, t = _centuries(unix)
    return _local(place, days, t, *_moon(t))


def angles(vector: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Azimuth and elevation of east, north, up vectors (3, ...). The inverse of `direction`."""
    e, n, u = vector
    return np.degrees(np.arctan2(e, n)) % 360, np.degrees(np.arctan2(u, np.hypot(e, n)))


def direction(azimuth, elevation) -> np.ndarray:
    """Unit vector towards a direction: x east, y north, z up. Arrays give (3, n)."""
    a, e = np.radians(azimuth), np.radians(elevation)
    return np.array([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)])


def refraction(elevation, pressure_hpa: float = 1010.0, temperature_c: float = 10.0) -> np.ndarray:
    """Degrees by which air lifts something at this geometric elevation."""
    e = np.maximum(elevation, -1.0)
    bend = 1.02 / 60 / np.tan(np.radians(e + 10.3 / (e + 5.11)))
    return np.maximum(bend, 0) * pressure_hpa / 1010 * 283 / (273 + temperature_c)


# --- one moment ---------------------------------------------------------------------------------------------


def light_phase(elevation: float) -> Phase:
    """The kind of light for a geometric elevation of the sun."""
    limits = [(GOLDEN, Phase.DAY), (SUNRISE, Phase.GOLDEN), (CIVIL, Phase.CIVIL)]
    limits += [(NAUTICAL, Phase.NAUTICAL), (ASTRONOMICAL, Phase.ASTRONOMICAL)]
    return next((phase for limit, phase in limits if elevation > limit), Phase.NIGHT)


def _moon_phase(elongation: float) -> str:
    quarter, past = divmod((elongation + 6) % 360, 90)
    exact = ("new moon", "first quarter", "full moon", "last quarter")
    between = ("waxing crescent", "waxing gibbous", "waning gibbous", "waning crescent")
    return (exact if past < 12 else between)[int(quarter)]


def celestial(
    place: LatLon, when: datetime, *, pressure_hpa: float = 1010.0, temperature_c: float = 10.0
) -> Celestial:
    """Sun, moon and kind of light at a place and an aware datetime."""
    if when.utcoffset() is None:
        raise AgentMapError(f"{when} has no time zone; the sun moves 15 degrees per hour, so it is needed")
    days, t = _centuries(when.timestamp())
    sun_longitude, sun_distance = _sun(t)
    moon_longitude, moon_latitude, moon_distance = _moon(t)
    sun = _local(place, days, t, sun_longitude, 0.0, sun_distance)[:, 0]
    moon = _local(place, days, t, moon_longitude, moon_latitude, moon_distance)[:, 0]
    (sun_az, sun_el), (moon_az, moon_el) = angles(sun), angles(moon)
    sun_seen, moon_seen = (float(e + refraction(e, pressure_hpa, temperature_c)) for e in (sun_el, moon_el))

    distance = float(np.linalg.norm(moon))
    to_sun = sun - moon
    lit = (1 - to_sun @ moon / np.linalg.norm(to_sun) / distance) / 2
    right, up = direction(moon_az + 90, 0), direction(moon_az, moon_el + 90)
    sun_up = sun_seen > 0
    return Celestial(
        place=place,
        when=when,
        sun_azimuth=sun_az,
        sun_elevation=sun_el,
        sun_apparent_elevation=sun_seen,
        moon_azimuth=moon_az,
        moon_elevation=moon_el,
        moon_apparent_elevation=moon_seen,
        moon_distance_km=distance,
        moon_illuminated_fraction=lit,
        moon_phase=_moon_phase(float(moon_longitude[0] - sun_longitude[0])),
        moon_bright_limb=np.degrees(np.arctan2(sun @ right, sun @ up)) % 360,
        phase=light_phase(sun_el),
        shadow_direction=(sun_az + 180) % 360 if sun_up else None,
        shadow_length_per_metre=1 / np.tan(np.radians(sun_seen)) if sun_up else None,
        pressure_hpa=pressure_hpa,
        temperature_c=temperature_c,
    )


# --- when ---------------------------------------------------------------------------------------------------


def _zone(tz: tzinfo | str) -> tzinfo:
    if isinstance(tz, tzinfo):
        return tz
    try:
        return ZoneInfo(tz)
    except (KeyError, ValueError, OSError) as e:
        raise AgentMapError(f"unknown time zone {tz!r}; expected an IANA name such as 'Asia/Dubai'") from e


def _noon(place: LatLon, day: date, zone: tzinfo) -> float:
    """Unix time of the sun's meridian passage nearest to 12:00 on the local clock."""
    t = datetime.combine(day, time(12), zone).timestamp()
    s, c = np.sin(np.radians(place.lat)), np.cos(np.radians(place.lat))
    for _ in range(4):
        e, n, u = sun_vector(place, t)[:, 0]
        t -= np.degrees(np.arctan2(-e, c * u - s * n)) * 240  # hour angle; the sky turns one degree in 240 s
    return float(t)


def _passage(place: LatLon, noon: float, elevation: float, rising: bool) -> float | None:
    """When the sun passes an elevation: the last rise before this noon, or the first descent after it."""

    def height(t):
        return angles(sun_vector(place, t))[1] - elevation

    t = noon + np.arange(-43200, 1, 240) if rising else noon + np.arange(0, 43201, 240)
    above = height(t) > 0
    change = np.flatnonzero((~above[:-1] & above[1:]) if rising else (above[:-1] & ~above[1:]))
    if not len(change):
        return None
    i = change[-1 if rising else 0]
    low, high = t[i], t[i + 1]
    while high - low > 0.05:
        middle = (low + high) / 2
        if (height(middle)[0] > 0) == rising:
            high = middle
        else:
            low = middle
    return float(high)


def _clock(unix: float | None, zone: tzinfo) -> datetime | None:
    return None if unix is None else datetime.fromtimestamp(round(unix), UTC).astimezone(zone)


def sun_times(place: LatLon, day: date, tz: tzinfo | str) -> SunTimes:
    """Dawn, sunrise, noon, sunset, dusk and golden hours of a local date, on a flat horizon.

    Good to a few seconds in theory; near the horizon real air shifts sunrise by up to a minute or two,
    and by more at high latitude.
    """
    zone = _zone(tz)
    noon = _noon(place, day, zone)
    noon_elevation = float(angles(sun_vector(place, noon))[1][0])

    def at(elevation: float, rising: bool) -> datetime | None:
        return _clock(_passage(place, noon, elevation, rising), zone)

    sunrise, sunset = at(SUNRISE, True), at(SUNRISE, False)
    stays = ("up" if noon_elevation > SUNRISE else "down") if sunrise is None and sunset is None else None
    return SunTimes(
        dawn=at(CIVIL, True),
        sunrise=sunrise,
        golden_morning_end=at(GOLDEN, True),
        noon=_clock(noon, zone),
        noon_elevation=noon_elevation,
        golden_evening_start=at(GOLDEN, False),
        sunset=sunset,
        dusk=at(CIVIL, False),
        sun_stays=stays,
    )


def find_time(
    place: LatLon, day: date, tz: tzinfo | str, *, elevation: float, rising: bool
) -> datetime | None:
    """When the sun stands at a geometric elevation, before (rising) or after noon. None if it never does."""
    zone = _zone(tz)
    return _clock(_passage(place, _noon(place, day, zone), elevation, rising), zone)


def times_when_sun_at(
    place: LatLon,
    azimuth: float,
    elevation: float,
    *,
    start: date,
    end: date,
    tz: tzinfo | str,
    tolerance: float = 1.0,
) -> list[SunMatch]:
    """Every spell from `start` to `end`, both included, with the sun within `tolerance` of a direction.

    The direction is the one seen, refraction included, so it can come straight from the shadows in a photo.
    The sun passes most directions twice a year, in spells of several days: shadows alone leave both.
    """
    zone = _zone(tz)
    if end < start or not 0 < tolerance <= 45:
        raise AgentMapError("needs start <= end and a tolerance above 0 and up to 45 degrees")
    wanted = direction(azimuth, elevation)

    def separation(t):
        az, el = angles(sun_vector(place, t))
        seen = direction(az, el + refraction(el))
        return np.degrees(2 * np.arcsin(np.linalg.norm(seen - wanted[:, None], axis=0) / 2))

    first = datetime.combine(start, time(), zone).timestamp()
    last = datetime.combine(end, time(23, 59, 59), zone).timestamp()
    coarse = np.arange(first, last + 240, 240)
    # In one coarse step the sun moves by one degree at most, so no spell can hide between two samples.
    near = np.flatnonzero(separation(coarse) < tolerance + 1)
    found = []
    for run in np.split(near, np.flatnonzero(np.diff(near) > 1) + 1) if len(near) else []:
        fine = np.arange(max(first, coarse[run[0]] - 240), min(last, coarse[run[-1]] + 240) + 1, 5)
        off = separation(fine)
        inside = np.flatnonzero(off <= tolerance)
        if len(inside):
            moments = (fine[inside[0]], fine[inside[-1]], fine[np.argmin(off)])
            begin, finish, best = (_clock(m, zone) for m in moments)
            found.append(SunMatch(start=begin, end=finish, best=best, separation=off.min()))
    return found
