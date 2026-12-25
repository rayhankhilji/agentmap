import json
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from agentmap.atmosphere.sun import (
    Phase,
    angles,
    celestial,
    direction,
    find_time,
    light_phase,
    moon_vector,
    refraction,
    sun_times,
    sun_vector,
    times_when_sun_at,
)
from agentmap.core import AgentMapError, LatLon

HORIZONS = json.loads((Path(__file__).parent / "data" / "horizons.json").read_text())
PARIS = LatLon(lat=48.8602, lon=2.3411)
TROMSO = LatLon(lat=69.6492, lon=18.9553)


def hours(h: float) -> timezone:
    return timezone(timedelta(hours=h))


@pytest.mark.parametrize("site", HORIZONS["sites"].values(), ids=HORIZONS["sites"])
@pytest.mark.parametrize(
    ("body", "vector", "limit", "range_error"),
    [("sun", sun_vector, 0.004, 4000), ("moon", moon_vector, 0.008, 60)],
)
def test_positions_agree_with_jpl_horizons(site, body, vector, limit, range_error):
    jd, azimuth, airless, refracted, _, distance = np.array(site[body]).T
    v = vector(LatLon(lat=site["lat"], lon=site["lon"]), (jd - 2440587.5) * 86400)
    off = np.degrees(np.linalg.norm(v / np.linalg.norm(v, axis=0) - direction(azimuth, airless), axis=0))
    assert off.max() < limit
    elevation = angles(v)[1]
    assert np.abs(elevation + refraction(elevation) - refracted).max() < limit
    assert np.abs(np.linalg.norm(v, axis=0) - distance).max() < range_error


def test_moon_illumination_agrees_with_jpl_horizons():
    for site in HORIZONS["sites"].values():
        place = LatLon(lat=site["lat"], lon=site["lon"])
        for jd, *_, percent, _ in site["moon"]:
            when = datetime.fromtimestamp(round((jd - 2440587.5) * 86400), UTC)
            assert celestial(place, when).moon_illuminated_fraction * 100 == pytest.approx(percent, abs=0.05)


def test_worked_example_of_the_nrel_report():
    place = LatLon(lat=39.742476, lon=-105.1786, alt=1830.14)
    when = datetime(2003, 10, 17, 12, 30, 30, tzinfo=hours(-7))
    sky = celestial(place, when, pressure_hpa=820, temperature_c=11)
    assert 90 - sky.sun_apparent_elevation == pytest.approx(50.11162, abs=0.0005)
    assert sky.sun_azimuth == pytest.approx(194.34024, abs=0.0005)


# US Naval Observatory, https://aa.usno.navy.mil/api/rstt/oneday, retrieved 2026-12-24, rounded to the minute.
USNO = [
    # date, lat, lon, utc offset, civil dawn, rise, transit, set, civil dusk
    ("2025-05-08", 48.8602, 2.3411, 0, "03:42", "04:19", "11:47", "19:16", "19:53"),
    ("2025-12-21", 25.3575, 55.3880, 4, "06:35", "07:00", "12:17", "17:33", "17:58"),
    ("2024-02-10", 69.6492, 18.9553, 1, "07:29", "08:41", "11:58", "15:17", "16:29"),
    ("2030-03-05", -33.8568, 151.2153, 11, "06:21", "06:46", "13:07", "19:27", "19:52"),
    ("2025-03-01", 1.87, -157.43, 14, "06:19", "06:40", "12:42", "18:44", "19:05"),
    ("1985-08-15", -0.1807, -78.4678, -5, "05:54", "06:15", "12:18", "18:21", "18:43"),
    ("2025-07-20", 64.84, -147.72, -8, None, "04:11", "13:57", "23:41", None),
    ("2024-06-21", 69.6492, 18.9553, 1, None, None, "11:46", None, None),
]


@pytest.mark.parametrize("row", USNO, ids=lambda r: f"{r[0]} {r[1]}")
def test_sun_times_agree_with_the_naval_observatory(row):
    day, lat, lon, offset, *expected = row
    t = sun_times(LatLon(lat=lat, lon=lon), date.fromisoformat(day), hours(offset))
    for mine, theirs in zip((t.dawn, t.sunrise, t.noon, t.sunset, t.dusk), expected, strict=True):
        if theirs is None:
            assert mine is None
        else:
            reference = datetime.fromisoformat(f"{day}T{theirs}").replace(tzinfo=hours(offset))
            assert abs(mine - reference) <= timedelta(seconds=40)


def test_days_without_sunrise_say_why():
    assert sun_times(TROMSO, date(2024, 6, 21), "Europe/Oslo").sun_stays == "up"
    winter = sun_times(TROMSO, date(2024, 12, 21), "Europe/Oslo")
    assert winter.sun_stays == "down" and winter.dawn < winter.noon < winter.dusk


def test_sunset_after_midnight_belongs_to_its_solar_day():
    t = sun_times(LatLon(lat=64.84, lon=-147.72), date(2025, 6, 20), "America/Anchorage")
    assert t.sunrise.date() == date(2025, 6, 20) and t.sunset.date() == date(2025, 6, 21)


@pytest.mark.parametrize("lon", [-180, 180, 179.9, -179.9])
def test_noon_near_the_date_line(lon):
    t = sun_times(LatLon(lat=-17, lon=lon), date(2025, 3, 1), "Pacific/Fiji")
    assert t.noon.date() == date(2025, 3, 1) and t.noon.hour == 12
    assert t.dawn < t.sunrise < t.golden_morning_end < t.noon < t.golden_evening_start < t.sunset < t.dusk


def test_find_time_gives_that_elevation():
    for rising in (True, False):
        t = find_time(PARIS, date(2025, 5, 8), "Europe/Paris", elevation=30, rising=rising)
        assert celestial(PARIS, t).sun_elevation == pytest.approx(30, abs=0.003)
        assert (t.hour < 13) == rising
    assert find_time(PARIS, date(2025, 1, 1), "Europe/Paris", elevation=30, rising=True) is None


def test_a_photo_direction_leads_back_to_its_moment():
    when = datetime(2025, 5, 8, 9, 4, tzinfo=UTC)
    sky = celestial(PARIS, when)
    year = {"start": date(2025, 1, 1), "end": date(2025, 12, 31), "tz": "Europe/Paris"}
    found = times_when_sun_at(PARIS, sky.sun_azimuth, sky.sun_apparent_elevation, **year)
    assert any(m.start <= when <= m.end and abs(m.best - when) < timedelta(seconds=10) for m in found)
    assert {m.best.month for m in found} == {5, 7, 8}  # twice a year: early May, and around 1 August
    for m in found:
        assert m.separation <= 1 and m.start <= m.best <= m.end
    assert times_when_sun_at(PARIS, 0, 40, **year) == []


def test_light_phases_and_shadows():
    assert [light_phase(e) for e in (10, 6, 0, -1, -7, -13, -18)] == [
        Phase.DAY, Phase.GOLDEN, Phase.GOLDEN, Phase.CIVIL, Phase.NAUTICAL, Phase.ASTRONOMICAL, Phase.NIGHT
    ]  # fmt: skip
    noon = celestial(PARIS, datetime(2025, 5, 8, 11, 47, tzinfo=UTC))
    assert noon.shadow_direction == pytest.approx(360, abs=0.1)  # due north
    assert noon.shadow_length_per_metre == pytest.approx(1 / np.tan(np.radians(58.38)), abs=0.001)
    night = celestial(PARIS, datetime(2025, 5, 8, 0, tzinfo=UTC))
    assert night.shadow_direction is None and night.shadow_length_per_metre is None


def test_moon_phase_and_bright_limb():
    # Total lunar eclipse of 2025-03-14, 06:59 UTC; first quarter 2025-05-04 13:52 UTC (USNO).
    assert celestial(PARIS, datetime(2025, 3, 14, 7, tzinfo=UTC)).moon_phase == "full moon"
    evening = celestial(PARIS, datetime(2025, 5, 4, 18, tzinfo=UTC))
    assert evening.moon_phase == "first quarter"
    assert 45 < evening.moon_bright_limb < 135  # lit on the right, seen from the north
    south = celestial(LatLon(lat=-33.86, lon=151.2), datetime(2025, 5, 4, 8, tzinfo=UTC))
    assert 225 < south.moon_bright_limb < 315


def test_direction_is_east_north_up():
    assert np.allclose(direction([90, 0, 0], [0, 0, 90]), np.eye(3))
    assert angles(direction(200, -30)) == pytest.approx((200, -30))


def test_bad_input_is_explained():
    with pytest.raises(AgentMapError, match="time zone"):
        celestial(PARIS, datetime(2025, 5, 8, 9))
    with pytest.raises(AgentMapError, match="IANA"):
        sun_times(PARIS, date(2025, 5, 8), "Paris")
