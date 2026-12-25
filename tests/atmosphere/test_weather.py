import csv
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from agentmap.atmosphere import weather
from agentmap.atmosphere.weather import climate, parse_phenomena, parse_report, weather_at
from agentmap.core import AgentMapError, Evidence, LatLon, Workspace

TEXT = (Path(__file__).parent / "data" / "reports.csv").read_text()
ROWS = {(r["station"], r["valid"]): r for r in csv.DictReader(TEXT.splitlines())}
SHARJAH = LatLon(lat=25.3575, lon=55.3880)


def report(station: str, valid: str):
    return parse_report(ROWS[station, valid])


def words(codes: str):
    return [(p.kind, p.intensity, p.manner, p.nearby) for p in parse_phenomena(codes)]


def test_present_weather_groups():
    assert words("-RA BR") == [("rain", "light", None, False), ("mist", None, None, False)]
    assert words("+TSRAGR") == [
        ("thunderstorm", None, None, False),
        ("rain", "heavy", None, False),
        ("hail", "heavy", None, False),
    ]
    assert words("BLDU SA HZ FG SN") == [
        ("dust", None, "blowing", False),
        ("sand", None, None, False),
        ("haze", None, None, False),
        ("fog", None, None, False),
        ("snow", "moderate", None, False),
    ]
    assert words("VCSH VCTS") == [
        ("unidentified precipitation", None, "showers", True),
        ("thunderstorm", None, None, True),
    ]
    assert words("FZRA MIFG +SS") == [
        ("rain", "moderate", "freezing", False),
        ("fog", None, "shallow", False),
        ("sandstorm", "heavy", None, False),
    ]
    assert words("// NSW XYZ") == []


def test_dust_day_in_sharjah():
    r = report("OMSJ", "2022-08-14 09:00")
    assert r.has("dust") and r.visibility_m == 500 and not r.visibility_at_least
    assert (r.temperature_c, r.dewpoint_c, r.wind_ms, r.wind_from) == (41, 17, 3.6, 230)
    assert r.cloud_cover is None and r.cloud_free_below_m == 1500


def test_storm_reports_no_amount_of_rain():
    r = report("OMSJ", "2024-04-16 15:00")
    assert [p.kind for p in r.phenomena] == ["thunderstorm", "rain"] and r.phenomena[1].intensity == "heavy"
    assert r.precipitation_mm_h is None  # the archive says 0.00, which is not true
    assert (r.sky, r.cloud_cover, r.cloud_base_m, r.wind_gust_ms) == ("broken", 0.75, 152, 19.5)


def test_forecast_part_is_not_the_present():
    r = report("OMSJ", "2024-04-16 09:00")
    assert r.phenomena == [] and r.visibility_m == 10000 and r.visibility_at_least


def test_us_report_has_an_hourly_amount():
    r = report("NYC", "2024-01-09 20:51")
    assert r.precipitation_mm_h == 1.27 and r.visibility_m == 6437 and r.wind_from is None
    assert report("NYC", "2024-01-09 17:27").precipitation_mm_h is None  # special report, part of an hour


def test_old_archive_line_does_not_claim_fair_weather():
    r = report("LFPB", "1975-01-09 00:00")
    assert r.phenomena is None and r.sky is None and r.visibility_at_least


def test_automatic_station_without_weather_sensor():
    row = ROWS["LFPB", "2025-05-08 09:00"]
    blind = row | {"metar": "LFPB 080900Z AUTO 36006KT 9999 // SCT020 15/09 Q1016"}
    assert parse_report(blind).phenomena is None
    assert parse_report(row).phenomena == []


@pytest.fixture
def service(monkeypatch):
    """The two services, answering from fixtures. `calls` holds the urls asked."""
    calls = []
    square = [[54, 23], [54, 26], [57, 26], [57, 23], [54, 23]]
    props = {"sname": "Sharjah", "tzname": "Asia/Dubai", "archive_begin": "1944-01-01", "archive_end": None}
    names = {"features": [{"id": "AE__ASOS", "geometry": {"coordinates": [square]}}]}
    network = {
        "features": [{"id": "OMSJ", "properties": props, "geometry": {"coordinates": [55.5172, 25.3286]}}]
    }

    def get(url, params):
        calls.append(url)
        if "asos.py" in url:
            return TEXT.encode()
        if url == weather.POWER:
            hour = {f"{params['start']}{h:02}": 80.0 for h in range(24)}
            table = {"CLOUD_AMT": hour, "T2M": {k: -999.0 for k in hour}, "AOD_55": {k: 0.0 for k in hour}}
            return json.dumps({"properties": {"parameter": table}}).encode()
        return json.dumps(names if "networks" in url else network).encode()

    monkeypatch.setattr(weather, "_get", get)
    return calls


def test_weather_at_keeps_seen_and_modelled_apart(service, tmp_path):
    ws, when = Workspace(tmp_path), datetime(2024, 4, 16, 15, 5, tzinfo=UTC)
    w = weather_at(SHARJAH, when, workspace=ws)
    assert (w.station_id, w.evidence, w.offset_minutes) == ("OMSJ", Evidence.OBSERVED, -5)
    assert w.station_distance_m == pytest.approx(13400, abs=100)
    assert w.has("rain") and w.ground_wet is True
    assert w.reanalysis.evidence == Evidence.DERIVED and w.reanalysis.cloud_cover == 0.8
    assert w.reanalysis.temperature_c is None and w.reanalysis.aerosol_optical_depth is None
    asked = len(service)
    assert weather_at(SHARJAH, when, workspace=ws) == w
    assert len(service) == asked


def test_without_a_station_the_model_takes_over_and_says_so(service, tmp_path):
    w = weather_at(
        LatLon(lat=0, lon=-30), datetime(2024, 1, 1, 12, tzinfo=UTC), workspace=Workspace(tmp_path)
    )
    assert w.evidence == Evidence.DERIVED and w.station_id is None and w.ground_wet is None
    assert "no station" in w.gaps[0].why


def test_ground_wet_needs_enough_reports(service, tmp_path):
    ws = Workspace(tmp_path)
    dusty = weather_at(SHARJAH, datetime(2022, 8, 14, 14, tzinfo=UTC), workspace=ws)
    assert dusty.has("dust") and dusty.ground_wet is None  # the fixture holds nine hours only
    hours_after = weather_at(SHARJAH, datetime(2024, 4, 16, 23, tzinfo=UTC), workspace=ws)
    assert hours_after.ground_wet is None  # rain five hours before


def test_climate_refuses_thin_data(service, tmp_path):
    with pytest.raises(AgentMapError, match="only .* hours"):
        climate(SHARJAH, 4, workspace=Workspace(tmp_path))


def test_bad_questions_are_explained(tmp_path):
    ws = Workspace(tmp_path)
    with pytest.raises(AgentMapError, match="time zone"):
        weather_at(SHARJAH, datetime(2024, 1, 1), workspace=ws)
    with pytest.raises(AgentMapError, match="future"):
        weather_at(SHARJAH, datetime.now(UTC) + timedelta(days=1), workspace=ws)


@pytest.mark.live
def test_live_paris(tmp_path):
    w = weather_at(
        LatLon(lat=48.8602, lon=2.3411), datetime(2025, 5, 8, 9, 4, tzinfo=UTC), workspace=Workspace(tmp_path)
    )
    assert w.station_id == "LFPB" and w.temperature_c == 15 and w.ground_wet is False
    assert w.reanalysis.sunlight_wm2 > 500


@pytest.mark.live
def test_live_sharjah_has_haze_and_dust(tmp_path):
    c = climate(SHARJAH, 7, years=2, workspace=Workspace(tmp_path))
    assert c.phenomena["dust"].days_per_month > 1 and c.phenomena["haze"].days_per_month > 1
    assert c.temperature_c_by_hour[13] > c.temperature_c_by_hour[5] + 4
