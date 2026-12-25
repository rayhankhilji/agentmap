"""What the weather was at a place and time, and what it typically is, from open sources without a key.

Observed: airport reports (METAR) from the archive of the Iowa Environmental Mesonet (IEM). Its terms: "The
materials found on this website are in the public domain and may be used freely by anyone for any lawful
purpose"; attribution is appreciated. It allows one request per second and address.

Derived: NASA POWER, hourly from 2001 on a grid of 50 to 100 km (MERRA-2 weather, CERES sunlight). "No
restrictions on the use", CC BY 4.0, please cite. A model of a wide area, not a look at the sky; it adds
sunlight, aerosol and rain amounts, which airports outside the US do not report.

Left out: NOAA's ISD holds the same airport reports and ends in 2025; Open-Meteo's free service is for
non-commercial use only.

Months of reports are cached in the workspace under files/atmosphere/.
"""

from __future__ import annotations

import csv
import io
import json
import re
import threading
import time
from collections import Counter, defaultdict
from datetime import UTC, date, datetime, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

import httpx
import numpy as np
from pydantic import BaseModel, Field

from ..core import AgentMapError, Evidence, Gap, LatLon, License, Provenance, Workspace, distance

IEM = "https://mesonet.agron.iastate.edu"
POWER = "https://power.larc.nasa.gov/api/temporal/hourly/point"
IEM_LICENSE = License(
    id="public-domain",
    url=f"{IEM}/disclaimer.php",
    attribution="Iowa Environmental Mesonet, Iowa State University",
    commercial=True,
    derivatives=True,
)
POWER_LICENSE = License(
    id="CC-BY-4.0",
    url="https://registry.opendata.aws/nasa-power/",
    attribution="NASA Langley Research Center (LaRC) POWER Project",
    commercial=True,
    derivatives=True,
)

MAX_STATION_KM = 75
MAX_OFFSET = timedelta(minutes=90)

# WMO No. 306, code table 4678: present weather.
_KINDS = {
    "DZ": "drizzle", "RA": "rain", "SN": "snow", "SG": "snow grains", "IC": "ice crystals",
    "PL": "ice pellets", "GR": "hail", "GS": "small hail", "UP": "unidentified precipitation",
    "BR": "mist", "FG": "fog", "FU": "smoke", "VA": "volcanic ash", "DU": "dust", "SA": "sand",
    "HZ": "haze", "PY": "spray", "PO": "dust whirls", "SQ": "squall", "FC": "funnel cloud",
    "SS": "sandstorm", "DS": "dust storm",
}  # fmt: skip
_MANNERS = {
    "MI": "shallow", "PR": "partial", "BC": "patches", "DR": "low drifting", "BL": "blowing", "SH": "showers",
    "FZ": "freezing",
}  # fmt: skip
_WET = {"drizzle", "rain", "hail", "small hail", "ice pellets", "unidentified precipitation"}
_FALLING = _WET | {"snow", "snow grains"}
_GROUP = re.compile(rf"(\+|-|VC)?({'|'.join(_MANNERS)}|TS)?((?:{'|'.join(_KINDS)})*)")
_RECENT_RAIN = re.compile(r" RE(TS|SH|FZ)?(RA|DZ|GR|GS|PL|UP)")
# Middle of the reported class, in eighths: few 1-2, scattered 3-4, broken 5-7, overcast 8.
_COVER = {
    "FEW": ("few", 1.5 / 8),
    "SCT": ("scattered", 3.5 / 8),
    "BKN": ("broken", 6 / 8),
    "OVC": ("overcast", 1.0),
}


class Phenomenon(BaseModel):
    kind: str = Field(description="A word: rain, dust, haze, fog, mist, snow, sand, thunderstorm, ...")
    intensity: Literal["light", "moderate", "heavy"] | None = Field(
        default=None, description="Of precipitation and storms; haze, dust and fog have none"
    )
    manner: str | None = Field(default=None, description="blowing, showers, freezing, patches, shallow, ...")
    nearby: bool = Field(default=False, description="8 to 16 km away, not at the station")


class Conditions(BaseModel):
    """The state of the air at one moment. None means that the source does not say."""

    observed_at: datetime
    temperature_c: float | None = None
    dewpoint_c: float | None = None
    humidity: float | None = Field(default=None, description="0 to 1")
    wind_ms: float | None = None
    wind_gust_ms: float | None = None
    wind_from: float | None = Field(default=None, description="Degrees; None also when calm or variable")
    visibility_m: float | None = None
    visibility_at_least: bool = Field(
        default=False, description="True: the scale ends here and the real visibility can be far greater"
    )
    sky: str | None = Field(default=None, description="The reported cloud class in words")
    cloud_cover: float | None = Field(
        default=None, description="0 to 1; an airport reports a class, this is the middle of it"
    )
    cloud_base_m: float | None = Field(default=None, description="Lowest layer, above the station")
    cloud_free_below_m: float | None = Field(
        default=None, description="Reported free of cloud up to here; any higher cloud is not reported"
    )
    precipitation_mm_h: float | None = Field(default=None, description="Only US airports report amounts")
    phenomena: list[Phenomenon] | None = Field(default=None, description="[]: nothing significant reported")
    sunlight_wm2: float | None = Field(default=None, description="On level ground, hourly mean")
    diffuse_sunlight_wm2: float | None = Field(default=None, description="The shadowless part")
    clear_sky_sunlight_wm2: float | None = Field(default=None, description="The same hour without cloud")
    aerosol_optical_depth: float | None = Field(default=None, description="At 550 nm; 0.1 is clean air")
    raw: str | None = Field(default=None, description="The report as sent")

    def has(self, kind: str) -> bool:
        return any(p.kind == kind and not p.nearby for p in self.phenomena or [])


class Weather(Conditions):
    """Conditions for a place and moment, with where they were really seen."""

    place: LatLon
    when: datetime
    evidence: Evidence = Field(description="observed: reported by the station; derived: a reanalysis model")
    offset_minutes: float = Field(description="observed_at minus when")
    station_id: str | None = None
    station_name: str | None = None
    station_distance_m: float | None = None
    ground_wet: bool | None = Field(
        default=None,
        description="Always derived. True: liquid precipitation reported now or in the 3 hours before. "
        "False: none in 12 hours. None: in between, or too few reports. Knows nothing of puddles or snow",
    )
    provenance: Provenance
    reanalysis: Weather | None = Field(default=None, description="The model's view of the same hour")
    gaps: list[Gap] = Field(default_factory=list)


class Frequency(BaseModel):
    share_of_hours: float
    days_per_month: float = Field(description="Days with at least one hourly report of it")


class Climate(BaseModel):
    """What one month is like at the nearest station, counted from its hourly reports.

    Airports as a rule report mist, haze and dust only when visibility is 5 km or less, so a merely milky sky
    is not counted.
    """

    place: LatLon
    month: int
    years: list[int] = Field(description="Years with usable reports")
    hours: int = Field(description="Hours with a report")
    station_id: str
    station_name: str
    station_distance_m: float
    timezone: str
    phenomena: dict[str, Frequency]
    visibility_m: dict[int, float] = Field(description="By percentile: in 5% of hours it is below entry 5")
    visibility_limit_m: float = Field(description="The station's scale ends here: this value means 'or more'")
    visibility_at_limit: float = Field(description="Share of hours at the end of the scale")
    sky: dict[str, float] = Field(description="Cloud class to share of hours")
    temperature_c_by_hour: dict[int, float] = Field(description="Local hour to mean")
    evidence: Evidence = Evidence.DERIVED
    provenance: Provenance
    gaps: list[Gap] = Field(default_factory=list)


class Station(BaseModel):
    id: str
    name: str
    position: LatLon
    timezone: str
    begin: date | None
    end: date | None
    distance_m: float

    def open_on(self, day: date) -> bool:
        return (self.begin or date.min) <= day <= (self.end or date.max)


# --- fetching -----------------------------------------------------------------------------------------------

_turn = threading.Lock()
_last_request = 0.0


def _get(url: str, params: dict | None) -> bytes:
    """One polite request at a time: at least 1.2 s apart, with patience when the server is busy."""
    global _last_request
    with _turn:
        for attempt in range(4):
            time.sleep(max(0.0, _last_request + 1.2 - time.monotonic()))
            wait = 3.0 * 2**attempt
            try:
                headers = {"User-Agent": "agentmap/0.0 (open source)"}
                r = httpx.get(url, params=params, headers=headers, timeout=90, follow_redirects=True)
                if r.status_code == 200:
                    return r.content
                problem = f"HTTP {r.status_code}"
                if r.status_code != 429 and r.status_code < 500:
                    break
                if r.headers.get("retry-after", "").isdigit():
                    wait = min(60.0, float(r.headers["retry-after"]))
            except httpx.HTTPError as e:
                problem = type(e).__name__
            finally:
                _last_request = time.monotonic()
            if attempt < 3:
                time.sleep(wait)
    raise AgentMapError(f"{httpx.URL(url).host} did not answer: {problem}")


def _cached(
    ws: Workspace,
    name: str,
    url: str,
    params: dict | None = None,
    *,
    starts: str,
    settled: datetime | None = None,
    max_age: timedelta = timedelta(hours=1),
) -> str:
    """Text of a url, kept for good once `settled` is past; until then under recent/ for `max_age`."""
    final, recent = ws.path(f"files/atmosphere/{name}"), ws.path(f"files/atmosphere/recent/{name}")
    if final.exists():
        return final.read_text(encoding="utf-8")
    now = datetime.now(UTC)
    done = settled is not None and now > settled
    if not done and recent.exists():
        if now - datetime.fromtimestamp(recent.stat().st_mtime, UTC) < max_age:
            return recent.read_text(encoding="utf-8")
    data = _get(url, params)
    text = data.decode("utf-8", "replace")
    if not text.startswith(starts):
        raise AgentMapError(f"{httpx.URL(url).host} sent something unexpected: {text[:120]!r}")
    ws.write("atmosphere", name if done else f"recent/{name}", data)
    return text


# --- airport reports ----------------------------------------------------------------------------------------


def parse_phenomena(codes: str) -> list[Phenomenon]:
    """Present weather groups of a METAR, such as '-TSRA BLDU', as words. Unknown groups are skipped."""
    found = []
    for group in codes.split():
        m = _GROUP.fullmatch(group)
        if not m:
            continue
        sign, manner, kinds = m.groups()
        nearby = sign == "VC"
        strength = {"+": "heavy", "-": "light"}.get(sign, "moderate")
        if manner == "TS":
            found.append(Phenomenon(kind="thunderstorm", nearby=nearby))
        elif manner == "SH" and not kinds:
            found.append(Phenomenon(kind="unidentified precipitation", manner="showers", nearby=nearby))
        for code in re.findall("..", kinds):
            kind = _KINDS[code]
            graded = kind in _FALLING or kind in ("sandstorm", "dust storm", "funnel cloud")
            found.append(
                Phenomenon(
                    kind=kind,
                    intensity=strength if graded and not nearby else None,
                    manner=_MANNERS.get(manner),
                    nearby=nearby,
                )
            )
    return found


def _sky(row: dict[str, str], body: str) -> dict:
    layers = [
        (row[f"skyc{i}"].strip(), float(row[f"skyl{i}"]) * 0.3048 if row[f"skyl{i}"] else None)
        for i in range(1, 5)
        if row[f"skyc{i}"].strip()
    ]
    clouds = [(_COVER[c], base) for c, base in layers if c in _COVER]
    if clouds:
        (word, cover), _ = max(clouds, key=lambda layer: layer[0][1])
        bases = [round(base) for _, base in clouds if base is not None]
        return {"sky": word, "cloud_cover": cover, "cloud_base_m": min(bases, default=None)}
    words = {code for code, _ in layers} | set(body.split())
    if words & {"VV"}:
        return {"sky": "obscured"}
    if words & {"SKC"}:
        return {"sky": "clear", "cloud_cover": 0.0}
    if words & {"CLR"}:  # automatic stations look no higher than 12,000 ft
        return {"sky": "no cloud below 3700 m", "cloud_free_below_m": 3700}
    if words & {"CAVOK", "NSC"}:  # 5,000 ft; over mountains the limit is higher
        return {"sky": "no cloud below 1500 m", "cloud_free_below_m": 1500}
    if words & {"NCD"}:
        return {"sky": "no cloud detected"}
    return {}


def _visibility(row: dict[str, str], body: str) -> dict:
    metres = re.search(r" (\d{4})(?:NDV)?(?= |$)", body)
    if " CAVOK" in body or (metres and metres[1] == "9999"):
        return {"visibility_m": 10000, "visibility_at_least": True}
    if metres:
        return {"visibility_m": int(metres[1])}
    if not row["vsby"]:
        return {}
    miles = float(row["vsby"])
    # Reports rebuilt from the older ISD archive give 9999 and CAVOK as 6 or 7 miles.
    top = miles >= 10 or ("IEM_DS3505" in row["metar"] and miles >= 6.2)
    return {"visibility_m": round(miles * 1609.344), "visibility_at_least": top}


def parse_report(row: dict[str, str]) -> Conditions:
    """One line of the Mesonet's table. Units and codes become SI and words; what is absent stays None."""

    def number(key: str) -> float | None:
        return float(row[key]) if row[key] else None

    def celsius(key: str) -> float | None:
        f = number(key)
        return None if f is None else round((f - 32) / 1.8, 1)

    def metres_per_second(key: str) -> float | None:
        knots = number(key)
        return None if knots is None else round(knots * 0.514444, 1)

    observed_at = datetime.fromisoformat(row["valid"]).replace(tzinfo=UTC)
    raw = row["metar"]
    # What follows is a forecast or remarks and must not be read as the present.
    body = re.split(r" (?:TEMPO|BECMG|NOSIG|RMK)\b", raw)[0]
    codes = row["wxcodes"].strip()
    silent = not codes and (not raw or "IEM_DS3505" in raw or re.search(r" //(?= |$)", body))
    humidity, rain = number("relh"), None
    # Elsewhere the archive says 0.00 even in a downpour. Special reports hold only part of an hour.
    if " AO2" in raw and observed_at.minute >= 45 and row["p01i"]:
        rain = round(float(row["p01i"]) * 25.4, 2)
    wind = metres_per_second("sknt")
    return Conditions(
        observed_at=observed_at,
        temperature_c=celsius("tmpf"),
        dewpoint_c=celsius("dwpf"),
        humidity=None if humidity is None else round(min(humidity, 100) / 100, 3),
        wind_ms=wind,
        wind_gust_ms=metres_per_second("gust"),
        wind_from=number("drct") if wind else None,
        **_visibility(row, body),
        **_sky(row, body),
        precipitation_mm_h=rain,
        phenomena=None if silent else parse_phenomena(codes),
        raw=raw or None,
    )


def stations(place: LatLon, *, workspace: Workspace | None = None) -> list[Station]:
    """Airports with a report archive within 75 km, nearest first."""
    ws, month = workspace or Workspace(), timedelta(days=30)
    text = _cached(ws, "iem/networks.json", f"{IEM}/geojson/networks.geojson", starts="{", max_age=month)
    found = []
    for network in json.loads(text)["features"]:
        if not network["id"].endswith("_ASOS") or not network["geometry"]:
            continue
        lons, lats = zip(*network["geometry"]["coordinates"][0], strict=True)
        # Outlines can span the date line, so longitudes are compared around their middle.
        margin = 1 / max(0.05, np.cos(np.radians(place.lat)))  # a degree of latitude, in longitude
        reach = (max(lons) - min(lons)) / 2 + margin
        off = (place.lon - (max(lons) + min(lons)) / 2 + 180) % 360 - 180
        if abs(off) > reach or not min(lats) - 1 <= place.lat <= max(lats) + 1:
            continue
        name = network["id"]
        text = _cached(
            ws, f"iem/{name}.json", f"{IEM}/geojson/network/{name}.geojson", starts="{", max_age=month
        )
        for f in json.loads(text)["features"]:
            lon, lat = f["geometry"]["coordinates"]
            position, p = LatLon(lat=lat, lon=lon), f["properties"]
            if abs(lat - place.lat) > 1 or (away := distance(place, position)) > MAX_STATION_KM * 1000:
                continue
            begin, end = (
                date.fromisoformat(p[k]) if p[k] else None for k in ("archive_begin", "archive_end")
            )
            found.append(
                Station(id=f["id"], name=p["sname"], position=position, timezone=p["tzname"] or "UTC",
                        begin=begin, end=end, distance_m=round(away))
            )  # fmt: skip
    return sorted(found, key=lambda s: s.distance_m)


def _month_url(station: str, year: int, month: int) -> str:
    start, end = date(year, month, 1), date(year + month // 12, month % 12 + 1, 1)
    fields = "tmpf,dwpf,relh,drct,sknt,p01i,vsby,gust,wxcodes,metar,"
    fields += "skyc1,skyc2,skyc3,skyc4,skyl1,skyl2,skyl3,skyl4"
    return (
        f"{IEM}/cgi-bin/request/asos.py?station={station}&data={fields}&sts={start}T00:00Z&ets={end}T00:00Z"
        "&tz=Etc/UTC&format=onlycomma&missing=empty&trace=0.0001"
    )


def reports(station: str, year: int, month: int, *, workspace: Workspace | None = None) -> list[Conditions]:
    """All reports of a station in one UTC month, in order of time. Empty if it sent none."""
    over = datetime(year + month // 12, month % 12 + 1, 1, tzinfo=UTC) + timedelta(days=2)
    name = f"iem/{station}-{year}-{month:02}.csv"
    text = _cached(
        workspace or Workspace(), name, _month_url(station, year, month), starts="station,valid", settled=over
    )
    return [parse_report(row) for row in csv.DictReader(io.StringIO(text))]


def _ground_wet(history: list[Conditions], when: datetime) -> bool | None:
    """From the reports up to `when`; see Weather.ground_wet."""

    def rained(report: Conditions) -> bool:
        return any(map(report.has, _WET)) or bool(_RECENT_RAIN.search(report.raw or ""))

    begin, end = when - timedelta(hours=12), when + timedelta(minutes=10)
    past = [r for r in history if begin <= r.observed_at <= end]
    if any(rained(r) for r in past if r.observed_at >= when - timedelta(hours=3)):
        return True
    hours = {r.observed_at.replace(minute=0) for r in past if r.phenomena is not None}
    return False if len(hours) >= 10 and not any(map(rained, past)) else None


# --- reanalysis ---------------------------------------------------------------------------------------------

_POWER_FIELDS = {
    "T2M": "temperature_c",
    "T2MDEW": "dewpoint_c",
    "RH2M": "humidity",
    "WS10M": "wind_ms",
    "WD10M": "wind_from",
    "PRECTOTCORR": "precipitation_mm_h",
    "CLOUD_AMT": "cloud_cover",
    "ALLSKY_SFC_SW_DWN": "sunlight_wm2",
    "ALLSKY_SFC_SW_DIFF": "diffuse_sunlight_wm2",
    "CLRSKY_SFC_SW_DWN": "clear_sky_sunlight_wm2",
    "AOD_55": "aerosol_optical_depth",
}


def reanalysis_at(place: LatLon, when: datetime, *, workspace: Workspace | None = None) -> Weather:
    """NASA POWER for the hour that contains `when`: modelled for a wide area, never seen."""
    hour = _utc(when).replace(minute=0, second=0, microsecond=0)
    if hour.year < 2001:
        raise AgentMapError("the hourly reanalysis (NASA POWER) begins in 2001")
    lat, lon, day = round(place.lat, 2), round(place.lon, 2), hour.strftime("%Y%m%d")
    params = {
        "parameters": ",".join(_POWER_FIELDS), "community": "RE", "latitude": lat, "longitude": lon,
        "start": day, "end": day, "format": "JSON", "time-standard": "UTC",
    }  # fmt: skip
    text = _cached(
        workspace or Workspace(),
        f"power/{lat}_{lon}_{day}.json",
        POWER,
        params,
        starts="{",
        settled=hour + timedelta(days=120),  # recent months are provisional and are replaced later
        max_age=timedelta(days=1),
    )
    table = json.loads(text)["properties"]["parameter"]
    key, values = hour.strftime("%Y%m%d%H"), {}
    for source, field in _POWER_FIELDS.items():
        value = table.get(source, {}).get(key, -999)
        if value != -999 and not (source == "AOD_55" and value == 0):  # air is never that clean: not known
            values[field] = round(value / 100, 4) if field in ("humidity", "cloud_cover") else value
    if not values:
        raise AgentMapError(f"the reanalysis (NASA POWER) has nothing for {hour:%Y-%m-%d %H} UTC yet")
    middle = hour + timedelta(minutes=30)
    return Weather(
        place=place,
        when=when,
        evidence=Evidence.DERIVED,
        observed_at=middle,
        offset_minutes=round((middle - when).total_seconds() / 60, 1),
        provenance=Provenance(
            source="nasa-power",
            url=str(httpx.URL(POWER, params=params)),
            license=POWER_LICENSE,
            captured_at=middle,
        ),
        **values,
    )


# --- questions ----------------------------------------------------------------------------------------------


def _utc(when: datetime) -> datetime:
    if when.utcoffset() is None:
        raise AgentMapError(f"{when} has no time zone")
    return when.astimezone(UTC)


def _nearest_report(place: LatLon, utc: datetime, ws: Workspace, gaps: list[Gap]) -> Weather | None:
    try:
        near = stations(place, workspace=ws)
    except AgentMapError as e:
        gaps.append(Gap(what="airport reports", why=str(e), where=place, tried=["iem-asos"]))
        return None
    tried = []
    for s in [s for s in near if s.open_on(utc.date())][:4]:
        moments = (utc - timedelta(hours=12), utc + MAX_OFFSET)
        months = sorted({(t.year, t.month) for t in moments if t <= datetime.now(UTC)})
        try:
            history = [r for y, m in months for r in reports(s.id, y, m, workspace=ws)]
        except AgentMapError as e:
            tried.append(f"{s.id}: {e}")
            continue
        best = min(history, key=lambda r: abs(r.observed_at - utc), default=None)
        if best is None or abs(best.observed_at - utc) > MAX_OFFSET:
            tried.append(f"{s.id}: no report within {MAX_OFFSET.seconds // 60} minutes")
            continue
        source = Provenance(
            source="iem-asos",
            source_id=s.id,
            url=_month_url(s.id, best.observed_at.year, best.observed_at.month),
            license=IEM_LICENSE,
            captured_at=best.observed_at,
        )
        return Weather(
            **dict(best),
            place=place,
            when=utc,
            evidence=Evidence.OBSERVED,
            offset_minutes=round((best.observed_at - utc).total_seconds() / 60, 1),
            station_id=s.id,
            station_name=s.name,
            station_distance_m=s.distance_m,
            ground_wet=_ground_wet(history, utc),
            provenance=source,
        )
    why = "the nearest stations have none" if tried else f"no station within {MAX_STATION_KM} km"
    gaps.append(Gap(what=f"airport report for {utc:%Y-%m-%d %H:%M} UTC", why=why, where=place, tried=tried))
    return None


def weather_at(place: LatLon, when: datetime, *, workspace: Workspace | None = None) -> Weather:
    """The weather at a past moment: the nearest airport's report, with the reanalysis beside it.

    Without a report within 75 km and 90 minutes the reanalysis takes its place, marked as derived. The two
    are never mixed: a field the airport did not report is None and may be found in `reanalysis`.
    """
    utc, ws, gaps = _utc(when), workspace or Workspace(), []
    if utc > datetime.now(UTC):
        raise AgentMapError(f"{when} is in the future; climate() tells what is typical")
    observed = _nearest_report(place, utc, ws, gaps)
    try:
        model = reanalysis_at(place, when, workspace=ws)
    except AgentMapError as e:
        gaps.append(Gap(what="reanalysis", why=str(e), where=place, tried=["nasa-power"]))
        model = None
    if not observed and not model:
        raise AgentMapError("no weather found: " + "; ".join(f"{g.what}: {g.why}" for g in gaps))
    if not observed:
        return model.model_copy(update={"gaps": gaps})
    return observed.model_copy(update={"when": when, "reanalysis": model, "gaps": gaps})


def climate(place: LatLon, month: int, *, years: int = 5, workspace: Workspace | None = None) -> Climate:
    """What a month is like: how often haze, dust, rain or fog occur, visibility, sky, warmth by hour.

    Counts the last `years` years at the nearest station that reports in at least half the hours. A few
    years show what is usual, not the extremes.
    """
    if not 1 <= month <= 12 or not 1 <= years <= 30:
        raise AgentMapError("month must be 1 to 12 and years 1 to 30")
    ws, today, tried = workspace or Workspace(), datetime.now(UTC), []
    last = today.year - (month >= today.month)
    wanted = range(last - years + 1, last + 1)
    for station in stations(place, workspace=ws)[:6]:
        if not station.open_on(date(last, month, 1)):
            tried.append(f"{station.id}: not reporting in {last}")
            continue
        # One report per hour, the first, so that extra reports in bad weather do not count double.
        hourly: dict[datetime, Conditions] = {}
        for year in wanted:
            for r in reports(station.id, year, month, workspace=ws):
                hourly.setdefault(r.observed_at.replace(minute=0), r)
        if len(hourly) >= years * 360:
            return _summary(place, month, station, hourly, wanted, tried)
        tried.append(f"{station.id}: only {len(hourly)} hours in {years} years")
    raise AgentMapError(f"no station within {MAX_STATION_KM} km has enough reports. {'; '.join(tried)}")


def _summary(
    place: LatLon,
    month: int,
    station: Station,
    hourly: dict[datetime, Conditions],
    wanted: range,
    tried: list[str],
) -> Climate:
    zone = ZoneInfo(station.timezone)
    hours, days, warmth = Counter(), defaultdict(set), defaultdict(list)
    all_days = set()
    for t, r in hourly.items():
        local = t.astimezone(zone)
        if r.temperature_c is not None:
            warmth[local.hour].append(r.temperature_c)
        if r.phenomena is not None:
            all_days.add(local.date())
            for kind in {p.kind for p in r.phenomena if not p.nearby}:
                hours[kind] += 1
                days[kind].add(local.date())
    known = sum(r.phenomena is not None for r in hourly.values())
    seen = [r for r in hourly.values() if r.visibility_m is not None]
    limit = max((r.visibility_m for r in seen if r.visibility_at_least), default=10000)
    metres = [min(r.visibility_m, limit) for r in seen]
    percentiles = (1, 5, 10, 25, 50) if metres else ()
    sky = Counter(r.sky for r in hourly.values() if r.sky)
    month_days = (date(2023 + month // 12, month % 12 + 1, 1) - date(2023, month, 1)).days
    present = sorted({t.year for t in hourly if t.month == month})
    missing = sorted(set(wanted) - set(present))
    gaps = [Gap(what="nearer station", why=t, where=place) for t in tried]
    gaps += [Gap(what=f"{station.id} in {y}-{month:02}", why="no reports", where=place) for y in missing]
    return Climate(
        place=place,
        month=month,
        years=present,
        hours=len(hourly),
        station_id=station.id,
        station_name=station.name,
        station_distance_m=station.distance_m,
        timezone=station.timezone,
        phenomena={
            kind: Frequency(
                share_of_hours=round(n / known, 4),
                days_per_month=round(len(days[kind]) / len(all_days) * month_days, 1),
            )
            for kind, n in hours.most_common()
        },
        visibility_m={p: round(float(np.percentile(metres, p))) for p in percentiles},
        visibility_limit_m=limit,
        visibility_at_limit=round(sum(m >= limit for m in metres) / max(1, len(metres)), 4),
        sky={word: round(n / sky.total(), 4) for word, n in sky.most_common()},
        temperature_c_by_hour={h: round(float(np.mean(warmth[h])), 1) for h in sorted(warmth)},
        provenance=Provenance(
            source="iem-asos",
            source_id=station.id,
            url=_month_url(station.id, present[-1], month),
            license=IEM_LICENSE,
        ),
        gaps=gaps,
    )
