# atmosphere

**State: paused on 25 December 2026 at the lead's request (shared budget), everything pushed.**

| part | state |
|---|---|
| Sun, moon, weather history, street lamps | works, tested |
| Sky radiance, HDR environment (`sky.py`), `.hdr`/`.exr` files (`hdr.py`) | runs; `sky.py` has no tests or full validation yet |
| Relighting a street view: golden hour | works on one Paris view at 3840 x 2160, see `tests/atmosphere/lab/paris_golden_hour.jpg` |
| Clean material colour (light removed) for forge | falls out of relighting (`Picture`, `Place.albedo`); for dull skies only, not packaged |
| Night (`night.py`), wet ground (`wet.py`) | written, **no picture made yet** |
| Full panoramas, haze, dust, fog, falling rain, snow, recipes, agent tools | not started |

**Faults seen in the golden hour picture:** a faint dot pattern where shadow edges cross the road, pale fringes
around the two pedestrians, windows still reflect the old sky, no clouds.
From the lead's review: the pedestrians are far too bright against the road and look cut out; the dotted shadow edge on
the crossing gives the picture away first; the left facade is warm although it lies in shade, so check that this
light really comes from the sunlit side opposite. Night only once these are fixed.

**Next, in order:** move `weather.py` and `lamps.py` from httpx to `agentmap.core.http`; fix those faults; finish night and rainy dusk of the same view (lamps from the register, bulbs and neon
already burning in the photo, lit windows); the same for whole panoramas so an agent can look around; recipe and
"altered" mark; one tool, `views` in, altered views out with the same camera.

## Interface (Python)
```python
from agentmap.atmosphere.sun import celestial, sun_times, find_time, times_when_sun_at, direction
celestial(place: LatLon, when: datetime) -> Celestial     # sun, moon, phase of light, shadow direction and length
sun_times(place, day, tz) -> SunTimes                     # dawn, sunrise, golden hour, noon, sunset, dusk
times_when_sun_at(place, azimuth, elevation, start=, end=, tz=)   # when does light come from there

from agentmap.atmosphere.weather import weather_at, climate
weather_at(place, when) -> Weather                        # nearest airport report, with its distance
climate(place, month, years=5) -> Climate                 # how often haze, dust, rain, fog; typical visibility

from agentmap.atmosphere.lamps import street_lamps
street_lamps(place, radius=120) -> list[StreetLamp]       # Paris: every luminaire with lumens and kelvin; else OSM

from agentmap.atmosphere.rays import rays, project, reproject   # pixels <-> directions, perspective and 360
```
Usable but still moving: `sky.Sky(sun_azimuth, sun_elevation, Air(...))` with `.radiance(dirs)`, `.environment(width)`,
`.sun_illuminance`, `.irradiance(normals)`, all in cd/m2 and lux; `hdr` for the files; `geometry`, `place`, `relight`.

How relighting works: depth and materials per view, joined into one panorama of distances; the photo divided by the
light it was taken in, traced through that shape; multiplied by the new light with cast shadows and bounces.

## Measured
- Sun against JPL Horizons, 200 moments, five cities, 1950 to 2100: at most 0.003 degrees off; moon 0.006.
- Rise and set against the US Naval Observatory: within 40 s (its values are whole minutes).
- Paris lamp register against a Panoramax picture: the same lantern at azimuth 34.3 and 34.2 degrees.

- Sky, spot checks only: end of civil twilight 3.2 lux (published about 3.4), sun and clear sky at 60 degrees 104,000 lux.

## Known limits
- One panorama gives shape up to scale. Scale is an assumed camera height of 2.5 m, which matches one known lamp.
- What the camera could not see is only bounded by a guessed thickness; shadows from there are approximate.
- Depth and materials need networks (minutes per panorama on a processor); they are not in the `atmosphere` extra yet.
- Weather comes from the nearest airport, often more than 10 km away. Rain amounts are only known in the US.
- Whether the ground was wet is derived from reports of the hours before; not checked against pictures.
- Outside Paris, lamps rarely have a known brightness. It then stays `None`.

## Licences
| used | licence |
|---|---|
| Iowa Environmental Mesonet (airport reports) | public domain |
| NASA POWER | CC BY 4.0 |
| Paris `eclairage-public`, OpenStreetMap | ODbL 1.0, share-alike for the data |
| numba, OpenCV | BSD 2-Clause, Apache 2.0 |
| Depth Anything 3 Mono Large, code and weights | Apache 2.0 |
| EoMT Large ADE20K (weights), Grounding DINO base, SAM 2.1 base+ | MIT, Apache 2.0, Apache 2.0 |
| MoGe 2 | not used: the weights are marked non-commercial |

## Needs
- **street:** heading, pitch and roll of panoramas as recorded, and the full-resolution file.
- **recon, ground:** metric depth or building heights would replace the camera height assumed for scale.
