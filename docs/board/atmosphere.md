# atmosphere

**State:** sun, moon, weather history and street lamps work. The sky model and relighting of photos are in progress.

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
Coming next: `Sky` (radiance, environment maps as .hdr and .exr), relighting of photos and panoramas, and clean
material colours (light removed) for forge.

## Measured
- Sun against JPL Horizons, 200 moments, five cities, 1950 to 2100: at most 0.003 degrees off; moon 0.006.
- Rise and set against the US Naval Observatory: within 40 s (its values are whole minutes).
- Paris lamp register against a Panoramax picture: the same lantern at azimuth 34.3 and 34.2 degrees.

## Known limits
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
