# atmosphere

**State: resting until after 29 December 2026. Three lab pictures (Paris, Lille by night, Lille wet); the night method failed its
second test on random views, so there is no tool.**

| part | state |
|---|---|
| Sun, moon, weather history, street lamps | works, tested |
| Sky radiance, HDR environment (`sky.py`), `.hdr`/`.exr` files (`hdr.py`) | runs; `sky.py` has no tests or full validation yet |
| Relighting a street view: golden hour | works on one Paris view at 3840 x 2160, see `tests/atmosphere/lab/paris_golden_hour.jpg` |
| Clean material colour (light removed) for forge | falls out of relighting (`Picture`, `Place.albedo`); for dull skies only, not packaged |
| Night | one Lille view, `tests/atmosphere/lab/lille_night.jpg`, with its record beside it; still lab scripts |
| Wet ground | the same Lille view, `tests/atmosphere/lab/lille_wet_night.jpg`; lab script, `wet.py` partly used |
| Full panoramas, haze, dust, fog, falling rain, snow, recipes, agent tools | not started |

**Paris golden hour, faults worked through on 26 December:**
- Pedestrians: the one on the right now stands in the scene. The walking one is still a little bright: his feet are
  just at the edge of the shade. Neither throws a readable shadow of his own.
- Shadow edges are clean. The warm light on the shaded left front is right: it comes from the sunlit side opposite.
- Open, from the lead's second look, most visible first: the walking person glows and throws no shadow on the road; the
  smeared patch at the upper left behind the balcony; windows reflect the old sky; blurred faces turn into orange blobs.
  A rule for people: where a person's shape is not known well enough, the result says so. No clouds either.
- Peak memory 3.9 GB at 3840 x 2160: fine for a lab picture, not for a tool.

**Lille by night, 26 December.** Lanterns measured from neighbouring panoramas (nearest within 11 cm; OpenStreetMap has none
on this street), shop light in cd/m2 from the photo, light on the ground 18 lux in the middle.
- Can one tell? At screen size perhaps not at once; at full size yes: shadows of the bollards start beside their feet, window
  edges at the upper left are ragged, the far end of the street is muddy, the shop floor has coloured noise.
- By hand: outlines of four lit panes and of the nearest lantern. The detector finds panes but not yet which are lit.
- Cost: networks about 10 minutes and 2.4 GB on this processor, once per panorama; after that 1 minute to take the view
  apart (1.44 GB) and 1.5 minutes per light (1.58 GB): the limit of 1.5 GB is not met yet.
- For **street**: the Lille panoramas of 23 September 2026 carry times two hours early (04:33Z shows an 8 degree sun, which
  stood there at 06:33Z). For everyone: depth from one panorama was 15 to 25 % too large here with a camera height of
  2.5 m; two neighbouring panoramas give the scale.

**Lille, wet, 26 December.** The depth map shows a crowned street with two gutters; water stands there, a film lies
elsewhere, and setts get their relief from the photo's dark joints. No falling rain: not tried, so not shown. Faults: the
standing water is hardly visible, single kerb stones stay dry, walls and awnings are dry. 2.5 minutes, 2.06 GB.

## The night tool: failed its test twice, so there is none (26 December)
`prep.py`, `look.py`, `dark.py` in `tests/atmosphere/lab` make a night view of a panorama view, nothing outlined by hand.
**Second test, six drawn views: not passed** (`six_random.jpg`, `.json`; rules, seed, pass mark and method pushed before the
draw, 77eb6bf). Asked for: four of six convincing or rightly refused, at least three pictures. Got: **no picture at all**,
three rightly refused, three wrongly. So it says nothing about how good the pictures are. Judged by eye, by the author.
- Right: Liege, Turin, Rome. Hard sun, and no ride on another day within 100 m.
- Utrecht, wrong: "hardly any sky". Clouds show between bare branches; the measure only counts large pieces of sky.
- Ghent, wrong: "no lamp confirmed". One hangs on the wall; its neighbours, 15 m off, match in 20 and 19 points, 40 needed.
- Montpellier, wrong twice: the photo asked for is sunny, the replacement 92 m away was taken for dull and is sunny too.
  Only the missing match of its lamp stopped it: the check for sun let one through.

**First test: 0 of 3** (`three_random.jpg`). Night not noticed, sun not noticed, a clock and poles taken for lamps.

**Good on views it was improved on** (`development.jpg`: Tarbes, Quimper, Leuven, Laval). That shows what it can do, not how
often. Of the other development views, several are refused; Vannes came out bad and led to the last rule.

| measured, 4 cores | time | memory |
|---|---|---|
| networks, one after another | 200 to 270 s, once 406 s beside other work | 1.61 to 1.65 GB at most |
| light, 1920 x 1080 | 119 to 169 s | 1.37 to 1.50 GB |

**Next round, not before 30 December, on new views only** (order from the lead):
1. Match neighbours 15 m apart and more. Find the dull neighbour photo reliably: most street photographs show hard sun.
2. State doubts instead of refusing: make the picture and say "one lamp in view is not lit: its place is not confirmed" or
   "bare branches: sky between them may be too bright". Refuse only what is false as a whole, which is hard sun.
3. Faults the lead saw in `development.jpg`: Tarbes, shop windows and signs too readable for two lamps, pale halo round the
   building at the top right; Laval, leaves at the upper right glow with no lamp near.
4. Then sun seen by its shadows, tilted panoramas, 1.5 GB. Lamps from the map: Overpass resets connections from here.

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
- What the camera could not see is only bounded by a guessed thickness; shadows from there are approximate.
- Depth and materials need networks (minutes per panorama on a processor); they are not in the `atmosphere` extra yet.
- Weather comes from the nearest airport, often more than 10 km away. Rain amounts are only known in the US.
- Whether the ground was wet is derived from reports of the hours before; not checked against pictures.
- Outside Paris, lamps rarely have a known brightness. It then stays `None`.
- **Camera height sets every distance and is not settled.** 2.5 m matches one known lamp in Paris. In Rue Esquermoise street finds about 1.7 m (1.5 to 1.8, from
  24 fronts), our lanterns seen from several panoramas gave 2.1 m, `dark.py` assumes 2.2 m everywhere. If 1.7 m is right,
  our distances there are a fifth too long. To be measured per ride, not assumed.

## Licences
| used | licence |
|---|---|
| Iowa Environmental Mesonet (airport reports) | public domain |
| NASA POWER | CC BY 4.0 |
| Paris `eclairage-public`, OpenStreetMap | ODbL 1.0, share-alike for the data |
| numba, OpenCV | BSD 2-Clause, Apache 2.0 |
| Depth Anything 3 Mono Large, code and weights | Apache 2.0 |
| EoMT Large ADE20K (weights), Grounding DINO base and tiny, SAM 2.1 base+ | MIT, Apache 2.0, Apache 2.0 |
| MoGe 2 | not used: the weights are marked non-commercial |

## Needs
- **street:** heading, pitch and roll of panoramas as recorded, and the full-resolution file.
- **recon, ground:** metric depth or building heights would replace the camera height assumed for scale.
