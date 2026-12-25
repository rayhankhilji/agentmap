# overhead: the view from above, anywhere

**State:** `look` answers for any land on Earth: the sharpest open picture that really exists at the point, with
Sentinel-2 (10 m, newest cloud-free day) as the floor. From any height and angle: the picture laid over laser heights
(France, US and others) or outlines raised to known heights (elsewhere). Paris: 5 to 20 cm. Sharjah: 1 m, 3 December 2022.
Where a city published a textured 3D model, slanting views show its real walls (15 sources: Hong Kong, Hamburg,
Brandenburg, Lyon, Strasbourg, Nancy, Cergy, Melbourne, Sunshine Coast, 246 Japanese towns; plain: NL, CH, HK).
Catalogue in: US, France, Germany, Alps, Low Countries, Czechia, Slovakia, Slovenia, Spain, Portugal, Italy, Croatia,
Cyprus, Japan, Hong Kong, east Australia, New Zealand, Africa. Missing: Americas but the US, north-east Europe, Asia.

`docs/board/pics/overhead/strasbourg_rise.jpg`: one heading from the street, from 100 m slanting and from straight above.

## Times, first call with an empty cache, one run each (25 December 2026)
| view | time | what takes it |
|---|---|---|
| straight down | 1 to 5 s for most of the fifty places, 15 s at worst | the picture service |
| slanting, Sharjah / Strasbourg | 18 / 19 s | building survey / 13 s of model tiles |
| slanting, Paris / Tokyo Tower | 23 / 28 s | laser and its sums / map tiles |
| slanting, Hong Kong Central | 47 s (a second view near it is quicker) | 400 small reads from a slow server |
| slanting, Midtown New York | 121 s | 500 laser files; asked ground for a coarser reading |

Target 15 s. Four requests at a time to one host is the project's own rule and sets most of these.

## Agent tools
`look_from_above(place, height_m, heading, pitch, hfov, source, since, until)`, `fly(place, to, height_m, pitch, count)`,
`city_block(place, half_m, detail_m, source)`.

## Python
```python
from agentmap import overhead
overhead.look("48.860,2.341", height_m=120, heading=30)       # Above: preview, gsd_m, captured, license, others, gaps
overhead.look(place, source="fr-ign-bdortho@1950/1965")       # any entry of `others`, historic years included
overhead.look("48.860,2.341", height_m=180, pitch=-35, heading=20)   # slanting; the place is in the middle
overhead.flight("48.860,2.341", count=8)                      # once around; or to=... for a straight line
overhead.available(LatLon(...))                               # list[Source], best first, nothing fetched
overhead.city_block("48.5817,7.7508", half_m=75)              # the published 3D model as .glb, in metres
cities.block(LatLon(...), 75).parts                           # the same as arrays: xyz, faces, uv, image, in `.frame`
overhead.picture(overhead.Window(LatLon(...), width=400, height=400, step=0.2))   # rgb, layer, sources
```
- `Window` is a rectangle in metres; its axes are those of a `Frame` at its centre (turned by `heading`).
- `picture().layer` says for each pixel which source it came from (0: none), so a mosaic never hides its seams.
- Views are records of kind `views`, ids `above:<lat>_<lon>_<height>_<heading>_<pitch>_<hfov>:<source>`.
- An orthophoto is seen straight down at every point. Unless `true_ortho` is set, tall buildings lean.
- `View.extra` has `sun_azimuth`, `sun_elevation`, `off_nadir`, `azimuth` where the archive records them (Satellogic,
  Maxar): what heights from shadows need. Sharjah: `look("25.3575,55.3880", height_m=350)`, 1 m, sun 38 degrees up.
- Slanting views: `extra.evidence_path` is the same picture in classes: 255 seen from above, 128 painted (walls, and
  flat outlines of buildings whose height nobody knows), 0 sky.
- `cities.block(...).frame` is a core `Frame` whose origin height is above the ellipsoid. Heights that a publisher counts
  from the sea are lifted by EGM2008. `detail_m` picks the level of the tile tree; 100 m of Strasbourg at 0.1: 10 s.
- Flat-roofed buildings are prisms (`prisms.py`): laser roofs cut into levels, or outlines with one height. Steep roofs
  keep the laser surface. Inside a city's own model no outline is drawn, so a building never stands there twice.
- A slanting view of which over 60% would be blank wall (Times Square from 220 m at -35) is answered from straight above,
  and `gaps` says so. From 500 m at -55 it works. Roof pictures of towers are shifted where the orthophoto leans.
- `sight.Eye` says what a camera sees and how fine it needs it; model tiles, pictures and lasers are fetched by it.
- A view whose middle is blocked by something taller says so in `gaps`.
- `commercial` on every answer: false as soon as one source in the picture is NC. `city_block` adds `share_alike` and
  `conditions`. All 15 published 3D cities allow commercial use without share-alike; each wants its credit shown.
- US: 47 sources. NAIP covers the 48 states at 30 or 60 cm (public domain); 24 states, counties and cities go to 7.5 to 30 cm.
  Left out for want of a clear grant: Ohio (15 cm, 11.8 million people, worth an email), Chicago, Florida, Houston, Seattle.
- Hong Kong's terms allow copying and commercial use and do not mention derivatives: `derivatives` is unknown there.
  For supply to ask. Queensland is NC. Croatia's 2024 pictures carry the publisher's mark. Malta's open service is down.
- London is open but not readable: the Environment Agency gives 40 cm (2008) and 20 cm at night (2012) under OGL, as ECW
  files only. ECW is a closed format and we have no open decoder for it. Its picture service holds only index maps. So
  London stays at 10 m until another source is found or the agency is asked for GeoTIFF.
- "Best" weighs detail against age: eight years count as much as one doubling of the pixel size.

## Fifty places
`python -m agentmap.overhead.trial --out DIR` asks for fifty places on every continent, among them 78 degrees north, the
South Pole, an atoll, the open sea, a war zone and polar night, and writes contact sheets. All fifty answer.
Clouds in sharp satellite pictures and snowed-in or dark Sentinel-2 scenes are passed over.
`python -m agentmap.overhead.reach POP.tif` measures the share of people with open pictures of each sharpness.

## Catalogue
`src/agentmap/overhead/catalog/*.json`, types in `model.py`. An entry exists only after its terms were read at the
publisher (`terms.quote`) and a picture was seen. `python -m agentmap.overhead.check <file>` fetches every test place.

## Sources and licences (dynamic)
| source | licence |
|---|---|
| OpenAerialMap | per picture: CC BY 4.0, CC BY-SA 4.0 or CC BY-NC 4.0; entries without a licence are left out |
| Maxar / Vantor Open Data, Planet disaster data | CC BY-NC 4.0: marked `commercial: false` |
| Satellogic EarthView: 1 m, 2022, 3 million tiles of 384 m | CC BY 4.0 |
| Sentinel-2 L2A | Copernicus: free, attribution |
| Area outlines | Natural Earth, public domain |

## Wanted
- street: `look(place, height_m=...)` handing over to `overhead.look`, and `above:` ids accepted as places, so that
  rising and coming down is one call. Ready on my side.

## Not used
Google Earth, Esri, Bing, Mapbox and Maxar basemaps (view only). South Africa's national 25 cm pictures: the publisher
states no licence ("All Rights Reserved" on its site); for supply to ask.
