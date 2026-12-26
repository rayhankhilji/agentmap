# overhead: the view from above, anywhere

**State:** `look` answers for any land on Earth: the sharpest open picture that really exists at the point, with
Sentinel-2 (10 m, newest cloud-free day) as the floor. From any height and angle: the picture laid over laser heights
(France, US and others) or outlines raised to known heights (elsewhere). Paris: 5 to 20 cm. Sharjah: 1 m, 3 December 2022.
Where a city published a textured 3D model, slanting views show its real walls (15 sources: Hong Kong, Hamburg,
Brandenburg, Lyon, Strasbourg, Nancy, Cergy, Melbourne, Sunshine Coast, 246 Japanese towns; plain: NL, CH, HK).
Catalogue in: US, France, Germany, Alps, Low Countries, Czechia, Slovakia, Slovenia, Spain, Portugal, Italy, Croatia,
Cyprus, Japan, Hong Kong, east Australia, New Zealand, Africa. Missing: Americas but the US, north-east Europe, Asia.

`docs/board/pics/overhead/strasbourg_rise.jpg`: one heading from the street, from 100 m slanting and from straight above.

## Times and memory, first call with an empty cache, one run each (26 December 2026)
| view | time | peak memory | what takes it |
|---|---|---|---|
| straight down | 1 to 10 s | 0.4 GB | the picture service; satellite pictures are put in place |
| slanting, New York 500 m / Chicago; Philadelphia backed away; refused at 220 m | 13 / 13 s; 20 s (outlines on disk); 5 s | 1.4 GB | recorded heights, no laser: roof shapes and trees are lost |
| slanting, Sharjah / Strasbourg / Hamburg | 13 / 18 / 16 s | 1.4 / 1.3 / 1.3 GB | quick survey / model tiles / model tiles out of one zip |
| slanting, Paris / Tokyo Tower | 24 / 26 s | 1.2 / 1.3 GB | laser and its sums / map tiles of the distance |
| slanting, Hong Kong Central | 37 s | 1.3 GB | 8 s for the publisher's list, then some 200 reads of half a second |
| slanting, Toronto, by laser | 78 s | 1.65 GB | over the limit; only when the forecast of heights is late, else 1.2 GB |

Target 15 s and 1.5 GB, four requests at a time to one host. Miami took 72 s: it waited for a pause Overture's index server asked for;
since then the forecast waits 8 s at most and ground's survey 5 s (not measured again).
Textures are decoded only as fine as the camera needs, and a Japanese town published at two levels is loaded once.

## Agent tools
`look_from_above(place, height_m, heading, pitch, size_m, views, to, source, since, until)`: one picture, or with `views` or
`to` a flight around the place or along a line. `city_block(place, half_m, detail_m, source)`. 467 tokens together.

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
- `forecast.py` counts the walls of a slanting view from Overture's outlines before anything else is fetched (New York 68%
  forecast, 70% rendered; Sharjah 15%, 14%). Over 65% the answer is the picture from straight above, and `gaps` names an
  angle that works. A flight raises instead. Roof pictures of towers are shifted where the orthophoto leans.
- Where buildings average over 25 m and 60% of the built ground has a recorded height, outlines replace the laser.
- `sight.Eye` says what a camera sees and how fine it needs it; model tiles, pictures and lasers are fetched by it.
- A view whose middle is blocked by something taller says so in `gaps`.
- `commercial` on every answer: false as soon as one source in the picture is NC. `city_block` adds `share_alike` and
  `conditions`. All 15 published 3D cities allow commercial use without share-alike; each wants its credit shown.
- US: 47 sources. NAIP covers the 48 states at 30 or 60 cm (public domain); 24 states, counties and cities go to 7.5 to 30 cm.
  Left out for want of a clear grant: Ohio (15 cm, 11.8 million people, worth an email), Chicago, Florida, Houston, Seattle.
- Hong Kong's terms allow copying and commercial use and do not mention derivatives: `derivatives` is unknown there.
  For supply to ask. Queensland is NC. Croatia's 2024 pictures carry the publisher's mark. Malta's open service is down.
- "Best" weighs detail against age: eight years count as much as one doubling of the pixel size.

## Large places without a sharp picture (26 December 2026)
| place | today | looked at |
|---|---|---|
| Toronto | 8 cm, 2025 | added: the city's tile service, OGL Toronto, with ten older years |
| Buenos Aires | 49 cm, 2017; 1 m, 2022 | added 2017: city tiles, CC BY 2.5 AR, street names printed in. 2021 is on the server, but not in the open record |
| São Paulo | 10 m | prepared, off (`catalog/waiting.json`): 10 cm of 2020, but the record says "semRestricoes" and "intellectualPropertyRights". A person has to read "Licença para uso de dados do GeoSampa" (said to be CC BY-SA 4.0) |
| Poland, 34 M | 10 m | prepared, off: free "do dowolnego wykorzystania" according to a search engine; the site refuses programs (403), the map server takes no connection from here |
| Germany: NRW without Ruhr and Cologne | 10 m | prepared, off: licence "Zero"; none of the state's servers takes a connection from here. Same silence: Hamburg, Bremen, Schleswig-Holstein, Saxony-Anhalt |
| Romania | 10 m | the state's 50 cm service names no licence; its records could not be opened from here |
| Bogotá | 10 m | 2017 is served at 30 cm tiles. OpenStreetMap's list says CC BY 4.0; the publisher's page is gone (404) and the portal is down (500). 1998 and 2009 are said to be NC |
| Johannesburg | 10 m | city pictures are marked copyright; the state's 25 cm (NGI) has no licence in the maker's words, only hearsay of CC BY |
| Britain, London | 10 m | Environment Agency, OGL, parts of England only: as ECW, which we cannot read, and no picture service. London 40 cm (2008), 20 cm at night (2012). Ask for GeoTIFF |
| Istanbul, Jakarta, Bandung, Ho Chi Minh City, Kuala Lumpur | 10 m | one or two searches, the last two in one shared search: nothing open found |
| Manila, Dhaka, Dar es Salaam, Lagos, Luanda | 8 cm to 1 m at the centre | single OpenAerialMap or Satellogic pictures, not the whole city; nothing open from the state found. Dhaka and Dar es Salaam NC |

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
| OpenAerialMap | per picture: CC BY 4.0, CC BY-SA 4.0 or CC BY-NC 4.0; see "Whose picture" |
| Maxar / Vantor Open Data, Planet disaster data | CC BY-NC 4.0: marked `commercial: false` |
| Satellogic EarthView: 1 m, 2022, 3 million tiles of 384 m | CC BY 4.0 |
| Sentinel-2 L2A | Copernicus: free, attribution |
| Area outlines | Natural Earth, public domain |

## Whose picture
An uploader's licence is worth something only if the uploader made the picture. From OpenAerialMap a drone counts at drone
resolution (to 30 cm), an aircraft or satellite only under the name of an agency or its operator, at a resolution that it
flies (`dynamic.credible`). Of 21,503 usable records 1,353 fall out, 901 of them "satellite"; so did a private 15 cm Rome.

## Where a picture lies
Measured against building outlines, survey photographs are within 0.4 m (Madrid, Berlin, Auckland, Paris). Satellogic is
3 to 23 m off: Sharjah 4 m west and 14 m north, Buenos Aires 20 m north, Riyadh 10 m west, Santiago 9 m north. In Sharjah
the picture is wrong, not the map: Sentinel-2 says the same. `register.py` measures satellite and OpenAerialMap pictures on
the spot against outlines and Sentinel-2, takes the shift out and gives `position_error_m` (3: both agree, 5: outlines
alone, 8: Sentinel-2 alone). Where neither tells, `gaps` says so. Roofs of tall buildings still lean by the camera's angle.

## Wanted
- street: `look(place, height_m=...)` handing over to `overhead.look`, and `above:` ids accepted as places, so that
  rising and coming down is one call. Ready on my side.

## Not used
Google Earth, Esri, Bing, Mapbox and Maxar basemaps (view only). South Africa's national 25 cm pictures: the publisher
states no licence ("All Rights Reserved" on its site); for supply to ask.
