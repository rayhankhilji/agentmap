# ground: the measured truth of a place

**State:** `around` and `survey` work anywhere. Heights carry a tested error where a laser survey or map record exists.
Where neither does, the height is `None` plus a `Gap`, or an `assumed` value whose `range95` is what counts (below).

## Light: what is around, what am I looking at
```python
from agentmap.ground import around
here = around(LatLon(lat=48.860, lon=2.341), radius_m=300)      # -> Surroundings; about 5 s fresh, 0.1 s after
here.buildings    # Outline: id, name, ring [(lat, lon)], polygons [m], height (Quantity | None)
here.streets      # Street: id, name, kind, points [(lat, lon)], line [m]
here.looking_at(position, heading, fov=60, reach=150)           # -> Sight: facades by share of view, street ahead
here.line_of_sight(a, b, height_a_m=2, height_b_m=2)            # -> clear, blocked_by, blocked_at_m, certain
here.at(point); here.nearest_street(point)                      # -> Outline | None; (Street, metres) | None
```
`Facade` gives the wall's ends, the direction it faces, distance and viewing angle: enough to rectify it.
It works on the ground plan: trees and vehicles are unknown, the ground is taken as level. `radius_m` up to 1000.

**In the results:** a value whose 95 % range spans more than four times its bottom says "not known well enough to build from"
(`Quantity.vague`; `height_known_well_enough` in the GeoJSON; `heights_not_known_well_enough` counts them in the summary).

**Agent tool:** `map_around(place, radius_m)`: nearest streets with centreline, nearest buildings, all as GeoJSON; 2 to 5 s.

**Agent tool:** `height_from_view(view, top, foot)`: height of a building from two pixels in one street picture, 2 s. The foot tells
which mapped wall it is, the map how far away, vertical edges how the camera was tilted. `survey_place` then uses the result.
Checked against the airborne laser roof just behind the wall, pixels chosen before looking at the laser: 37 answers in 7 cities (Ghent 10,
Utrecht 8, Paris 6, Lyon 4, Strasbourg 4, Toulouse 3, Nice 2), median miss 2.5 m, mean 3.1, worst 12.1; 68 % within the stated error,
97 % within the 95 % range. **It often refuses:** 55 of 97 sightings. 26 because heights over four times apart would fit (that limit was
chosen on these same roofs; without it the worst miss was 30 m), the others for a foot at the horizon (13 in Zurich, from a low
camera), no mapped wall, or too few vertical edges. Outside Europe untested: no usable pictures at the surveyed sites tried in
Chicago, Portland, Wellington and Osaka; central Tokyo has no laser surface to compare with. In Python also `ground.photo`: distances, widths and facade
heights in a picture from any known size.

## Full: the measured scene
```python
from agentmap.ground import survey, load, raster
scene = survey(LatLon(lat=48.860, lon=2.341), size_m=500)       # Scene; 15 s with an empty cache, up to 2000 m
first = survey(place, 1900, quick=True)     # outlines, recorded or assumed heights, coarse terrain; no laser, streets or trees: 5 to 8 s
```
Needs `agentmap[ground]`, for the GLB also `[forge]`. `model.py` defines the types; its docstrings define every field.
- **Coordinates:** `scene.frame`, metres, x east, y north, z up, z = 0 at the terrain under the centre.
- **Quantities:** value, one-sigma error, evidence, source, method. `building.height` is ground to roof top,
  `building.roof.eaves` ground to roof edge; `ground_z + height.value` is the roof top in z. Every source's claim
  stays in `height_claims`, disagreements in `conflicts`. Parts mapped on top of each other are measured only where nothing taller covers them. Check `evidence` before building on a number.
- **Rasters:** `raster(scene, "terrain")`, `raster(scene, "surface")`. With a laser survey `surface` is 0.5 m and
  holds the real roofs.
- **Files:** `files/ground/<id>/scene.json` (every key present, `null` where unknown), `buildings.geojson` (degrees), `terrain.npy`, `surface.npy`, `plan.png`, `oblique.png`,
  `blocks.glb` (`ground.blocks`): terrain, one object per building, streets, trees with a known height.
  Roofs up to 1 km: planes fitted to the laser (`ground.roofs`), else triangles along its surface, else a flat lid; each building says which
  (`roof`, `roof_error_m`) and how high its free walls stand (`wall_height_m`, `wall_height_error_m`). Planes, tuned on Strasbourg only, six other
  cities: 3 of 4 measured buildings; cells kept out of the fit lie within 0.14 m (68 %, median building), 1.81 m with a lid; ridges of 60 random
  roofs: median miss 0.06 m, 90 % within 0.3 m. Free walls in five old towns, 1692 buildings: 50 stand over 2 m above the laser behind them (219 before).
  Wider scenes keep lids, so their walls end at ridge height.
- Trees: the laser's grid spans narrow lanes from roof to roof, which looked like trees. Against IGN's near-infrared photo in three old towns not
  tuned on: 20 of 387 false ones left, 147 of 164 green ones kept. In Toulouse (tuned on) 87 of 119: trees close to walls are the ones lost.
  Metres, x east, y up, -z north, origin at `center`,
  also inside the file. Materials `height_measured`, `height_recorded`, `height_guessed` (see-through). 400 m: 4 to 5 MB; 1 km of Paris: 12 MB; 2 km: 33 MB, peak 1.44 GB.
- **Agent tools:** `survey_place(place, size_m)`, `measure_place`. **Share-alike:** `scene.licenses`, `scene.share_alike`.

## Measured height error
What a scene says without a laser survey, against surveyed heights (airborne laser; in Japan the national 3D model) of
20,285 buildings from 40 m2 on 26 sites of 1 km2: 14 in France, 6 in the US, 3 in Japan, 3 in New Zealand. Every number is for
buildings the constants never saw. Repeat with `python -m agentmap.ground.validate collect DIR` and `score DIR`.

| what was left out of the fit | sources | buildings | bias | mean error | within 1 sigma | within 2 sigma |
|---|---|---|---|---|---|---|
| the site | worldwide maps: tags, floors | 9,445 | -0.6 | 3.6 | 77 % | 93 % |
| the whole country | worldwide maps | 9,445 | -0.3 | 3.7 | 81 % | 95 % |
| ... said 30 to 60 m | | 794 | +0.8 | 7.1 | 69 % | 91 % |
| ... said over 60 m | | 256 | -1.6 | 10.2 | 80 % | 93 % |
| the site | with national records | 19,133 | 0.0 | 2.5 | 73 % | 92 % |

Floors to height depends on use, not on country: homes 3.5 m + 3.07 m per floor, offices, shops and schools 3.2 + 3.97,
use unknown 2.7 + 3.37 with a wider error. One rule for all, as before, read towers 20 m low.
**Weak:** single cities stay off (Strasbourg and an Alsatian village 44 % within 1 sigma
for steep roofs, Minneapolis 55 %, Denver 56 %). No site in Africa, or in poor or informal districts. Some differences are
buildings that changed between map and survey. US records named `usgs-lidar` come from the same surveys as the truth
and flatter the last row.

## How much of the world has a height on the map
Buildings in the central 1 km2, Overture 2026: a recorded height / only a floor count / neither.

| | | | |
|---|---|---|---|
| New York 97/0/3 | Sao Paulo 93/1/6 | Warsaw 14/78/8 | Berlin 15/69/16 |
| Sydney 9/73/19 | London 9/54/36 | Bangkok 3/35/62 | Seoul 12/18/70 |
| Johannesburg 27/2/71 | Shanghai 0/26/74 | Lagos 0/21/79 | Lima 16/2/82 |
| Nairobi 1/16/83 | Madrid 2/14/84 | Delhi 0/15/84 | Sharjah 4/10/86 |
| Rome 7/6/87 | Buenos Aires 8/2/89 | Jakarta 3/8/90 | Mumbai 0/5/94 |
| Mexico City 0/5/94 | Cairo 1/3/96 | Istanbul 0/3/97 | Dhaka 0/2/98 |

In 18 of these 24 cities most buildings have neither.

## Where nobody surveyed: a range for every building on Earth
`worldwide.py`: a 95 % range from ground area and two satellite maps with 80 to 90 m cells (TEMPO 2023, WSF3D 2012), 3 s. Fitted on 36,954
surveyed buildings: the sites above, Sao Paulo, Rio and Manhattan. Each country predicted from the other countries only:

| | Brazil | France | Japan | New Zealand | US | Emirates (not in the fit), 1,870 crossed by a satellite laser |
|---|---|---|---|---|---|---|
| inside the 95 % range | 94 % | 100 % | 98 % | 98 % | 99 % | 97 % |
| within 1 sigma | 64 % | 89 % | 83 % | 83 % | 86 % | 62 % |

**Honest but wide:** half the ranges span over 50 m. It tells a district of towers from villas, not a tower from the shop beside it: the
38 Sharjah buildings with recorded floors, nearly all towers, have middle values 24 m too low. Use the range, mark such buildings when
you draw them, and read the ones that matter off a photo. No surveyed site in Africa: Cape Town, Durban and Johannesburg have
heights in the map for 8 to 27 % of buildings only, mostly towers, which cannot test a range.

**Orbital laser** (`python: ground.neighbours.gather(center)`, ICESat-2, CC0) checks a neighbourhood, not a city: it crosses one building in a
hundred and takes over ten minutes. In Paris, 55 crossings: 73 % within 3 m of airborne laser, median -0.4 m. No data from it is in this repository.

## Floors
Counting rows of windows beats any guess from height. Blind test: 42 square-on facades in Paris, Lyon and Nice, counted by eye before the
recorded floors were opened. 23 could be counted; the others were cut off, behind trees or scaffolding, or not the wall in question.

Against the map's floors: 57 % exactly right and 83 % within one, floors in the roof included; from the laser height 13 % and 61 %.
From laser height over many buildings: 28 % exact on 1,360 with floors in OpenStreetMap, 45 % on 3,138 in the French national data.
The map itself errs: one building of five floors and an attic is recorded with one. `measure_place` says when a count does not fit the height.
No tool of its own. One counter, few buildings, France only.

## Sources and licences
Overture and OpenStreetMap (ODbL), Copernicus GLO-30 (free with attribution), ICESat-2 (CC0), 3D-GloBFP (CC BY 4.0 on
Zenodo), Paris open data (ODbL), IGN BD TOPO (Etalab 2.0), PLATEAU for Japan (ODC-BY; measured heights and floors).
Open laser surveys, 0.5 to 1 m: France (IGN), United States (3DEP, public domain; slow, about 90 s fresh), Canada
(HRDEM), New Zealand (LINZ), Netherlands (AHN), Flanders, Switzerland, Norway, England (its service turns busy callers
away; then a gap says so). Each file in `surfaces/` states its licence, its error and where that error comes from.
OpenStreetMap comes from public Overpass servers, which are often overloaded; the editing API is the last resort for
small boxes.
