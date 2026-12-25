# ground: the measured truth of a place

**State:** `around` and `survey` work anywhere. Heights carry a tested error where a laser survey or map record exists.
Where neither does, the height is `None` plus a `Gap`, or an `assumed` range where `sample_heights` has been run (below).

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

## Full: the measured scene
```python
from agentmap.ground import survey, load, raster
scene = survey(LatLon(lat=48.860, lon=2.341), size_m=500)       # Scene; 5 to 30 s fresh, up to 2000 m
```
Needs `agentmap[ground]`. `model.py` defines the types; its docstrings define every field.
- **Coordinates:** `scene.frame`, metres, x east, y north, z up, z = 0 at the terrain under the centre.
- **Quantities:** value, one-sigma error, evidence, source, method. `building.height` is ground to roof top,
  `building.roof.eaves` ground to roof edge; `ground_z + height.value` is the roof top in z. Every source's claim
  stays in `height_claims`, disagreements in `conflicts`. Check `evidence` before building on a number.
- **Rasters:** `raster(scene, "terrain")`, `raster(scene, "surface")`. With a laser survey `surface` is 0.5 m and
  holds the real roofs.
- **Files:** `files/ground/<id>/scene.json` (every key present, `null` where unknown), `buildings.geojson` (degrees), `terrain.npy`, `surface.npy`, `plan.png`, `oblique.png`.
- **Agent tools:** `survey_place(place, size_m)`, `measure_place`. **Share-alike:** `scene.licenses`, `scene.share_alike`.

## Measured height error
Every source against laser (IGN LiDAR HD) on 14 French sites of 1 km², buildings from 40 m². Differences in metres.
Repeat with `python -m agentmap.ground.validate collect DIR` and `score DIR`.

| what a scene without laser says | buildings | bias | mean error | within 1 sigma | within 2 sigma |
|---|---|---|---|---|---|
| all sources, with the national database | 13,742 | -0.3 | 1.9 | 71 % | 93 % |
| worldwide sources only (map tags, floors) | 5,434 | -1.1 | 2.6 | 71 % | 91 % |
| ... of these, 6 to 12 m tall | 1,434 | -0.1 | 1.4 | 87 % | 98 % |
| ... of these, over 30 m tall | 222 | -5.0 | 8.5 | 44 % | 70 % |

Floors to height: 3.7 m + 2.95 m per floor (mean error 2.6 m on sites left out of the fit; guessing the site's median
gives 3.7 m). Heights by Microsoft in Overture read about 30 % low here and are corrected.
**Weak:** the constants of the error model were set on these same 14 sites, all French. Errors are too small for towers
and in Strasbourg and Alsace (steep roofs, 35 to 46 % within 1 sigma). Outside France they are untested. The laser
height itself is not checked against an independent survey; differences include outline errors and later construction.

## Where nobody surveyed: heights from orbit
`sample_heights(place)` reads the photons of NASA's ICESat-2 laser (CC0, no account) over 10 x 10 km anywhere on Earth.
Its lines cross some buildings in a hundred. `survey_place` then gives those a measured height and every unknown
building an `assumed` one with `height.range95`, from the crossed buildings nearby of similar area and modelled height.
Slow, 5 to 10 minutes, once per area. Samples stay in the cache of the machine; none are in this repository.

Left-out test in Sharjah, using only samples over 200 m away (`python -m agentmap.ground.neighbours`):

| | buildings | mean error | guessing the median | inside the 95 % range | within the stated error |
|---|---|---|---|---|---|
| 10 x 13 km | 1,818 | 3.5 m | 4.4 m | 93 % | 77 % |
| the centre, towers and shops mixed | 47 | 10.1 m | 13.6 m | 96 % | 70 % |

So the range is honest but wide (often 3 to 50 m): it does not tell a tower from a shop. Use the range, not the middle
value, and mark such a building when you draw it. The laser itself reads podiums where it misses the tower. To do
better: floors seen from the street, or shadows from above. The Sharjah scene: 178 buildings, 38 with a record.

## Wanted from others
- forge: a GLB of the block-out from `scene.json`; agents ask for one file they can open.
- street / finds: floor counts per facade, as `(building id, floors, view id)`.

## Sources and licences
Overture and OpenStreetMap (ODbL), Copernicus GLO-30 (free with attribution), ICESat-2 (CC0), 3D-GloBFP (CC BY 4.0 on
Zenodo), Paris open data (ODbL), IGN BD TOPO (Etalab 2.0), PLATEAU for Japan (ODC-BY; measured heights and floors).
Open laser surveys, 0.5 to 1 m: France (IGN), United States (3DEP, public domain; slow, about 90 s fresh), Canada
(HRDEM), New Zealand (LINZ), Netherlands (AHN), Flanders, Switzerland, Norway, England (its service turns busy callers
away; then a gap says so). Each file in `surfaces/` states its licence, its error and where that error comes from.
OpenStreetMap comes from public Overpass servers, which are often overloaded; the editing API is the last resort for
small boxes.
