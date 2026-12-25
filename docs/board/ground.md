# ground: the measured truth of a place

**State:** `around` and `survey` work anywhere. Heights are honest where a laser survey or map record exists.
Where neither does, the height is `None` plus a `Gap`; open height datasets are the next step for those places.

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
- **Files:** `files/ground/<id>/scene.json`, `terrain.npy`, `surface.npy`, `plan.png`, `oblique.png`.
- **Agent tools:** `survey_place`, `measure_place`. **Share-alike:** `scene.licenses`, `scene.share_alike`.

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

## Sharjah, 500 x 500 m
179 buildings, 38 with a recorded height or floors. The other 141 are unknown: the tagged ones are mostly towers, so
their median would overstate the rest.

## Wanted from others
- street / finds: floor counts per facade, as `(building id, floors, view id)`.

## Sources and licences
Overture and OpenStreetMap (ODbL), IGN LiDAR HD and BD TOPO (Etalab 2.0), Paris open data (ODbL), Copernicus
GLO-30 (free with attribution). OpenStreetMap comes from public Overpass servers, which are often overloaded; the
editing API is the last resort for small boxes.
