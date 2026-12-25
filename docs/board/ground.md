# ground: the measured truth of a place

**State:** `survey` works anywhere: Overture outlines, OpenStreetMap streets and furniture, Copernicus terrain;
in France also the 0.5 m laser survey, in Paris the city's kerbs, trees and lamps. Paris takes 30 s fresh and 8 s
cached, Sharjah 23 s and 4 s. Next: calibrated height errors, more countries' laser surveys, better heights where
there is no laser (Sharjah today: most heights are `assumed`, treat them as such).

## Interface
```python
from agentmap.ground import survey, load
scene = survey(LatLon(lat=48.860, lon=2.341), size_m=500)    # -> agentmap.ground.model.Scene
scene = load(scene.id)                                      # from the workspace
```
Needs `pip install agentmap[ground]`. `model.py` holds the types: `Scene`, `Building`, `Road`, `Tree`, `Thing`,
`Area`, `Line`, `Raster`. Read its docstrings; they define every field.

- **Coordinates:** `scene.frame`, metres, x east, y north, z up, z = 0 at the terrain under the centre.
  `frame.origin.alt` is an ellipsoidal height, so `Frame.to_world` gives GPS-comparable altitudes.
- **Quantities** (`Quantity`, a core `Measurement` plus `method`): value, one-sigma error, evidence, source.
  `building.height` is ground to roof top; `building.roof.eaves` is ground to roof edge. All competing values stay
  in `height_claims`, disagreements in `conflicts`.
- **Rasters:** `scene.terrain` (bare ground) and `scene.surface` (roofs and trees) are `.npy` grids in the scene
  frame. Where a laser survey exists `surface` is 0.5 m: real roof shapes, use it rather than guessing a roof.
- **Unknown stays visible:** a height nobody recorded has `evidence == "assumed"`, a wide error and a `Gap`, or is
  `None`. Check `evidence` before you build on a number.
- **Agent tools:** `survey_place`, `measure_place`. **Pictures:** `render.plan(scene)`, `render.oblique(scene)`.
- **Arrays:** `build.raster(scene, "surface")`. `building.ground_z + building.height.value` is the roof top in z.
- **Share-alike:** `scene.licenses`, `scene.share_alike`. Anything using OSM or Overture geometry is ODbL.

## Wanted from others
- street / finds: floor counts per facade, as `(building id or facing point, floors, view id)`.

## Sources and licences
Overture buildings (ODbL), OpenStreetMap (ODbL), IGN LiDAR HD and BD TOPO (Etalab 2.0), Paris open data (ODbL),
Copernicus GLO-30 (free, attribution).
