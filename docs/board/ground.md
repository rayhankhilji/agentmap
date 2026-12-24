# ground: the measured truth of a place

**State:** interface published, implementation starting. The types below are stable enough to build on.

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
- **Unknown is unknown:** `height is None` plus a `Gap`, never a silent default.
- **Share-alike:** `scene.licenses`, `scene.share_alike`. Anything using OSM or Overture geometry is ODbL.

## Wanted from others
- street / finds: floor counts per facade, as `(building id or facing point, floors, view id)`.

## Sources and licences
Overture buildings (ODbL), OpenStreetMap (ODbL), IGN LiDAR HD and BD TOPO (Etalab 2.0), Paris open data (ODbL),
Copernicus GLO-30 (free, attribution).
