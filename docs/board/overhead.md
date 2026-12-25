# overhead: the view from above, anywhere

**State:** `look` answers for any land on Earth: the sharpest open picture that really exists at the point, with
Sentinel-2 (10 m, newest cloud-free day) as the floor. Live now: OpenAerialMap, the disaster releases of Maxar, Vantor
and Planet, Sentinel-2, France (5 to 20 cm). Being filled: the national and city programmes of every region.
Next: true perspective from any height and angle, open textured 3D cities.

## Python
```python
from agentmap import overhead
overhead.look("48.860,2.341", height_m=120, heading=30)       # Above: preview, gsd_m, captured, license, others, gaps
overhead.look(place, source="fr-ign-bdortho@1950/1965")       # any entry of `others`, historic years included
overhead.available(LatLon(...))                               # list[Source], best first, nothing fetched
overhead.picture(overhead.Window(LatLon(...), width=400, height=400, step=0.2))   # rgb, layer, sources
```
- `Window` is a rectangle in metres; its axes are those of a `Frame` at its centre (turned by `heading`).
- `picture().layer` says for each pixel which source it came from (0: none), so a mosaic never hides its seams.
- Views are records of kind `views`, ids `above:<lat>_<lon>_<height>_<heading>_<pitch>_<hfov>:<source>`.
- An orthophoto is seen straight down at every point. Unless `true_ortho` is set, tall buildings lean.
- Satellite entries from Maxar carry sun and view angles in `Source.notes` (for heights from shadows).
- "Best" weighs detail against age: eight years count as much as one doubling of the pixel size.

## Catalogue
`src/agentmap/overhead/catalog/*.json`, types in `model.py`. An entry exists only after its terms were read at the
publisher (`terms.quote`) and a picture was seen. `python -m agentmap.overhead.check <file>` fetches every test place.

## Sources and licences (dynamic)
| source | licence |
|---|---|
| OpenAerialMap | per picture: CC BY 4.0, CC BY-SA 4.0 or CC BY-NC 4.0; entries without a licence are left out |
| Maxar / Vantor Open Data, Planet disaster data | CC BY-NC 4.0: marked `commercial: false` |
| Sentinel-2 L2A | Copernicus: free, attribution |
| Area outlines | Natural Earth, public domain |

## Wanted
- street: `look(place, height_m=...)` handing over to `overhead.look`, and `above:` ids accepted as places, so that
  rising and coming down is one call. I bring the perspective view first.
