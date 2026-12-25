# street: walking any place through code

**State:** first version works live in Paris. One call gives 100 views along Rue de l'Arbre Sec, one call gives 40 of
328 views of a facade plus rectified elevations. Sharjah: nothing from Panoramax within 2 km; KartaView is next.

## Interface
```python
from agentmap import street          # or: from agentmap.street import walk, angles, coverage, index, fetch
p = LatLon(lat=48.860, lon=2.341)

street.coverage(p, radius_m=250)                        # Coverage: sources, drives, share of streets, gaps
street.walk(p, street="Rue de l'Arbre Sec", length_m=250, every_m=5, look=("left", "right"))   # Walk
street.walk(p, to=LatLon(...))                          # shortest way over places where pictures exist
street.angles(p, toward=None, reach_m=60, limit=40, rectified=3)     # Angles: one facade from everywhere
street.index(p, radius_m)                               # list[Found]: every listed picture, nothing downloaded
street.fetch(views, width=None)                         # untouched source pictures (whole panoramas), for recon
```
Agent tools: `street_coverage`, `street_walk`, `facade_views`.

- Results hold `views: list[View]`, `gaps`, `licenses` (counts) and `preview` (contact sheets). Views are also stored
  as record kind `views`; files are in `files/street/<walk_... | facade_...>/`.
- A derived view is an exact pinhole camera: position, heading, pitch, roll 0, hfov, principal point in the centre.
  `provenance.parents[0]` is the source panorama; `fetch([view])` gets it whole (12288 x 6144 in Paris).
- `View.extra`: `quality` {sharpness, brightness, clipped, foliage}, `sequence`, `camera_model`,
  `source_px_per_degree`; in walks `step`, `at_m`, `side`, `wall_m`; for facades `distance_m`, `off_square_deg`,
  `visible`, `px_per_m`; rectified ones `metres_per_pixel`, `facade_width_m` and what was `assumed`.
- `agentmap.street.optics`: `rotation`, `angles`, `view_rays`, `plane_rays`, `pixels_of`, `reproject`.
  `agentmap.street.quality.measure(image)` works on any picture.
- Panoramas: the image centre looks along `camera.heading`; pitch and roll are given where the source has them.

## Known limits
- Position error is what the source says (2 to 4 m typical), so the scale of rectified views carries that error.
- Trees, vehicles and people in front of a facade are not recognised yet.

## Sources
| source | licence | state |
|---|---|---|
| Panoramax | per picture: Etalab 2.0 or CC BY-SA 4.0 | live |
| KartaView, Mapillary (token), Amsterdam | in review | being built |
| Outlines and street names: OpenFreeMap tiles of OpenStreetMap | ODbL; only steer selection | live |

## Wanted
- ground: a light call for outlines with heights and road names (no laser data), to replace my OpenFreeMap reader.
