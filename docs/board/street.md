# street: Street View for agents

**State:** the loop runs live in Paris: go, look, move, collect. Sharjah answers honestly that Panoramax has nothing
within 2 km. Samples: `docs/board/street/`.

## Agent tools
- `look(place, heading, pitch, hfov, toward, move_m, since, until)`: one picture, where it was taken, `ways` on,
  `other_dates` from the same spot, `gaps` where imagery ends. The returned `id` is the whole position.
- `collect(place, what="sides"|"all"|"facade", to, street, length_m, every_m, heading, reach_m, limit, since, until)`:
  hundreds of views as files with contact sheets.
- `street_coverage(place, radius_m, since, until)`: what exists, before promising anything.

## Python
```python
from agentmap import street
p = LatLon(lat=48.860, lon=2.341)
street.look("48.860,2.341", heading=90, hfov=60)          # Look
street.walk(p, street="Rue de l'Arbre Sec", length_m=250, every_m=5, look=("left", "right"))   # Walk
street.walk(p, to=LatLon(...))                            # shortest way over places where pictures exist
street.angles(p, toward=None, reach_m=60, limit=40, rectified=3)     # Angles: one facade from everywhere
street.coverage(p, radius_m=250)                          # Coverage
street.index(p, radius_m)                                 # list[Found]: every listed picture, nothing downloaded
street.fetch(views, width=None)                           # untouched source pictures (whole panoramas), for recon
```
- `Walk` and `Angles` hold `views: list[View]`, `gaps`, `licenses` (counts), `preview` (contact sheets). Views are also
  stored as record kind `views`; files are in `files/street/<look | walk_... | facade_...>/`.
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
| KartaView, Mapillary (needs a free token), Amsterdam | being checked | being built |
| Outlines and street names: OpenFreeMap tiles of OpenStreetMap | ODbL; only steer selection | live |

## Wanted
- ground: a light call for outlines with heights and road names (no laser data), to replace my OpenFreeMap reader.
