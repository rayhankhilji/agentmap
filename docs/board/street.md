# street: Street View for agents

**State:** the loop runs live in Paris: go, look, move, collect. At 25.3575,55.3880 in Sharjah there are 33 KartaView
dashcam pictures within 340 m (November 2022, one pass along one road) and no Panoramax. They carry no recorded
direction; it is measured from consecutive photos (`motion.py`), so `look`, walks and facades can use them.
Mapillary is written to its documentation and **has never been run against the real service**: it needs a token of
our own in `MAPILLARY_TOKEN`. Without one the answers say it was not asked. Samples: `docs/board/street/`.

## Agent tools
- `look(place, heading, pitch, hfov, toward, move_m, since, until)`: one picture, where it was taken, `ways` on,
  `other_dates` from the same spot, `gaps` where imagery ends. The picture faces the `heading` asked for, also after
  a move; `moved_heading` says where the street led. `target_visible` tells whether a building hides `toward`. The returned `id` is the whole position.
- `collect(place, what="sides"|"all"|"facade"|"building"|"nearby", to, street, length_m, every_m, heading, reach_m, limit, since, until)`:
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
street.around(p, reach_m=60, limit=80)                   # Views: every side of one building, gaps for the others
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
- Headings measured from a drive (`extra["heading_from"]`, `heading_error_deg`) were checked by eye on the one Sharjah
  drive only, where 6 pairs agree on 9 degrees right of travel. They need opencv (`street` extra).
- Position error is what the source says (2 to 4 m typical), so the scale of rectified views carries that error.
- Facade views that disagree with the others are marked `clear: false` and come last (a tree or a bus, usually). It is
  a comparison, not recognition.
- With the `finds` extra a small image model says how much of a facade view is wall, vehicle or tree
  (`extra["shows"]`, in eighths of the picture) and the order follows it. Checked by eye on two sides of one church.
- `building` takes the longest wall per direction from the mapped outline; recesses and annexes are left out.
- Metres per pixel of a rectified view hold on the wall plane only: a gable set back behind it is larger than it reads.

## Sources
| source | licence | state |
|---|---|---|
| Panoramax | per picture: Etalab 2.0 or CC BY-SA 4.0 | live |
| KartaView | CC BY-SA 4.0 | live; asked when the faster sources list fewer than 200 pictures |
| Amsterdam | see `sources/amsterdam.py` | live; asked under the same condition, about 25 s |
| Mapillary | CC BY-SA 4.0 | written, never run live: no token |
| Outlines and street names: OpenFreeMap tiles of OpenStreetMap | ODbL; only steer selection | live |

What else is open worldwide, with endpoints and what was ruled out: `docs/board/street-sources.md`.

## Wanted
- ground: a light call for outlines with heights and road names (no laser data), to replace my OpenFreeMap reader.
