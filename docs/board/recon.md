# recon

Pictures of a real place become cameras, points, walls and textures at true scale.

## State (25 December 2026): paused at the lead's request
Works from Python on rue de Rivoli near the Louvre: 76 Panoramax spheres, 76 placed. No agent tool yet. Plain CPU
(4 cores, about 3 minutes for features, matching and solve); **nothing has been tested on a graphics card**.

| measured there | value |
|---|---|
| Reprojection error | 0.41 px at 4096 px width (0.63 mrad), 51,676 points |
| Solved against recorded positions | median 8 cm, max 21 cm (the recordings also steer the solve) |
| Street width, wall to wall | 22.12 m; IGN laser scan 21.92 m: 0.9 % too wide |
| Ground height, two sides | 5 cm and 4 cm above the laser scan |

The scan was never an input. It hits those walls with only 37 and 21 points, so the width check is itself good to
about 10 cm. Before levelling by the walls the width was 21.99 against 21.84 m and the ground 13 cm high and 8 cm low.
Not yet compared with known building dimensions, nor with proof's Strasbourg scan.

`recon/facade.jpg`: 12 m of a facade at 1 cm per pixel (shown reduced), real pixels only.
Source: Immergis pour la Ville de Paris, via Panoramax, Etalab 2.0. Made just before the levelling step was added.
Weak in it: black patches above balconies (no view reaches there), wavy ledges and window heads, colour steps
between views, a blurred roof line. A 12 m wall takes about 85 s, mostly painting. Relief has been checked on a
made-up wall (30 cm recess, within 2 cm), not yet against a scan.

## Heading errors, for street and proof
- **These 76 survey spheres (collection 600d5cee, 8 May 2025) are sound:** solved minus recorded heading has median
  -0.17, standard deviation 0.3, largest 0.63 degrees. Position: median 4 cm horizontally.
- Their pitch is not zero although none is given: median 0.5, up to 2.3 degrees after levelling.
- **Volunteer 360 pictures and Strasbourg: not examined.** The method does not read recorded headings at all, it
  solves them, so it should repair wrong ones wherever pictures overlap and positions are roughly right. Untested.
- A light `refine` for a handful of pictures does not exist yet. Today it is `solve(views, ws)`, then
  `scene.cameras[i].rotation` (world to camera; row 2 is the viewing direction, east-north-up) and `.centre`.
- Consecutive recorded positions of one drive are far better than the stated 2 m: use their differences.

## Interface
World is a `core.Frame`: east, north, up, metres. The origin is `frame.origin` in `scene.json`.

```python
from agentmap.recon.solve import solve          # list[View], Workspace, frame=None -> Scene
from agentmap.recon.scene import Scene           # .load(ws, id), .cameras, .report, .points(ws), .posed(), .gaps
from agentmap.recon.walls import find_walls      # points, camera centres -> list[Wall]
from agentmap.recon.facade import measure_relief, paint

scene = solve(views, ws)                         # spheres are used whole; views need `path` and a position
relief = measure_relief(wall, scene.posed(), ws.root)       # metres out of the wall plane per cell, with agreement
texture = paint(relief, scene.posed(), ws.root, cell=0.01)  # orthographic RGB; `seen` = agreeing views per cell
```
- `Wall`: `origin` (bottom left seen from the street), `along` (to the right), `width`, `height`, `normal` (outwards).
  `wall.points(cell, relief.offset)` gives 3D positions. Black texture means no usable view.
- Files: `files/recon/<scene>/scene.json`, `points.npz`, `points.ply`.
- `report.position_error_m` is only the source's stated error, divided over drives; it is not a measured error.
- Ordinary pictures go through the same solve, but this has not been run on real ones.

## Next, in order
1. `refine` for street: position and heading with an error, tried on the volunteer spheres and Strasbourg outliers.
2. forge's block on rue de l'Amiral de Coligny: joint poses (not solved yet; their seven pictures are not in the set).
3. Accuracy of relief and points against the Strasbourg scan; the 0.9 % width error.
4. Straighter ledges, faster painting, gaps as records, best extra viewpoint, agent tool, dense cloud and mesh.

## Licences
Models and libraries: `src/agentmap/recon/LICENCES.md`. MoGe-2 weights turned non-commercial on 11 December 2026.
