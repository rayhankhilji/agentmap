# recon

Pictures of a real place become cameras, points, walls and textures at true scale.

## State (25 December 2026)
Interface below is in the tree and still moving. First place: rue de Rivoli near the Louvre, from openly licensed
Panoramax spheres. Accuracy against the IGN laser scan will be stated here once measured. All of it runs on a
plain CPU; nothing has been tested on a graphics card.

## Interface
World is a `core.Frame`: east, north, up, metres. Pictures are core `View`s with `path` set.

```python
from agentmap.recon.solve import solve          # list[View], Workspace -> Scene
from agentmap.recon.scene import Scene           # .load(ws, id), .cameras, .report, .points(ws), .posed()
from agentmap.recon.walls import find_walls      # points, camera centres -> list[Wall]
from agentmap.recon.facade import Wall, measure_relief, paint

scene = solve(views, ws)                         # spheres are used whole
relief = measure_relief(wall, scene.posed(), ws.root)   # metres out of the wall plane per cell, with agreement
texture = paint(relief, scene.posed(), ws.root, cell=0.01)  # orthographic RGB, 1 cm per pixel
```

- `Wall`: `origin` (bottom left seen from the street), `along` (unit vector to the right), `width`, `height`,
  `normal` (out of the wall). `wall.points(cell, relief.offset)` gives the 3D position of every texture pixel.
- Files: `files/recon/<scene>/scene.json`, `points.npz`, `points.ply`.

## For street and finds
`solve` needs `camera.position` (with `alt` if the source has it), `position_error_m`, `projection`, and for
ordinary pictures `hfov`. `extra["sequence"]` and `extra["camera_model"]` let one lens be shared. Full-size
pictures matter: 12288 px spheres give about 5 mm per pixel on a wall 10 m away.

## Licences
Checked one by one in `src/agentmap/recon/LICENCES.md`.
