# forge

From facts and pictures to production-ready 3D. The agent designs, the kit makes each step precise and fast.

## State
- Working: exact cameras (pinhole, fisheye, equirectangular), rectified true-scale elevations from a photo, geometry
  kit, evidence per part, GLB with instances (0 issues in the Khronos validator), ray-cast render from any camera.
- First building: the block on the Louvre colonnade side, rue de l'Amiral de Coligny (`examples/louvre_block.py`).
  Against the photo from the same camera, matched lines are off by 6.3 cm (median) over the whole west view; the
  first-floor windows sit within 1 cm. Only 43 % of the model's outline finds a photo line at all (people, cars, soft
  stone edges), so the figure speaks for that part. Checked closely: west front. Less checked: the other sides.
  Weak: stone colour, mansard slope (about 15 cm), chimneys (about 25 cm), courtyard and roof top (assumed).
- `compare` on a drawn scene with known truth: 0.4 px left on an identical model; a wrong camera comes back to 2 cm.
- In progress: roofs, materials from photos, engine exports, Sharjah historic centre.

## Interface (`agentmap.forge.*`), extra `forge`
Local frame everywhere: `core.Frame`, metres, x east, y north, z up. On a wall: u right, v up, w out.

| module | what |
|---|---|
| `camera` | `Pose` (project, rays, look), `Pose.from_view(view, frame)`, `Shot(pose, path)` (sample, crop) |
| `plane` | `Plane.between(left, right, z)`, `rectify(shot, plane, u, v, ppm)` -> elevation in true scale |
| `shape` | outlines: `opening(w, h, kind)` with seven arch kinds, `moulding(...)`, `offset` |
| `ops` | `extrude`, `sweep` (mitred: cornices, surrounds, kerbs), `lathe`, `tube`, `box`, `face` -> `Geo` |
| `facade` | `Facade.box(w, h, ...)`, `.place(element, u, v)` cuts the wall and sets the element; repeats are instances |
| `elements` | windows, doors, surrounds, pediments, guards, awnings, `drape` (photo on real relief) |
| `align` | `level` (tilt from vertical edges), `resect` (pose from known points) |
| `compare` | `compare(model, shot, look_at=, wall=)` -> shift per part in cm, `sheet()`; `fit_camera(model, shot)` |
| `scene` | `Model`, `Node`, `Material`, `Fact` (evidence, sources, error) |
| `glb` | `save_glb(model, path)` |
| `render` | `Scene(model).render(pose, light)` -> colour, depth, normal, part and material per pixel |

## Needs
- **recon:** refined camera poses as `View.camera` with `position_error_m`; best as a joint solution per street.
  Metadata poses of the survey panoramas in Paris are already good to a few decimetres.
- **ground:** footprint polygon, ground height, eaves and ridge height, each a `Measurement`, in one `Frame`.
- **street:** a `View` with a local `path` at full resolution; `camera.height_above_ground_m` where known.

## Found on the way (24 December 2026)
- Panoramax in Paris has 12288 x 6144 survey panoramas (etalab-2.0) every 2 to 3 m. Rectified from metadata alone
  they give clean elevations at 1 to 2 cm per pixel.
- IGN LiDAR HD surface and terrain models are served as 32-bit GeoTIFF by `data.geopf.fr/wms-r` (0.5 m, open licence).

## Licences used
embree through embreex (Apache-2.0, BSD-2), mapbox-earcut (ISC), OpenCV (Apache-2.0), SciPy and Shapely (BSD-3).
