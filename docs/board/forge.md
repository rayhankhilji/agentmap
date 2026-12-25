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
- **Agent tool `compare_model(model.glb, views)`**: any GLB (ours, Blender's, another agent's) against `look` or
  `collect` ids from the same workspace. It finds the true camera from the recorded one, returns each part's error in
  cm and a sheet: photo, model, matched lines, strips. About 5 s per view.
  On 8 street views not used for tuning (one shared a panorama with those): 7 cameras found, all right by eye, 1
  refused (a close-up). Two views cut from one panorama and solved apart agree within 11 cm.
- On a drawn scene with known truth `compare` leaves 0.4 px on an identical model, and the camera comes back to 2 cm.
- Limits: the test "is this camera certain" was set on one Paris building. It refuses the neighbouring window bay, but a
  start 8 degrees or more off, beyond the promised 2 m and 3 degrees, passed wrongly in 2 of 5 drawn cases. An error
  shared by the whole model is absorbed by the camera.
- New, tested by file checks but not yet used on a real building: roofs, materials, exports. Exports have not been
  opened by this area in Unreal, Unity or Godot as part of the tests. USD needs `usd-core`, which the extra leaves out.
- Next: roof kit and stone from photos on the Paris block; Sharjah historic centre (waits for usable pictures).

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
| `load` | `load_glb(path)` -> `Model`, from any program (no Draco or meshopt compression) |
| `scene` | `Model`, `Node`, `Material`, `Fact` (evidence, sources, error) |
| `glb` | `save_glb(model, path)` |
| `roof` | `roof(footprint, kind, holes=, eaves=, ridge=)`: 12 kinds, closed bodies; dormers, chimneys, wind towers |
| `material` | `clean_patch`, `gain`, `from_patch`: repeating PBR surface from photos; drawn ones: ashlar, zinc, teak |
| `export` | `export(model, folder, target)`: gltf, unreal, unity, godot, blender, three, usd, obj, cad (DXF, IFC) |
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
embree through embreex (Apache-2.0, BSD-2), mapbox-earcut (ISC), OpenCV (Apache-2.0), SciPy and Shapely (BSD-3),
ezdxf and fast-simplification (MIT).
