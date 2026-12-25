# forge

From facts and pictures to production-ready 3D. The agent designs, the kit makes each step precise and fast.

## State
- Working: exact cameras (pinhole, fisheye, equirectangular), rectified true-scale elevations from a photo, geometry
  kit, evidence per part, GLB with instances (0 issues in the Khronos validator), ray-cast render from any camera.
- First building: the block on the Louvre colonnade side, rue de l'Amiral de Coligny. **As a file, one line:**
  `uv run --extra forge python -m agentmap.forge.examples.louvre_block block.glb` (3.5 MB, 3 s, offline; with
  `--photos FOLDER` it downloads four panoramas, about 25 MB, and puts real shop windows in).
  Photo beside model: `pics/forge/louvre-photo-and-model.jpg`.
  In four street views: median miss 8 cm; 43 to 61 % of the outline matched, 5 to 11 % contradicted (the model shows a
  clear line, the photo has none), 28 to 35 % too faint to tell or beside glass, 3 to 13 % hidden.
  Stone: texture from four panoramas, tint from four street views against the road's grey (uncertain by 5 %), courses
  0.76 m as read from the photos but evenly spaced, mouldings darker as measured (part of that may be light),
  brightness assumed. Which windows have curtains is made up. Weak: mansard (15 to 25 cm), chimneys (up to 40 cm),
  shop interiors on the cafe side, courtyard and roof top assumed.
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
- The comparison's light is an assumed overcast sky with a part-blue one mirrored in glass, not that day's weather.
- `hidden` is judged by colour: a wide area of the photo unlike the model's own material. A model whose surface is
  wrong over a wide area is therefore also called hidden. Exposure follows the main material, so the comparison does
  not test how bright or warm that one is.
- Every .glb and export names the pictures whose pixels it contains, per part, with licence, credit and whether it is
  share-alike; sources that were only measured are listed apart. `compare_model` repeats it.
- Next: a second building of another kind, chosen by proof; roof kit on the Paris block.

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
| `compare` | `compare(model, shot, look_at=, wall=)` -> shift per part in cm, matched/contradicted/faint/hidden, `sheet()`; `fit_camera(model, shot)` |
| `load` | `load_glb(path)` -> `Model`, from any program (no Draco or meshopt); `from_meshes(name, meshes, frame, source)` for published triangles with pictures |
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
