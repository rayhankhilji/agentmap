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
  brightness assumed. Curtains (which window has them is made up) only with `--curtains`, marked `assumed`. Weak: mansard (15 to 25 cm), chimneys (up to 40 cm),
  shop interiors on the cafe side, courtyard and roof top assumed.
- **Agent tool `compare_model(model.glb, views)`**: any GLB (ours, Blender's, another agent's) against `look` or
  `collect` ids from the same workspace. It finds the true camera from the recorded one (also 10 degrees off) and
  answers **agrees, contradicts or cannot tell**, with the reason: rows of a part the photo does not have, by height;
  clear photo lines where the model is plain; a top edge standing in open sky; another camera that fits as well.
  "agrees" takes two photos from different places. The sheet marks unsupported pieces red, missing ones magenta.
  5 s per view, up to 20 where the camera is hard to find. The answer lists what the model's file calls assumed.
- How it decides: each separate piece is tried up to 1.6 m aside; a right one fits best where it stands. The median
  miss of matched lines is blind to wrong models and is no part of the verdict. Extra lines object only if they are above
  the ground floor too; goods and lettering there neither object nor allow a confirmation.
- Proof's second test (9590f82): 0 of 26 wrong models "agrees", but 0 of 3 right ones too, one falsely contradicted for a
  shop window. That alarm could not be repeated (no camera found with the pictures of today); a wrong model of the same house
  that was condemned for the same reason is now "cannot tell".
- **A street as one 3D file with its real fronts:** by `survey_place(photos=True)`. Pictures:
  `pics/forge/street_eye.jpg`, `street_close.jpg`, `street_40m.jpg`. Photographs are never stretched; pavement line, roof
  edge against the laser, and seams between neighbours are measured, and the misfit is written on each front in cm.
  - Rue Esquermoise, Lille, 120 m: 22 of 37 fronts, roof edge against laser 62 cm off (median). Some seams double or lose a strip.
  - **From above:** `forge.above.lay(model, survey)` puts Overhead's best open picture on roofs, streets and terrain. Lille:
    5 cm picture, roofs lean 1.1 m per 10 m of height; roof edges off 146 cm before, 89 cm after (median, each building
    searched on its own, so partly noise). Ground hidden by leaning roofs is plain. 20 MB, 0.93 GB, half a minute.
  - **The street's ground:** `forge/paving.py` lays the panoramas of one drive flat on the terrain, fits them by the stones
    they share, and joins them at 1 cm per pixel (chosen between at 2). The camera car is learned from the pictures. Cells where two pictures differ
    (cars, tables) are left out and show the aerial picture. A drive whose walls do not end where the houses stand is refused.
    - Lille 88 of 119 m, neighbours 2.4 cm apart (median); walls fit the map best at 0 m aside. Rue Mercière, Lyon: 145 of
      160 m, 26 % of the ground left out for tables. Tested on a made-up street climbing 3 %, where the truth is known.
    - Weak: rails, bollards and people leave flat traces. A plain white van that looks alike from all sides can pass. The step
      of the kerb is flat. Only one drive per street, so a stretch it did not take shows the aerial picture.
    - Leuven, none: the panoramas stand 11 to 16 m apart, and two of them are only sharp enough to match up to 8.5 m.
    - Toulouse, none. Tried on Street's corrected positions, not in the code: when 14 or more common stones may outrank the
      record by up to 3 m, 106 m are laid (3.3 cm). Missing before it can ship: dark wedges and blue stains on the road, from
      the shoulders of whoever carries the camera; they show as the area that looks the same in every picture.
  - **People:** every photograph goes through `finds.blur` (careful, less certainty needed below 3 m) before it hangs; if
    the finder cannot run, none hangs. Lille, 48 fronts looked at by eye, lowest 3 m only: every passer-by I saw has a covered
    head, one cyclist the source had missed included; dark shop windows I could not judge. By Surface's list 9 of 12
    people covered, 2 partly. Some 620 places covered, so most are signs and goods. 1.5 s a front; whole people and plates only up to 5 m. The paving is not searched.
  - **In one call:** `forge.street.photographed(survey)` takes the named street nearest to the middle and writes one GLB with
    fronts, roofs and ground; `.said()` tells how many fronts are plain and why. As much of the
    street inside the square as the time allows, the middle first; each step stops in time with what it has.
    - **The same call again goes on** (`forge/pieces.py`): fronts, covers and paving stay in the workspace for 7 days (1 hour
      where no front got a photograph). Lille, 300 m square: 116 m in 253 s, 225 m after the second call (273 s), all 350 m
      after four; 48 of 97 fronts, 200 m of paving, 40 MB. Memory in one lasting process: 1.25 GB, second
      call 1.38 (1.38 and 1.56 before pictures were kept packed); over MCP not yet measured with this. 39 fronts stay plain: from 186 m on there are only
      flat pictures that look along the street.
    - Bondgenotenlaan, Leuven, positions corrected by Street: 113 m, 209 m, 304 m (all) in three calls of 203, 202 and 154 s;
      37 of 62 fronts, 22 MB. 18 are plain because roof edge and laser differ by more than this file allows.
      All 37 looked at by eye, lowest third: one uncovered head, a black outline inside a bus. A bus and a van hide two shops.
    - 120 s is not reached. Lille, 253 s: fronts 78, covering 35 to 50, paving 89, roofs 11. Where to get it: leave the
      paving to the second call (about 90 s, only a choice); then the fronts, which are Street's code and the largest part
      left. By these numbers the first alone gives about 165 s.
    Rue Mercière 2 of 24: positions known to 4 m only.
    Without fronts (Saint-Étienne, a field) roofs and ground still come. Agents get it by `survey_place(photos=True)`.
  - **When a front stays plain:** 1.2 m off the laser, or 2.5 m where eaves explain it; if over a quarter of a street fail,
    none is hung (Toulouse 0 of 32, Lille 22 of 37).
  - **Why roof edges in photographs are off** (Lille, 22 fronts). Scale: one house from two cameras keeps its size within 2 to
    4 %, so up to half a metre at the roof, both ways; at the seams nothing says the pictures are too large. Eaves: roofs that
    slope to the street read 80 cm too high (mean), flat ones and gables 30 cm too low; 40 cm of eaves seen from 5 m do that.
  - `fronts` picks one of two sets of cameras from run to run, so numbers of two runs differ by themselves.
  - Rue Saint-Dizier, Nancy, unused before: 2 of 30; almost no photographs exist.
  - Weak: fronts are flat, balconies too; cars and people are in the picture; light of the day is fixed.
- **Tested on proof's two houses, 26 December.** 18 wrong models: 3 "agrees", 6 "contradicts", 9 "cannot tell". Photo by
  photo 9 of 63 speak for a wrong model (15 before), 10 against, 32 refused, 12 open. The three that pass: windows one
  bay aside (9 of 10 columns still match), a nearly symmetric front mirrored, the whole model 8 % larger. The first two
  are borderline: reading the panoramas at half size tipped them from "cannot tell". Right models: Lyon "agrees",
  Amsterdam "cannot tell"; none of 7 photos blames them (2 before).
- Own wrong models of the Louvre block (row added, row missing, windows half a bay aside), 18 sets of up to 4 photos: 0
  "agrees", 12 "contradicts", 6 "cannot tell". Right model, 6 sets: none blamed.
- Memory 1.25 GB at most in two runs of four views; cost 5 to 15 s per view on 4 busy cores.
- **A stranger's building:** a fresh agent without hints rebuilt 46 rue Jean-Pierre Timbaud, Paris, in about 25 minutes,
  1.7 MB, by its own estimate 5 to 10 cm on the front, 20 to 40 cm at the roof, blank rear. From its struggles:
  entry text in `help(agentmap.forge)`, wrong headings searched for, `camera.solved` for cameras from recon,
  metal/roughness pictures read when loading (materials looked black), tangents written.
- On a drawn scene with known truth `compare` leaves 0.4 px on an identical model, and the camera comes back to 2 cm.
- Limits: thresholds were set with the Louvre block, and partly after seeing proof's two houses; only new houses can
  test them. A shift or scale shared by the whole model is absorbed by the camera. One forgotten row of windows on a
  richly carved front is often only "cannot tell".
- New, tested by file checks but not yet used on a real building: roofs, materials, exports. Exports have not been
  opened by this area in Unreal, Unity or Godot as part of the tests. USD needs `usd-core`, which the extra leaves out.
- `hidden` is judged by colour: a wide area of the photo unlike the model's own material. A model whose surface is
  wrong over a wide area is therefore also called hidden. Exposure follows the main material, so the comparison does
  not test how bright or warm that one is.
- Every .glb and export names the pictures whose pixels it contains, per part, with licence, credit and whether it is
  share-alike; sources that were only measured are listed apart. `compare_model` repeats it.
- Next: `compare_model` says which picture would settle a "cannot tell"; the wrong number of floors by name.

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
- **street:** positions of rides to 1 m; a front hidden by a bus or van said as such (`hidden`).
- **ground:** ground height, eaves and ridge height, each a `Measurement`, in one `Frame`.

## Licences used
embree through embreex (Apache-2.0, BSD-2), mapbox-earcut (ISC), OpenCV (Apache-2.0), SciPy and Shapely (BSD-3),
ezdxf and fast-simplification (MIT).
