"""A kit for modelling real buildings from pictures, in metres, and for checking the model against the pictures.

A complete building made with it, to read and to copy from: `agentmap.forge.examples.louvre_block`
(`python -m agentmap.forge.examples.louvre_block block.glb`). The extra `agentmap[forge]` holds what it needs.

Cameras and pictures
    camera     `Pose.from_view(view, frame)` turns a View into a camera, `Shot(pose, file)` is a picture with its camera;
               `solved(scene, ws)` takes the cameras that `agentmap.recon.solve.solve(views, ws)` worked out from the
               pictures themselves (volunteers' pictures are often 5 to 10 degrees off their recorded heading)
    plane      `Plane.between(a, b)` is a wall in local metres (u right, v up, w out); `rectify(shot, plane, ...)` flattens a
               photo onto it at true scale and `ruled` draws a metre grid on that, to read off sizes
    align      camera from an aerial surface model
Building
    facade     `Facade`: a wall with openings; `place` puts an element at a list of positions
    elements   windows, doors, shopfronts, balconies, railings, consoles, awnings, chimneys; `drape` and `photo_face` put
               the pixels of a photo on a surface
    shape      mouldings and arches along any line; `ops`, `geo` plain geometry
    roof       pitched, hipped, flat, mansard, dome
    material   stone, brick, plaster, wood, metal, from numbers or from a photo (`from_patch`)
    scene      `Model`, `Node`, `Material` and `Fact`: how each part is known (observed, measured, derived, assumed)
Checking and handing over
    render     pictures of a model without a graphics card: `Scene(model).render(pose)`
    compare    `compare(model, shot)`: photo and model through one camera, each part's error in centimetres; `.sheet()`
    check      `against_views(file, views)`, the tool `compare_model`: the same, camera search included, for View objects too
    street     `street(survey, fronts, ws)`: surveyed blocks with the photograph of each front before its wall, from
               `agentmap.ground.survey` and `agentmap.street.fronts`; `save` writes the file and its credits
    above      `lay(model, survey)`: the aerial photograph on roofs and ground, with leaning roofs put right
    glb, load  `save_glb(model, file)`, `load_glb(file)`; `export` writes for Unreal, Unity, Godot, Blender, CAD, USD, IFC
"""
