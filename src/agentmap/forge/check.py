"""A model file held against the photos of a workspace: load, find each camera, compare, draw the sheets."""

from __future__ import annotations

import io
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from agentmap.core import AgentMapError, Frame, Gap, LatLon, Projection, View, Workspace

from .camera import Pose, Shot
from .compare import Comparison, compare, fit_camera
from .load import load_glb
from .render import Scene
from .tools import ModelComparison, PartShift, ViewComparison

CAMERA_HEIGHT = 2.2  # metres above the street when the source does not say; the search corrects it


def against_views(
    model: Path | str,
    views: list[str] | list[View],
    *,
    lat: float | None = None,
    lon: float | None = None,
    turn: float = 0.0,
    ground_y: float = 0.0,
    ws: Workspace | None = None,
    width: int = 1000,
) -> ModelComparison:
    """See the tool `compare_model`. `views` may also be `View` objects."""
    from agentmap.surface.jobs import progress

    ws = ws or Workspace()
    path = Path(model)
    if not path.is_absolute() and not path.exists():
        path = ws.path(str(model))
    made = load_glb(path, turn=turn)
    if (lat is None) != (lon is None):
        raise AgentMapError("lat and lon belong together; only one was given")
    frame = Frame(origin=LatLon(lat=lat, lon=lon)) if lat is not None else made.frame
    if frame is None:
        raise AgentMapError(
            f"{path.name} does not say where on Earth it stands; give lat and lon of its origin"
        )
    known = {v.id: v for v in ws.all("views", View)} if any(isinstance(v, str) for v in views) else {}
    wanted = [v if isinstance(v, View) else known.get(v) for v in views]
    if missing := [str(v) for v, w in zip(views, wanted, strict=True) if w is None]:
        raise AgentMapError(
            f"no view {missing[0]!r} in {ws.root}; ids come from look or collect in the same workspace"
        )
    scene = Scene(made)

    def one(view: View) -> tuple[ViewComparison, Comparison | None]:
        lic = view.provenance.license
        out = ViewComparison(
            view=view.id, camera_found=False, photo_license=lic.id, photo_attribution=lic.attribution
        )
        try:
            return _one(scene, view, frame, ground_y, ws, width, out)
        except AgentMapError as e:
            out.notes.append(str(e))
            return out, None

    results: dict[int, ViewComparison] = {}
    with ThreadPoolExecutor(min(3, len(wanted))) as pool:
        jobs = {pool.submit(one, v): i for i, v in enumerate(wanted)}
        for n, job in enumerate(as_completed(jobs), 1):
            results[jobs[job]] = job.result()[0]
            progress(n, len(wanted), "views compared")
    done = [results[i] for i in range(len(wanted))]
    lost = [r for r in done if not r.camera_found]
    gaps = [
        Gap(what=f"comparison with {len(lost)} of {len(done)} views",
            why="the camera could not be settled: too little of the model is visible, or model and photo differ too much")
    ] if lost else []  # fmt: skip
    best = sorted((r for r in done if r.sheet), key=lambda r: (not r.camera_found, -(r.matched or 0)))
    copied = made.copied_pictures()
    return ModelComparison(
        preview=[r.sheet for r in best[:4]],
        views=done,
        gaps=gaps,
        pictures_in_model=copied,
        contains_share_alike_pixels=any(c["share_alike"] for c in copied) if made.sources else None,
    )


def _one(scene, view, frame, ground, ws, width, out):
    from PIL import Image

    if view.path is None:
        raise AgentMapError("this picture was listed but never downloaded; look and collect download it")
    c = view.camera
    pose = Pose.from_view(view, frame)
    above = c.height_above_ground_m or CAMERA_HEIGHT
    pose = Pose(**{**vars(pose), "position": (*pose.position[:2], ground + above)})
    look = {}
    if pose.projection == Projection.EQUIRECTANGULAR:
        look = {"look_at": tuple((scene.v.min(0) + scene.v.max(0)) / 2), "hfov": 100.0}
    shot = Shot(pose, ws.path(view.path), view.id)
    # Sources state a cautious error; the usual one is about half of it.
    loose = float(np.clip(0.4 * (c.position_error_m or 3.0), 0.5, 1.5))
    fitted, info = fit_camera(scene, shot, search=True, position_sigma=loose, angle_sigma=1.5, **look)
    c = compare(scene, fitted, width=width, **look)
    buf = io.BytesIO()
    Image.fromarray(c.sheet()).save(buf, "JPEG", quality=90)
    name = re.sub(r"[^\w-]+", "_", view.id)[-60:]
    out.sheet = ws.write("forge/compare", f"{name}.jpg", buf.getvalue())
    p = fitted.pose
    out.camera_found = info["certain"]
    if not out.camera_found:
        out.notes.append("the sheet shows the best guess")
        return out, c
    out.camera = {
        "x": round(p.position[0], 2), "y": round(p.position[1], 2), "z": round(p.position[2], 2),
        "heading": round(p.heading % 360, 2), "pitch": round(p.pitch, 2), "roll": round(p.roll, 2),
    }  # fmt: skip
    out.camera_moved = {k: round(v, 2) for k, v in info["moved"].items()}
    out.miss_cm, out.matched, out.notes = round(c.miss_cm, 1), round(c.matched, 2), c.notes
    out.contradicted, out.hidden = round(c.contradicted, 2), round(c.hidden, 2)
    out.faint = round(c.faint, 2)

    def cm(v):
        return None if v is None else round(v, 1)

    out.parts = [
        PartShift(part=g.name, right_cm=cm(g.right_cm), up_cm=cm(g.up_cm), miss_cm=cm(g.miss_cm), matched=round(g.matched, 2),
                  contradicted=round(g.contradicted, 2))
        for g in c.groups if g.matched >= 0.2
    ]  # fmt: skip
    return out, c
