"""A model file held against the photos of a workspace: load, find each camera, compare, draw the sheets."""

from __future__ import annotations

import io
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np

from agentmap.core import AgentMapError, Frame, Gap, LatLon, Projection, View, Workspace

from .camera import Pose, Shot
from .compare import CERTAIN_RIVAL, Comparison, compare, fit_camera, search_only
from .load import load_glb
from .render import Scene
from .tools import ModelComparison, PartShift, ViewComparison

TURNED = (-12.0, -9.0, -6.0, 6.0, 9.0, 12.0)  # degrees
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
    with ThreadPoolExecutor(min(2, len(wanted))) as pool:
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
    verdict, why = _verdict(done, wanted, frame)
    return ModelComparison(
        verdict=verdict,
        why=why,
        preview=[r.sheet for r in best[:4]],
        views=done,
        gaps=gaps,
        pictures_in_model=copied,
        made_up=made.made_up(),
        contains_share_alike_pixels=any(c["share_alike"] for c in copied) if made.sources else None,
    )


def whole(scene: Scene, pose: Pose, hfov: float = 100.0) -> dict:
    """The part of a panorama that shows the model from the ground to the roof: where windows repeat, only the ground
    floor and the ends tell one bay from the next."""
    middle = (scene.v.min(0) + scene.v.max(0)) / 2
    way = middle - pose.position
    way[2] = 0
    d = scene.v - pose.position
    ahead = d @ (way / max(np.linalg.norm(way), 1e-6))
    side = np.linalg.norm(d[:, :2], axis=1)
    near = d[ahead > 0.6 * side] if (ahead > 0.6 * side).any() else d
    up = np.degrees(np.arctan2(near[:, 2], np.linalg.norm(near[:, :2], axis=1)))
    low, high = max(float(up.min()), -25.0), min(float(up.max()), 70.0)
    reach = max(float(np.linalg.norm(way[:2])), 1.0)
    target = (middle[0], middle[1], pose.position[2] + reach * np.tan(np.radians((low + high) / 2)))
    tall = np.tan(np.radians((high - low) / 2 + 3)) / np.tan(np.radians(hfov / 2))
    return {"look_at": tuple(map(float, target)), "hfov": hfov, "tall": float(np.clip(tall, 0.66, 1.0))}


SURE, RIVAL = (
    0.15,
    0.9,
)  # a photo speaks for a model only below these: share unsupported, fit of another camera
LIMITS = (
    "The camera is fitted to the model first (within about 2 m and 15 degrees), so a shift or scale shared by the whole "
    "model does not show, and neither does brightness. In tests some wrong models have passed."
)


def _verdict(done: list[ViewComparison], views: list[View], frame: Frame) -> tuple[str, str]:
    """One photo can speak against a model; it takes two from different places to speak for it."""
    against = [v for v in done if v.contradicts]
    if against:
        said = list(dict.fromkeys(r for v in against for r in v.contradicts))
        return "contradicts", f"{len(against)} of {len(done)} photos: " + "; ".join(said[:3]) + ". " + LIMITS
    clear = [i for i, v in enumerate(done) if v.camera_found and v.speaks_for]
    spots = np.array([frame.to_local(views[i].camera.position)[:2] for i in clear]).reshape(-1, 2)
    if len(spots) and np.linalg.norm(spots - spots[0], axis=1).max() > 2:
        return (
            "agrees",
            f"{len(clear)} of {len(done)} photos bear the model out and none speaks against it. {LIMITS}",
        )
    lost = sum(not v.camera_found for v in done)
    return "cannot tell", (
        f"of {len(done)} photos {lost} did not settle the camera, {len(done) - lost - len(clear)} fit only in part or fit "
        f"another camera as well, {len(clear)} bear the model out; two from different places are needed. {LIMITS}"
    )


def _find(scene, shot: Shot, width: int, loose: float, look: dict) -> tuple[Shot, dict, Comparison]:
    """The camera, near the recorded one or, when that does not settle it, turned: volunteers' pictures are often 5 to
    10 degrees off their recorded heading."""

    def attempt(turn: float):
        start = replace(shot, pose=replace(shot.pose, heading=shot.pose.heading + turn))
        fitted, info = fit_camera(scene, start, search=True, position_sigma=loose, angle_sigma=1.5, **look)
        info["moved"]["heading"] += turn
        c = compare(scene, fitted, width=width, **look)
        return fitted, info, c

    first = attempt(0.0)
    if first[1]["certain"] and (first[2].unsupported or 0) < 0.1:
        return first
    ranked, tried = [], []
    for turn in TURNED:
        try:
            ranked.append((search_only(scene, shot, turn, loose, look), turn))
        except AgentMapError:
            continue
    for _, turn in sorted(ranked, reverse=True)[:2]:
        try:
            tried.append(attempt(turn))
        except AgentMapError:
            continue
    # A wrong model also gains a little from more freedom, so a turned camera has to be clearly better.
    better = [t for t in tried if t[1]["certain"] and t[1]["explained"] > 1.15 * first[1]["explained"]]
    return max(better, key=lambda t: t[1]["explained"]) if better else first


def _other(info: dict) -> str:
    return (
        f"a camera {info['rival_aside_m']} m from this one fits {info['rival']:.0%} as well: where bays repeat, the "
        "photo does not settle which one the model's windows belong to"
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
        look = whole(scene, pose)
    with Image.open(
        ws.path(view.path)
    ) as im:  # read once, for all attempts, and no larger than the views below need
        if look:
            im.draft("RGB", (4000, 2000))
        shot = Shot(pose, ws.path(view.path), view.id, np.asarray(im.convert("RGB")))
    # Sources state a cautious error; the usual one is about half of it.
    loose = float(np.clip(0.4 * (c.position_error_m or 3.0), 0.5, 1.5))
    fitted, info, c = _find(scene, shot, width, loose, look)
    buf = io.BytesIO()
    Image.fromarray(c.sheet()).save(buf, "JPEG", quality=90)
    name = re.sub(r"[^\w-]+", "_", view.id)[-60:]
    out.sheet = ws.write("forge/compare", f"{name}.jpg", buf.getvalue())
    p = fitted.pose
    out.camera_found = info["certain"]
    if not out.camera_found:
        out.notes.append("the sheet shows the best guess")
        if info["rival"] >= CERTAIN_RIVAL:
            out.notes.append(_other(info))
        return out, c
    out.camera = {
        "x": round(p.position[0], 2), "y": round(p.position[1], 2), "z": round(p.position[2], 2),
        "heading": round(p.heading % 360, 2), "pitch": round(p.pitch, 2), "roll": round(p.roll, 2),
    }  # fmt: skip
    out.camera_moved = {k: round(v, 2) for k, v in info["moved"].items()}
    out.contradicts = c.against
    out.miss_cm, out.matched, out.notes = round(c.miss_cm, 1), round(c.matched, 2), c.notes
    out.unsupported = None if c.unsupported is None else round(c.unsupported, 2)
    out.lacking = round(c.lacking_m, 2)
    out.speaks_for = (
        not c.against
        and not c.notes
        and (1 if c.unsupported is None else c.unsupported) < SURE
        and info["rival"] < RIVAL
    )
    if info["rival"] >= RIVAL:
        out.notes.append(_other(info))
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
