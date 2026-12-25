"""From pictures with rough positions to cameras placed in the world."""

from __future__ import annotations

import hashlib
import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from agentmap.core import AgentMapError, Frame, Gap, LatLon, Projection, View, Workspace

from . import motion
from .scene import CameraFit, Report, Scene, write_ply

log = logging.getLogger(__name__)
SPHERE = "EQUIRECTANGULAR"


def _shrink(source: Path, target: Path, width: int) -> tuple[int, int]:
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    with Image.open(source) as im:
        full = im.size
        if not target.exists():
            w = min(width, full[0])
            size = (w, round(full[1] * w / full[0]))
            im.draft("RGB", size)
            target.parent.mkdir(parents=True, exist_ok=True)
            im.convert("RGB").resize(size, Image.LANCZOS).save(target, quality=95)
    return full


def _sphere_mask(path: Path, w: int, h: int, up: float = 70, down: float = 28) -> None:
    """Leaves out the capturing vehicle or person below and the empty sky above."""
    from PIL import Image

    m = np.zeros((h, w), np.uint8)
    m[round(h * (0.5 - up / 180)) : round(h * (0.5 + down / 180))] = 255
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(m).save(path)


def _pairs(xyz: np.ndarray, known: np.ndarray, reach: float, most: int) -> list[tuple[int, int]]:
    """Each picture with its nearest neighbours; pictures without a position with everything."""
    out = set()
    for i in range(len(xyz)):
        if not known[i]:
            out |= {(min(i, j), max(i, j)) for j in range(len(xyz)) if j != i}
            continue
        d = np.where(known, np.linalg.norm(xyz[:, :2] - xyz[i, :2], axis=1), np.inf)
        d[i] = np.inf
        for j in np.argsort(d)[:most]:
            if d[j] < reach:
                out.add((min(i, int(j)), max(i, int(j))))
    return sorted(out)


def solve(
    views: list[View],
    ws: Workspace,
    *,
    frame: Frame | None = None,
    width: int = 4096,
    features: int = 8000,
    reach: float = 15.0,
    neighbours: int = 14,
) -> Scene:
    """Place pictures and triangulate what they share.

    Spheres are used whole. Views need `path` (a file in the workspace); recorded positions give true scale.
    Raises when fewer than three pictures connect.
    """
    import pycolmap

    pycolmap.logging.minloglevel = 2
    views = sorted({v.id: v for v in views if v.path}.values(), key=lambda v: v.id)
    if len(views) < 3:
        raise AgentMapError("at least three downloaded pictures are needed (views with a `path`)")
    known = np.array([v.camera.position is not None for v in views])
    if known.sum() < 3:
        raise AgentMapError(
            "at least three pictures need a recorded position: without it there is no true scale"
        )
    if frame is None:
        p = [v.camera.position for v in views if v.camera.position]
        frame = Frame(
            origin=LatLon(
                lat=float(np.median([q.lat for q in p])),
                lon=float(np.median([q.lon for q in p])),
                alt=float(np.median([q.alt or 0 for q in p])),
            )
        )
    id_ = hashlib.sha1(
        "\n".join([v.id for v in views] + [str(width), str(features), str(reach), str(neighbours)]).encode()
    ).hexdigest()[:10]
    work = ws.path(f"files/recon/{id_}/work")
    work.mkdir(parents=True, exist_ok=True)
    clock, seconds = time.monotonic(), {}

    def lap(name: str) -> None:
        nonlocal clock
        seconds[name] = round(time.monotonic() - clock, 1)
        log.info("%s took %.1f s", name, seconds[name])
        clock = time.monotonic()

    names = [f"{i:05d}.jpg" for i in range(len(views))]
    with ThreadPoolExecutor(4) as pool:
        full = list(
            pool.map(
                lambda k: _shrink(ws.path(views[k].path), work / "img" / names[k], width), range(len(views))
            )
        )
    lap("read")

    # One lens per device and size: shared intrinsics are what makes a short street solvable.
    lenses: dict[tuple, list[int]] = {}
    for i, v in enumerate(views):
        sphere = v.camera.projection == Projection.EQUIRECTANGULAR
        device = v.extra.get("camera_model") or v.extra.get("sequence") or v.id
        key = (
            (SPHERE, *full[i]) if sphere else ("OPENCV", *full[i], v.provenance.source, device, v.camera.hfov)
        )
        lenses.setdefault(key, []).append(i)
    db_path = work / "features.db"
    ready = work / "matched"  # features and matches are the slow part, and depend only on the scene id
    if not ready.exists():
        db_path.unlink(missing_ok=True)
        pycolmap.Database.open(str(db_path)).close()
    extract = pycolmap.FeatureExtractionOptions()
    extract.max_image_size = width
    extract.sift.max_num_features = features
    extract.sift.first_octave = 0
    for key, members in lenses.items() if not ready.exists() else ():
        read = pycolmap.ImageReaderOptions()
        read.camera_model = "EQUIRECTANGULAR" if key[0] == SPHERE else "SIMPLE_RADIAL"
        if key[0] == SPHERE:
            w = min(width, key[1])
            mask = work / f"mask_{key[1]}x{key[2]}.png"
            _sphere_mask(mask, w, round(key[2] * w / key[1]))
            read.camera_mask_path = str(mask)
        elif key[-1]:
            w = min(width, key[1])
            h = round(key[2] * w / key[1])
            read.camera_params = f"{w / 2 / math.tan(math.radians(key[-1]) / 2)},{w / 2},{h / 2},0"
        pycolmap.extract_features(
            str(db_path),
            str(work / "img"),
            image_names=[names[i] for i in members],
            camera_mode=pycolmap.CameraMode.SINGLE,
            reader_options=read,
            extraction_options=extract,
        )
    lap("features")

    recorded = np.full((len(views), 3), np.nan)
    sigma = np.full(len(views), np.inf)
    heights = np.array([v.camera.position.alt is not None if v.camera.position else False for v in views])
    for i, v in enumerate(views):
        if known[i]:
            recorded[i] = frame.to_local(v.camera.position)
            sigma[i] = v.camera.position_error_m or 3.0
    pair_list = _pairs(np.nan_to_num(recorded), known, reach, neighbours)
    (work / "pairs.txt").write_text("".join(f"{names[a]} {names[b]}\n" for a, b in pair_list))
    match = pycolmap.FeatureMatchingOptions()
    match.max_num_matches = features * 2
    listed = pycolmap.ImportedPairingOptions()
    listed.match_list_path = str(work / "pairs.txt")
    if not ready.exists():
        pycolmap.match_image_pairs(str(db_path), matching_options=match, pairing_options=listed)
        ready.touch()
    lap("matching")

    db = pycolmap.Database.open(str(db_path))
    images = {im.image_id: im for im in db.read_all_images()}
    lens = {c.camera_id: c for c in db.read_all_cameras()}
    index = {k: int(im.name[:5]) for k, im in images.items()}
    keys = {k: db.read_keypoints(k)[:, :2].astype(np.float64) for k in images}
    pairs = []
    ids, geometries = db.read_two_view_geometries()
    for pair_id, g in zip(ids, geometries, strict=True):
        if len(g.inlier_matches) < 30:
            continue
        i, j = (
            pycolmap.pair_id_to_image_pair(pair_id)
            if hasattr(pycolmap, "pair_id_to_image_pair")
            else (pair_id // 2147483647, pair_id % 2147483647)
        )
        ok = pycolmap.estimate_two_view_geometry_pose(
            lens[images[i].camera_id], keys[i], lens[images[j].camera_id], keys[j], g
        )
        if ok and np.linalg.norm(g.cam2_from_cam1.translation) > 0:
            pairs.append(
                motion.Pair(
                    index[i],
                    index[j],
                    g.cam2_from_cam1.rotation.matrix(),
                    np.array(g.cam2_from_cam1.translation),
                    len(g.inlier_matches),
                    math.degrees(g.tri_angle),
                )
            )
    db.close()
    sets = motion.groups(len(views), pairs) if pairs else []
    main = next((s for s in sets if len(s) >= 3 and known[s].sum() >= 3), None)
    if main is None:
        raise AgentMapError("the pictures do not overlap enough to be solved together")
    slot = {int(v): k for k, v in enumerate(main)}
    inside = [
        motion.Pair(slot[p.a], slot[p.b], p.rotation, p.translation, p.inliers, p.angle)
        for p in pairs
        if p.a in slot and p.b in slot
    ]
    rotations = motion.average_rotations(len(main), inside)
    rotations = motion.orient_to_world(
        rotations, [p for p in inside if known[main[p.a]] and known[main[p.b]]], recorded[main]
    )
    drive = np.array([v.extra.get("sequence") or v.id for v in views])
    centres = motion.place(rotations, inside, recorded[main], sigma[main], drive[main])
    lap("motion")

    rec = pycolmap.Reconstruction()
    for c in lens.values():
        rec.add_camera_with_trivial_rig(c)
    by_index = {v: k for k, v in index.items()}
    for k, i in enumerate(main):
        im = images[by_index[int(i)]]
        pose = pycolmap.Rigid3d(pycolmap.Rotation3d(rotations[k]), -rotations[k] @ centres[k])
        rec.add_image_with_trivial_frame(
            pycolmap.Image(
                name=im.name, camera_id=im.camera_id, image_id=im.image_id, keypoints=keys[im.image_id]
            ),
            pose,
        )
    options = pycolmap.IncrementalPipelineOptions()
    fixed = all(k[0] == SPHERE for k in lenses)
    options.ba_refine_focal_length = options.ba_refine_extra_params = not fixed
    options.ba_refine_principal_point = False
    out = work / "model"
    out.mkdir(exist_ok=True)
    for limit in (8.0, 3.0):
        options.triangulation.create_max_angle_error = 2.0 * limit / 8
        options.triangulation.complete_max_reproj_error = options.triangulation.merge_max_reproj_error = limit
        rec = pycolmap.triangulate_points(
            rec, str(db_path), str(work / "img"), str(out), True, options, False
        )
        for _ in range(2):
            priors = _priors(pycolmap, rec, recorded, sigma, drive, heights)
            _adjust(pycolmap, rec, priors, fixed)
            watch = pycolmap.ObservationManager(rec)
            watch.filter_all_points3D(limit / 2, 1.0)
    turn = _level(pycolmap, rec)
    lap("adjust")
    rec.extract_colors_for_all_images(str(work / "img"))
    rec.write(str(out))
    scene = _describe(rec, views, full, recorded, sigma, known, frame, id_, seconds, fixed)
    pts = _points(rec)
    with ws.path(f"{scene.folder}/points.npz").open("wb") as f:
        np.savez_compressed(f, **pts)
    write_ply(ws.path(f"{scene.folder}/points.ply"), pts["xyz"], pts["rgb"])
    lap("write")
    scene.report.seconds = seconds
    scene.report.notes.append(f"Levelled by {turn:.2f} degrees so that walls are plumb on average.")
    scene.save(ws)
    return scene


def _priors(pycolmap, rec, recorded, sigma, drive, heights) -> list:
    """Fit the model to the recorded positions, then return those positions as soft anchors.

    The fit is explicit because bundle adjustment is far too slow at correcting a whole model's scale.
    """
    order = [(int(rec.image(i).name[:5]), i) for i in rec.reg_image_ids()]
    order = [(k, i) for k, i in order if np.isfinite(sigma[k])]
    k = np.array([o[0] for o in order])
    for _ in range(3):
        solved = np.array([rec.image(i).projection_center() for _, i in order])
        target = motion.without_drift(recorded[k], solved, drive[k], sigma[k])
        s, r, t = motion.similarity(solved, target)
        rec.transform(pycolmap.Sim3d(s, pycolmap.Rotation3d(r), t))
    priors = []
    for (j, i), place in zip(order, target, strict=True):
        p = pycolmap.PosePrior()
        p.corr_data_id = rec.image(i).data_id
        p.position = place
        p.position_covariance = np.diag([1.0, 1.0, 4.0 if heights[j] else 2500.0]) * 0.3**2
        p.coordinate_system = pycolmap.PosePriorCoordinateSystem.CARTESIAN
        priors.append(p)
    return priors


def _level(pycolmap, rec) -> float:
    """Stand the model upright by its walls. Returns the turn in degrees."""
    from scipy.spatial.transform import Rotation

    from .walls import level

    pts = _points(rec)
    good = (pts["angle"] > 3) & (pts["error"] < 1.5)
    centres = np.array([rec.image(i).projection_center() for i in rec.reg_image_ids()])
    turn = level(pts["xyz"][good].astype(float), centres)
    r, middle = Rotation.from_rotvec(turn).as_matrix(), centres.mean(0)
    rec.transform(pycolmap.Sim3d(1.0, pycolmap.Rotation3d(r), middle - r @ middle))
    return math.degrees(np.linalg.norm(turn))


def _adjust(pycolmap, rec, priors, fixed: bool) -> None:
    opt = pycolmap.BundleAdjustmentOptions()
    opt.refine_focal_length = opt.refine_extra_params = not fixed
    opt.refine_principal_point = False
    opt.ceres.loss_function_type = pycolmap.LossFunctionType.CAUCHY
    opt.ceres.loss_function_scale = 1.0
    opt.ceres.use_gpu = False
    opt.ceres.solver_options.max_num_iterations = 30
    config = pycolmap.BundleAdjustmentConfig()
    for i in rec.reg_image_ids():
        config.add_image(i)
    soft = pycolmap.PosePriorBundleAdjustmentOptions()
    soft.ceres.prior_position_loss_function_type = pycolmap.LossFunctionType.CAUCHY
    soft.ceres.prior_position_loss_scale = 2.0
    pycolmap.create_pose_prior_bundle_adjuster(opt, soft, config, priors, rec).solve()


def _radians_per_pixel(cam) -> float:
    return 2 * math.pi / cam.width if cam.model.name == SPHERE else 1 / cam.mean_focal_length()


def _points(rec) -> dict[str, np.ndarray]:
    rec.update_point_3d_errors()
    scale = {i: _radians_per_pixel(rec.camera(rec.image(i).camera_id)) for i in rec.reg_image_ids()}
    centre = {i: rec.image(i).projection_center() for i in rec.reg_image_ids()}
    xyz, rgb, n, err, ang = [], [], [], [], []
    for p in rec.points3D.values():
        seen = [e.image_id for e in p.track.elements]
        rays = np.stack([centre[i] - p.xyz for i in seen])
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        xyz.append(p.xyz)
        rgb.append(p.color)
        n.append(len(set(seen)))
        err.append(p.error * scale[seen[0]] * 1000)
        ang.append(np.degrees(np.arccos(np.clip((rays @ rays.T).min(), -1, 1))))
    return {
        "xyz": np.array(xyz, np.float32),
        "rgb": np.array(rgb, np.uint8),
        "views": np.array(n, np.uint16),
        "error": np.array(err, np.float32),
        "angle": np.array(ang, np.float32),
    }


def _describe(rec, views, full, recorded, sigma, known, frame, id_, seconds, fixed) -> Scene:
    cams, off, sizes = [], [], []
    placed = set()
    for i in rec.reg_image_ids():
        im = rec.image(i)
        k = int(im.name[:5])
        placed.add(k)
        cam = rec.camera(im.camera_id)
        uv, xyz = [], []
        for p2 in im.points2D:
            if p2.has_point3D():
                uv.append(p2.xy)
                xyz.append(rec.point3D(p2.point3D_id).xyz)
        pose = im.cam_from_world()
        r, c = pose.rotation.matrix(), im.projection_center()
        if uv:
            got = np.asarray(cam.img_from_cam((np.array(xyz) - c) @ r.T)).reshape(-1, 2)
            miss = np.linalg.norm(got - np.array(uv), axis=1)
            fit = float(np.nanmean(miss) * _radians_per_pixel(cam) * 1000)
            sizes.append(float(np.nanmean(miss)))
        else:
            fit = float("inf")
        moved = float(np.linalg.norm(c - recorded[k])) if known[k] else None
        if moved is not None:
            off.append(c - recorded[k])
        cams.append(
            CameraFit(
                view_id=views[k].id,
                path=views[k].path,
                width=full[k][0],
                height=full[k][1],
                model=cam.model.name,
                params=list(map(float, cam.params)),
                solved_width=cam.width,
                rotation=r.tolist(),
                centre=c.tolist(),
                points=len(uv),
                reprojection_error=fit,
                moved_m=moved,
            )
        )
    off = np.array(off)
    dist = np.linalg.norm(off, axis=1)
    where = np.array([c.centre for c in cams])
    spread = float(np.sqrt(((where - where.mean(0)) ** 2).sum(1).mean()))
    # Neighbouring GPS fixes share their error, so the count that averages it down is passes, not pictures.
    passes = max(1, len({v.extra.get("sequence", "") for v in views}))
    each = float(np.median(sigma[np.isfinite(sigma)]))
    gaps = [
        Gap(
            what=f"position of picture {views[k].id}",
            why="not enough overlap with the others",
            where=views[k].camera.position,
            tried=["matching with neighbours"],
        )
        for k in range(len(views))
        if k not in placed
    ]
    licenses = {v.provenance.license.model_dump_json(): v.provenance.license for v in views}
    mrad = float(np.mean([c.reprojection_error for c in cams if np.isfinite(c.reprojection_error)]))
    report = Report(
        pictures=len(views),
        placed=len(cams),
        points=rec.num_points3D(),
        reprojection_error_mrad=mrad,
        reprojection_error_px=float(np.mean(sizes)),
        mean_track=rec.compute_mean_track_length(),
        position_residual_m={
            "median": float(np.median(dist)),
            "p90": float(np.percentile(dist, 90)),
            "max": float(dist.max()),
        },
        scale_error=float(np.std(off, axis=0).max() / max(spread, 1e-6) / math.sqrt(len(off))),
        position_error_m=each / math.sqrt(passes),
        seconds=seconds,
        notes=[] if fixed else ["Lenses were estimated from the pictures."],
    )
    return Scene(
        id=id_, frame=frame, cameras=cams, report=report, licenses=list(licenses.values()), gaps=gaps
    )
