"""Score a GLB against the laser scan of its place.

    python proof/score/shape.py <model.glb> <scan.npz> [more.glb ...]

Input: metres, y up, north = -z, origin on the ground at the place's origin. Scored within 50 m of the origin.

The scan was flown, so it sees roofs and ground well and walls badly. Scores use what is visible from above:
  built_iou     overlap of the area higher than 3 m, model against scan
  height_med    median absolute height difference where both have a building, metres
  within_1m     share of the scanned built area where the model is within 1 m of the true height
  missing       share of the scanned built area where the model has nothing higher than 3 m
  invented      share of the model's built area where the scan shows nothing higher than 3 m
  shift         the move (east, north) that fits the model best on the scan: its position error
  *_fitted      the same scores after that move, so that shape and position can be told apart
"""

import json
import sys

import numpy as np
import trimesh

R, CELL = 50, 0.5
N = int(2 * R / CELL)


def raster(p, z):
    i, j = np.floor((p[:, 1] + R) / CELL).astype(int), np.floor((p[:, 0] + R) / CELL).astype(int)
    ok = (i >= 0) & (i < N) & (j >= 0) & (j < N)
    top = np.full(N * N, -np.inf)
    np.maximum.at(top, i[ok] * N + j[ok], z[ok])
    return top.reshape(N, N)


def sample(faces, per_m2=40):
    """Points at an even density on the part of the model that is scored, however far the rest reaches."""
    done = []
    while len(faces):
        lo, hi = faces.min(1), faces.max(1)
        faces = faces[(lo[:, 0] < R) & (hi[:, 0] > -R) & (lo[:, 2] < R) & (hi[:, 2] > -R)]
        big = np.ptp(faces, axis=1).max(1) > 10
        done.append(faces[~big])
        a, b, c = faces[big].transpose(1, 0, 2)
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        faces = np.concatenate([np.stack(t, 1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
    faces = np.concatenate(done)
    a, u, v = faces[:, 0], faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]
    rng = np.random.default_rng(1)
    count = np.maximum(1, rng.poisson(np.linalg.norm(np.cross(u, v), axis=1) / 2 * per_m2))
    k = np.repeat(np.arange(len(faces)), count)
    r, t = rng.random((2, len(k), 1))
    flip = (r + t) > 1
    return a[k] + np.where(flip, 1 - r, r) * u[k] + np.where(flip, 1 - t, t) * v[k]


def compare(model, scan, disc):
    known = disc & np.isfinite(scan)
    a, b = (model > 3) & known, (scan > 3) & known
    both = a & b
    d = np.abs(np.where(both, model, 0) - np.where(both, scan, 0))
    return {
        "built_iou": round(float(both.sum() / max((a | b).sum(), 1)), 3),
        "height_med": round(float(np.median(d[both])), 2) if both.any() else None,
        "within_1m": round(float((d[both] < 1).sum() / b.sum()), 3),
        "missing": round(float((b & ~a).sum() / b.sum()), 3),
        "invented": round(float((a & ~b).sum() / max(a.sum(), 1)), 3),
    }


def score(path, scan_path):
    d = np.load(scan_path)
    xyz, cls = d["xyz"], d["cls"]
    near = np.hypot(xyz[:, 0], xyz[:, 1])
    ground = np.median(xyz[(cls == 2) & (near < 15), 2])
    keep = np.isin(cls, (2, 6, 9))
    scan = raster(xyz[keep], xyz[keep, 2] - ground)
    mesh = trimesh.load(path, force="scene").to_geometry()
    triangles, faces = len(mesh.faces), mesh.triangles
    size = np.ptp(mesh.vertices, axis=0)[[0, 2, 1]]
    pts = sample(faces)
    enu = np.stack([pts[:, 0], -pts[:, 2], pts[:, 1]], 1)
    c = (np.arange(N) + 0.5) * CELL - R
    disc = np.hypot(*np.meshgrid(c, c)) < R
    model = raster(enu, enu[:, 2])
    out = {"file": path, "extent": np.round(size, 1).tolist(), "triangles": triangles}
    out |= compare(model, scan, disc)
    best = None
    for dx in np.arange(-10, 10.1, 1):
        for dy in np.arange(-10, 10.1, 1):
            m = np.roll(model, (round(dy / CELL), round(dx / CELL)), (0, 1))
            a, b = (m > 3) & disc, (scan > 3) & disc
            iou = (a & b).sum() / max((a | b).sum(), 1)
            if best is None or iou > best[0]:
                best = (iou, dx, dy, m)
    out["shift"] = [float(best[1]), float(best[2])]
    out |= {f"{k}_fitted": v for k, v in compare(best[3], scan, disc).items()}
    return out


if __name__ == "__main__":
    for f in [sys.argv[1], *sys.argv[3:]]:
        print(json.dumps(score(f, sys.argv[2])))
