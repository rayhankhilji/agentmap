"""Laser scan and building outlines to surfaces: flat walls, roofs, ground, and trees as small boxes.

    python surfaces.py <cache>

An airborne scan is dense on roofs and thin on walls. Walls therefore come from the surveyed outlines, each one
moved to where its own laser hits are; everything else is a Poisson surface through the points.
"""

import json, sys
from pathlib import Path
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from common import enu, laser

CACHE = Path(sys.argv[1])

# --- a surface through every hard point, with normals turned towards the open side
P, C = laser(CACHE)
R = 128
m = (np.hypot(P[:, 0], P[:, 1]) < R) & ~np.isin(C, [65, 9, 7])
P, C = P[m], C[m]
# drop lone cars/people: unclassified within 2.2 m of ground stays, it is real evidence
gt = cKDTree(P[C == 2][:, :2])
gd, gi = gt.query(P[:, :2], workers=-1)
gz = P[C == 2][gi, 2]
g = np.arange(-R, R + 0.5, 0.5)
D = np.full((len(g), len(g)), -1e9)
ix = ((P[:, 0] + R) / 0.5).astype(int)
iy = ((P[:, 1] + R) / 0.5).astype(int)
hard = ~np.isin(C, [3, 4, 5])
np.maximum.at(D, (ix[hard], iy[hard]), P[hard, 2])
low = (P[:, 2] - gz < 2.6) & (C == 1)
solid = hard & ~low
S = P[solid]
cs = C[solid]
pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(S))
pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(1.1, 24))
N = np.asarray(pc.normals).copy()


def dsm(q):
    a = ((q[:, 0] + R) / 0.5).astype(int).clip(0, len(g) - 1)
    b = ((q[:, 1] + R) / 0.5).astype(int).clip(0, len(g) - 1)
    return D[a, b]


steep = abs(N[:, 2]) < 0.5
flip = N[:, 2] < 0
h = N[:, :2] / np.maximum(np.linalg.norm(N[:, :2], axis=1), 1e-6)[:, None]
s = np.zeros(len(S))
for k in (0.8, 1.5, 2.5):
    s += np.clip(dsm(S[:, :2] + h * k) - S[:, 2], -3, 15) - np.clip(dsm(S[:, :2] - h * k) - S[:, 2], -3, 15)
flip = np.where(steep, s > 0, flip)
N[flip] *= -1
pc.normals = o3d.utility.Vector3dVector(N)
M, den = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=11, linear_fit=True, n_threads=4)
V = np.asarray(M.vertices)
dd, _ = cKDTree(S).query(V, workers=-1)
M.remove_vertices_by_mask(dd > 1.3)
M.remove_unreferenced_vertices()

# --- walls
P, C = laser(CACHE)
m = (np.hypot(P[:, 0], P[:, 1]) < R + 4) & ~np.isin(C, [65, 9, 7])
P, C = P[m], C[m]
G = P[C == 2]
gt = cKDTree(G[:, :2])
def gz(q):
    return np.median(G[gt.query(q, k=5, workers=-1)[1], 2], axis=1)


hard = np.isin(C, [1, 6, 67])
H = P[hard]
H = H[H[:, 2] - gz(H[:, :2]) > 2.5]
ht = cKDTree(H[:, :2])
walls = []
used = 0
segs = []
for f in json.load(open(CACHE / "buildings.json"))["features"]:
    for poly in f["geometry"]["coordinates"]:
        for ring in poly[:1]:
            a = np.array(ring)
            e = enu(a[:, 0], a[:, 1])
            if np.sum(e[:-1, 0] * e[1:, 1] - e[1:, 0] * e[:-1, 1]) < 0:
                e = e[::-1]
            # merge nearly straight vertices
            keep = [0]
            for i in range(1, len(e) - 1):
                u = e[i] - e[keep[-1]]
                w = e[i + 1] - e[i]
                lu, lw = np.hypot(*u), np.hypot(*w)
                if lu < 0.4 or abs(u[0] * w[1] - u[1] * w[0]) < 0.05 * lu * lw + 1e-9 and u @ w > 0:
                    continue
                keep.append(i)
            e = e[keep]
            for i in range(len(e)):
                segs.append((e[i], e[(i + 1) % len(e)], f["properties"].get("hauteur")))
shift = []
for a, b, h in segs:
    L = np.hypot(*(b - a))
    if L < 1 or np.hypot(*(a + b) / 2) > R:
        continue
    d = (b - a) / L
    n = np.array([d[1], -d[0]])
    mid = (a + b) / 2
    q = H[ht.query_ball_point(mid, L / 2 + 2.5)]
    s = (q[:, :2] - a) @ d
    o = (q[:, :2] - a) @ n
    k = (s > 0.2) & (s < L - 0.2) & (abs(o) < 2.2)
    q, o = q[k], o[k]
    out = ht.query_ball_point(mid + n * 3, 1.6)
    g = gz(np.array([mid + n * 1.5]))[0]
    if len(out) and np.percentile(H[out][:, 2], 70) - g > 6:
        continue  # another building right behind this wall
    if len(q) < 8:
        continue
    top = np.percentile(q[o < 0.6][:, 2], 97) if (o < 0.6).any() else q[:, 2].max()
    fac = (q[:, 2] > g + 2.5) & (q[:, 2] < top - 3)
    of = 0.0
    if fac.sum() > 12:
        hh, ed = np.histogram(o[fac], np.arange(-2.2, 2.3, 0.15))
        hs = np.convolve(hh, [1, 1, 1], "same")
        of = ed[hs.argmax()] + 0.075
        used += 1
    # wall goes up while the scan stays within 0.6 m of its plane (cornice), the roof takes over above
    on = q[abs(o - of) < 0.6]
    zt = np.percentile(on[:, 2], 96) if len(on) > 10 else top
    a2, b2 = a + n * of - d * 0.35, b + n * of + d * 0.35
    shift.append(of)
    walls.append((a2, b2, g - 0.5, zt, n))
print("walls", len(walls), "snapped", used, "median |shift|", np.median(np.abs(shift)))
vs = []
ts = []
for a, b, z0, z1, n in walls:
    k = len(vs)
    vs += [[*a, z0], [*b, z0], [*b, z1], [*a, z1]]
    ts += [[k, k + 1, k + 2], [k, k + 2, k + 3]]
W = o3d.geometry.TriangleMesh(
    o3d.utility.Vector3dVector(np.array(vs)), o3d.utility.Vector3iVector(np.array(ts))
)
M.compute_vertex_normals()
V = np.asarray(M.vertices)
n = np.asarray(M.vertex_normals)
g = gz(V[:, :2])
kill = np.zeros(len(V), bool)
for a, b, z0, z1, nn in walls:
    L = np.hypot(*(b - a))
    d = (b - a) / L
    s = (V[:, :2] - a) @ d
    o = (V[:, :2] - a) @ nn
    kill |= (s > -0.3) & (s < L + 0.3) & (o > -1.6) & (o < 1.6) & (V[:, 2] < z1 - 0.1) & (V[:, 2] > g + 0.5)
low = V[:, 2] < g + 0.5  # ground: take the classified ground instead of the lumpy surface
kill |= low
M.remove_vertices_by_mask(kill)
cl, cn, _ = M.cluster_connected_triangles()
cl = np.asarray(cl)
cn = np.asarray(cn)
M.remove_triangles_by_mask(cn[cl] < 400)
M.remove_unreferenced_vertices()
s = 0.5
ax = np.arange(-R, R + s, s)
gx, gy = np.meshgrid(ax, ax, indexing="ij")
q = np.c_[gx.ravel(), gy.ravel()]
dd, ii = gt.query(q, k=6, workers=-1)
z = np.median(G[ii, 2], 1)
nn = len(ax)
i = np.arange(nn * nn).reshape(nn, nn)
A, B, Cc, D = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
okc = dd[:, 0] < 2.5
T = np.r_[np.c_[A, B, Cc], np.c_[A, Cc, D]]
T = T[okc[T].all(1)]
GM = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.c_[q, z]), o3d.utility.Vector3iVector(T))
veg = P[np.isin(C, [4, 5])]
vx = 0.45
k = np.unique(np.floor(veg / vx).astype(int), axis=0)
for nm, mm in (("w", W), ("r", M), ("g", GM)):
    o3d.io.write_triangle_mesh(str(CACHE / ("surface_%s.ply" % nm)), mm)
    print(nm, len(mm.triangles))
np.savez(CACHE / "trees.npz", k=k, vx=vx)
print("veg vox", len(k))
json.dump(
    [dict(a=a.tolist(), b=b.tolist(), z0=float(z0 + 0.5), z1=float(z1)) for a, b, z0, z1, n in walls],
    open(CACHE / "walls.json", "w"),
)
