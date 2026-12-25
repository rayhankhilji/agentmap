"""Give every surface the colour of the best photograph that really saw it, and remember which one that was.

    python paint.py <cache>

Patches of about 4 m take one photograph where possible, so a front is not stitched from many. A ray cast from the
camera decides whether it saw the spot. Colour nobody saw is never invented: such texels keep source 255.
"""

import json, sys
from pathlib import Path
import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from common import laser

CACHE = Path(sys.argv[1])
K = json.load(open(CACHE / "chosen.json"))
E = np.array([[v["x"], v["y"], v["z"]] for v in K], "f4")
rng = np.random.default_rng(1)
WT, GT = 0.05, 0.06
X = []
N = []
Q = []


def add(x, n, q):
    X.append(np.asarray(x, "f4"))
    N.append(np.asarray(n, "f4"))
    Q.append(np.full(len(x), q, "u1"))
    return


sc = o3d.t.geometry.RaycastingScene(nthreads=4)
ms = {k: o3d.io.read_triangle_mesh(str(CACHE / ("surface_%s.ply" % k))) for k in "wrg"}
for M in ms.values():
    sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(M))
W = []
off = 0
for w in json.load(open(CACHE / "walls.json")):
    a, b = np.array(w["a"]), np.array(w["b"])
    L = np.hypot(*(b - a))
    h = w["z1"] - w["z0"]
    mid = (a + b) / 2
    n = np.array([(b - a)[1], -(b - a)[0]]) / L
    f = E[:, :2] - mid
    if h < 2 or np.hypot(*f.T).min() > 65 or ((f @ n) > 1).sum() == 0:
        continue
    nu, nv = max(2, int(np.ceil(L / WT))), max(2, int(np.ceil(h / WT)))
    u, v = np.meshgrid((np.arange(nu) + 0.5) / nu, (np.arange(nv) + 0.5) / nv)
    p = np.c_[a + (b - a) * u.reshape(-1, 1), w["z1"] - h * v.ravel()]
    add(p, np.broadcast_to([*n, 0], p.shape), 0)
    W.append(dict(w, nu=nu, nv=nv, off=off))
    off += nu * nv
gx0, gx1, gy0, gy1 = -66, 66, -114, 114
nu, nv = int((gx1 - gx0) / GT), int((gy1 - gy0) / GT)
P, C = laser(CACHE)
G = P[C == 2]
gt = cKDTree(G[:, :2])
cx = np.arange(gx0, gx1 + 1.0)
cy = np.arange(gy0, gy1 + 1.0)
mx, my = np.meshgrid(cx, cy)
dd, ii = gt.query(np.c_[mx.ravel(), my.ravel()], k=9, workers=-1)
HZ = np.median(G[ii, 2], 1).reshape(mx.shape).astype("f4")
HD = dd[:, 0].reshape(mx.shape)
u, v = np.meshgrid(gx0 + (np.arange(nu) + 0.5) * GT, gy1 - (np.arange(nv) + 0.5) * GT)
z = cv2.remap(HZ, (u - gx0).astype("f4"), (v - gy0).astype("f4"), cv2.INTER_LINEAR)
add(np.c_[u.ravel(), v.ravel(), z.ravel()], np.broadcast_to([0, 0, 1], (u.size, 3)), 2)
goff = off
off += u.size
M = ms["r"]
M.compute_triangle_normals()
v = np.asarray(M.vertices)[np.asarray(M.triangles)]
n = np.asarray(M.triangle_normals)
c = v.mean(1)
near = cKDTree(E[:, :2]).query(c[:, :2])[0]
kp = near < 75
v, n = v[kp], n[kp]
ar = np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1) / 2
k = rng.poisson(ar * 60)
i = np.repeat(np.arange(len(v)), k)
a = np.sqrt(rng.random(len(i)))[:, None]
b = rng.random(len(i))[:, None]
add(v[i, 0] * (1 - a) + v[i, 1] * a * (1 - b) + v[i, 2] * a * b, n[i], 1)
d = np.load(CACHE / "trees.npz")
k, vx = d["k"], float(d["vx"])
S = set(map(tuple, k))
bv = []
bt = []
o = 0
for f, u, w in [
    ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
    ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
    ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
    ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
    ((0, 0, -1), (0, 1, 0), (1, 0, 0)),
]:
    f, u, w = map(np.array, (f, u, w))
    e = np.array([tuple(z) not in S for z in k + f])
    b = k[e] + 0.5 + f * 0.5
    for s1, s2 in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        bv.append((b + u * 0.5 * s1 + w * 0.5 * s2) * vx)
    L = len(b)
    i = np.arange(L) + o
    o += 4 * L
    bt += [np.c_[i, i + L, i + 2 * L], np.c_[i, i + 2 * L, i + 3 * L]]
    m = 26
    p = (
        np.repeat(b, m, 0)
        + rng.uniform(-0.6, 0.6, (L * m, 1)) * u
        + rng.uniform(-0.6, 0.6, (L * m, 1)) * w
        - f * rng.random((L * m, 1)) * 0.6
    )
    add(p * vx, np.broadcast_to(f, p.shape), 3)
sc.add_triangles(
    o3d.core.Tensor(np.concatenate(bv).astype("f4")), o3d.core.Tensor(np.concatenate(bt).astype("u4"))
)
X, N, Q = np.concatenate(X), np.concatenate(N), np.concatenate(Q)
print("pts", len(X), np.bincount(Q), len(W))
face = np.argmax(np.stack([N[:, 0], -N[:, 0], N[:, 1], -N[:, 1], N[:, 2], -N[:, 2]], 1), 1)
key = (np.floor((X + [200, 200, 0]) / 4.0).astype(np.int64) * [4000000, 8000, 16]).sum(1) + face
uk, cell, cnt = np.unique(key, return_inverse=True, return_counts=True)
nc = len(uk)
o = np.argsort(cell, kind="stable")
st = np.r_[0, np.cumsum(cnt)[:-1]]
PR = np.stack([o[st + (rng.random(nc) * cnt).astype(int)] for _ in range(14)], 1)  # 14 probes per cell


def geom(x, n, q, j):
    d = x - E[j]
    r = np.linalg.norm(d, axis=1)
    c = -(d * n).sum(1) / r
    c = np.where(q == 3, 0.5, c)
    el = np.degrees(np.arcsin(d[:, 2] / r))
    return d, r, c, (c > np.where(q == 2, 0.13, 0.08)) & (r < 85) & (el > -26) & (r > 2)


def hit(j, d, r, q):
    return sc.cast_rays(o3d.core.Tensor(np.c_[np.broadcast_to(E[j], d.shape), d / r[:, None]].astype("f4")))[
        "t_hit"
    ].numpy() > r - np.where(q == 3, 0.5, 0.12 + 0.004 * r)


ims = [cv2.imread(str(CACHE / "sd" / (v["id"] + ".jpg")))[:, :, ::-1] for v in K]


def samp(j, d, r):
    v = K[j]
    im = ims[j]
    h, w = im.shape[:2]
    u = ((np.degrees(np.arctan2(d[:, 0], d[:, 1])) - v["h"] + 180) % 360) / 360 * w - 0.5
    y = (90 - np.degrees(np.arcsin(d[:, 2] / r))) / 180 * h - 0.5
    n = len(u)
    k = int(np.ceil(n / 16384))
    p = k * 16384 - n
    return cv2.remap(
        im,
        np.pad(u, (0, p)).reshape(k, -1).astype("f4"),
        np.pad(y, (0, p)).reshape(k, -1).astype("f4"),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_WRAP,
    ).reshape(-1, 3)[:n]


pf = PR.ravel()
CS = np.zeros((len(K), nc), "f4")
LC = np.full((len(K), nc), np.nan, "f4")
for j in range(len(K)):
    d, r, c, ok = geom(X[pf], N[pf], Q[pf], j)
    s = np.zeros(len(pf))
    i = np.where(ok)[0]
    h = hit(j, d[i], r[i], Q[pf][i])
    i = i[h]
    s[i] = np.sqrt(c[i]) / np.maximum(r[i], 7)
    CS[j] = s.reshape(nc, -1).mean(1)
    if len(i):
        g = samp(j, d[i], r[i]).mean(1) + 1
        ci = i // 14
        n = np.bincount(ci, minlength=nc)
        m = np.bincount(ci, np.log(g), minlength=nc)
        LC[j] = np.where(n > 8, m / np.maximum(n, 1), np.nan)
ar = cnt * np.where(Q[PR[:, 0]] == 0, WT**2, np.where(Q[PR[:, 0]] == 2, GT**2, 1 / 80))
ar = np.minimum(ar, 16)
best = np.zeros(nc)
sel = []
left = set(range(len(K)))
while left and len(sel) < 52:
    g = {j: (np.maximum(CS[j] * 1.0 - best * 1.12, 0) * ar).sum() for j in left}
    j = max(g, key=g.get)
    sel.append(j)
    left.remove(j)
    best = np.maximum(best, CS[j])
# exposure: one gain per picture so that overlapping patches agree
A = []
B = []
for a in range(len(sel)):
    for b in range(a + 1, len(sel)):
        q = LC[sel[a]] - LC[sel[b]]
        q = q[~np.isnan(q)]
        if len(q) > 12:
            s = np.sqrt(len(q))
            z = np.zeros(len(sel))
            z[a] = s
            z[b] = -s
            A.append(z)
            B.append(-np.median(q) * s)
A.append(np.ones(len(sel)) * 3)
B.append(0)
A = np.r_[np.array(A), np.eye(len(sel)) * 2]
B = np.r_[B, np.zeros(len(sel))]
gain = np.exp(np.linalg.lstsq(A, B, rcond=None)[0]).clip(0.6, 1.7)
print("gains", gain.min(), gain.max())
CS = CS[sel]
order = np.argsort(-CS, axis=0)[:8].astype("i2")
col = np.zeros((len(X), 3), "u1")
who = np.full(len(X), 255, "u1")
for rank in range(8):
    todo = np.where(who == 255)[0]
    c0 = cell[todo]
    g = CS[order[rank][c0], c0] > 0
    todo = todo[g]
    oj = order[rank][cell[todo]]
    o = np.argsort(oj, kind="stable")
    todo = todo[o]
    oj = oj[o]
    b = np.searchsorted(oj, np.arange(len(sel) + 1))
    for s, j in enumerate(sel):
        i = todo[b[s] : b[s + 1]]
        if not len(i):
            continue
        d, r, c, ok = geom(X[i], N[i], Q[i], j)
        i, d, r = i[ok], d[ok], r[ok]
        if not len(i):
            continue
        k = hit(j, d, r, Q[i])
        i, d, r = i[k], d[k], r[k]
        if not len(i):
            continue
        c = samp(j, d, r).astype(int)
        bad = (
            ((c.min(1) > 232) | ((c[:, 2] - c[:, 0] > 22) & (c[:, 2] > 165)))
            & (d[:, 2] / r > 0.05)
            & (Q[i] != 0)
        )
        bad |= (Q[i] == 3) & ((c[:, 1] < c[:, 0] - 2) | (c.sum(1) > 330))
        g = ~bad
        col[i[g]] = (c[g] * gain[s]).clip(0, 255)
        who[i[g]] = s
print("painted", [(round(float((who[Q == q] != 255).mean()), 3)) for q in range(4)])
np.savez(
    CACHE / "paint.npz",
    X=X[goff + nu * nv :],
    N=N[goff + nu * nv :],
    Q=Q[goff + nu * nv :],
    col=col,
    who=who,
    goff=goff,
    gnu=nu,
    gnv=nv,
    HZ=HZ,
    HD=HD,
)
json.dump(
    dict(walls=W, sel=[K[j] for j in sel], ground=[gx0, gx1, gy0, gy1], gain=gain.tolist()),
    open(CACHE / "paint.json", "w"),
)
