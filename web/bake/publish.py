"""Pack the painted street for a browser and write it, with every photograph and number, as an Agent Map workspace.

    python publish.py <cache> <workspace> <folder for front page pictures>
"""

import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from common import CENTRE, GEOID, laser, viewpoints
from PIL import Image

from agentmap.core import (
    Camera,
    Evidence,
    Frame,
    Gap,
    LatLon,
    License,
    Measurement,
    Projection,
    Provenance,
    View,
    Workspace,
)

CACHE, OUT, PICS = map(Path, sys.argv[1:4])
UNSEEN, SKY = 255, 254
ATLAS = 4096
RANGE = 128.0
ws = Workspace(OUT)
place = OUT / "files/site/place"
place.mkdir(parents=True, exist_ok=True)
PICS.mkdir(parents=True, exist_ok=True)

data = np.load(CACHE / "paint.npz")
info = json.loads((CACHE / "paint.json").read_text())
colour, source = data["col"], data["who"]


def drop_specks(who, size):
    _, label, stats, _ = cv2.connectedComponentsWithStats((who != UNSEEN).astype("u1"))
    who[(stats[:, 4] < size)[label]] = UNSEEN


def bleed(c, seen, rounds=4):
    """Grow colour a few pixels into the unseen area so that texture filtering does not pull in black."""
    c, seen = c.copy(), seen.copy()
    for _ in range(rounds):
        n = cv2.blur(seen.astype("f4"), (3, 3))
        m = cv2.blur((c * seen[..., None]).astype("f4"), (3, 3))
        new = ~seen & (n > 0.05)
        c[new] = (m[new] / n[new][:, None]).clip(0, 255)
        seen |= new
    return c


def cut_sky(c, who):
    """Where the photograph shows sky at the top of a wall, the outline was too tall there: no wall."""
    i = c.astype(int)
    sky = ((i[..., 2] - i[..., 0] > 14) & (i[..., 2] > 150)) | (i.min(-1) > 226)
    sky = cv2.morphologyEx((sky & (who != UNSEEN)).astype("u1"), cv2.MORPH_CLOSE, np.ones((5, 5)))
    _, label, stats, _ = cv2.connectedComponentsWithStats(sky)
    top = [k for k in np.unique(label[:4]) if k and stats[k, 4] > 60]
    cut = np.isin(label, top)
    cut[int(len(c) * 0.45) :] = False
    who[cv2.dilate(cut.astype("u1"), np.ones((3, 3))) > 0] = SKY
    # Sky peeping past the side of a wall is a small error in the camera position: nothing is known there.
    side = [k for k in np.unique(np.r_[label[:, :3].ravel(), label[:, -3:].ravel()]) if k and k not in top]
    side = np.isin(label, side)
    side[-100:] = False
    who[(cv2.dilate(side.astype("u1"), np.ones((5, 5))) > 0) & (who != SKY)] = UNSEEN


# --- walls: one atlas of photographs, one of sources
tiles, seen_area, wall_area = [], 0.0, 0.0
for i, w in enumerate(info["walls"]):
    nu, nv, o = w["nu"], w["nv"], w["off"]
    c, who = colour[o : o + nu * nv].reshape(nv, nu, 3), source[o : o + nu * nv].reshape(nv, nu).copy()
    drop_specks(who, 500)
    cut_sky(c, who)
    ok = who != UNSEEN
    seen_area += (who < SKY).sum() * 0.0025
    wall_area += (who != SKY).sum() * 0.0025
    if ok.sum() < 2500 or ok.mean() < 0.02:
        continue
    ys, xs = np.where(ok)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    tiles.append((i, x0, x1, y0, y1, bleed(c, who < SKY)[y0:y1, x0:x1], who[y0:y1, x0:x1]))
tiles.sort(key=lambda t: t[3] - t[4])
PAD, x, y, row, at = 3, 0, 0, 0, {}
for i, x0, x1, y0, y1, *_ in tiles:
    w, h = x1 - x0 + 2 * PAD, y1 - y0 + 2 * PAD
    if x + w > ATLAS:
        x, y, row = 0, y + row, 0
    at[i] = (x + PAD, y + PAD)
    x, row = x + w, max(row, h)
height = math.ceil((y + row) / 256) * 256
photo, who_atlas = np.zeros((height, ATLAS, 3), "u1"), np.full((height, ATLAS), UNSEEN, "u1")
walls = [dict(a=[round(v, 3) for v in w["a"]], b=[round(v, 3) for v in w["b"]], z=[round(w["z0"], 2), round(w["z1"], 2)]) for w in info["walls"]]  # fmt: skip
for i, x0, x1, y0, y1, c, who in tiles:
    (x, y), (h, w), full = at[i], who.shape, info["walls"][i]
    spot = np.s_[y - PAD : y + h + PAD, x - PAD : x + w + PAD]
    photo[spot] = cv2.copyMakeBorder(c, PAD, PAD, PAD, PAD, cv2.BORDER_REPLICATE)
    who_atlas[spot] = cv2.copyMakeBorder(who, PAD, PAD, PAD, PAD, cv2.BORDER_REPLICATE)
    walls[i]["s"] = [round(float(v), 5) for v in (x0 / full["nu"], x1 / full["nu"], y0 / full["nv"], y1 / full["nv"])]
    walls[i]["uv"] = [round(v, 6) for v in (x / ATLAS, y / height, (x + w) / ATLAS, (y + h) / height)]

# --- ground
nu, nv, o = int(data["gnu"]), int(data["gnv"]), int(data["goff"])
g_photo, g_who = colour[o : o + nu * nv].reshape(nv, nu, 3), source[o : o + nu * nv].reshape(nv, nu).copy()
drop_specks(g_who, 1500)
g_photo = bleed(g_photo, g_who != UNSEEN)


def save(name, c, who):
    half = cv2.resize(c, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    Image.fromarray(c).save(place / f"{name}.webp", quality=80, method=6)
    Image.fromarray(half).save(place / f"{name}-s.webp", quality=74, method=6)
    Image.fromarray(who[::2, ::2]).save(place / f"{name}-who.png", optimize=True)


save("walls", photo, who_atlas)
save("ground", g_photo, g_who)

# --- roofs and trees: points in random order, so that a phone can stop early
rng = np.random.default_rng(2)
o += nu * nv
pc, pw, X, Q = colour[o:], source[o:], data["X"], data["Q"]
tree, seen = Q == 3, pw != UNSEEN
near = np.hypot(X[:, 0], X[:, 1]) < 115
pick = [np.where(k)[0] for k in (seen & ~tree, seen & tree, ~seen & tree & near)]
pick = rng.permutation(np.concatenate([rng.permutation(p)[:n] for p, n in zip(pick, (260000, 200000, 110000), strict=True)]))


def u16(p):
    return np.clip((p + [RANGE, RANGE, 0]) / [2 * RANGE, 2 * RANGE, RANGE] * 65535, 0, 65535).astype("<u2")


rec = np.zeros(len(pick), dtype=[("p", "<u2", 3), ("c", "u1", 3), ("w", "u1")])
rec["p"], rec["c"], rec["w"] = u16(X[pick]), pc[pick], pw[pick]
rec.tofile(place / "points.bin")
roof = o3d.io.read_triangle_mesh(str(CACHE / "surface_r.ply")).simplify_quadric_decimation(60000)
u16(np.asarray(roof.vertices)).tofile(place / "roof-v.bin")
np.asarray(roof.triangles).astype("<u4").tofile(place / "roof-i.bin")
hz = data["HZ"]
np.clip(hz / RANGE * 65535, 0, 65535).astype("<u2").tofile(place / "ground-z.bin")

# --- records
now = datetime.now(UTC).replace(microsecond=0)
frame = Frame(origin=LatLon(lat=CENTRE[0], lon=CENTRE[1], alt=GEOID))
etalab = License(id="etalab-2.0", url="https://www.etalab.gouv.fr/licence-ouverte-open-licence/", attribution="IGN", commercial=True, derivatives=True)  # fmt: skip
P, C = laser(CACHE)
G = P[C == 2]


def view(v):
    sa = v["licence"].upper().startswith("CC-BY-SA")
    fov = v["fov"]
    return View(
        id=f"panoramax:{v['id']}",
        camera=Camera(
            position=LatLon(lat=v["lat"], lon=v["lon"], alt=v["z"] + GEOID),
            position_error_m=v["error"],
            heading=v["h"],
            hfov=fov,
            projection=Projection.EQUIRECTANGULAR if fov == 360 else Projection.PERSPECTIVE,
        ),
        provenance=Provenance(
            source="panoramax", source_id=v["id"], url=v["page"], captured_at=v["taken"], retrieved_at=now,
            license=License(id=v["licence"], url=v["licence_url"], attribution=v["by"], share_alike=sa, commercial=True, derivatives=True),
        ),
        width=v["size"][0] if v["size"] else None,
        height=v["size"][1] if v["size"] else None,
        remote_url=v["sd"],
    )  # fmt: skip


(OUT / "records").mkdir(exist_ok=True)
for old in (OUT / "records").glob("*.jsonl"):
    old.unlink()
ws.put("views", *(view(v) for v in viewpoints(CACHE)))

lines = {}


def measured(id, what, value, error, ends):
    # The scan itself is stated as good to 0.1 m in height; no result can be better than that.
    error = round(math.hypot(error, 0.1), 2)
    prov = Provenance(source="ign-lidar-hd", url="https://geoservices.ign.fr/lidarhd", license=etalab, captured_at=datetime(2023, 3, 3, tzinfo=UTC), retrieved_at=now)  # fmt: skip
    ws.put("measurements", Measurement(id=id, what=what, value=round(value, 2), error=error, evidence=Evidence.MEASURED, provenance=prov))  # fmt: skip
    lines[id] = [[round(float(c), 2) for c in e] for e in ends]


def ground_at(x, y, r=6):
    z = np.sort(G[np.hypot(G[:, 0] - x, G[:, 1] - y) < r][:, 2])
    return float(np.median(z)), float(z.std())


# Bell tower: the mean of the ten highest hits, against the ground at its foot.
top = np.sort(P[np.hypot(P[:, 0] + 2.5, P[:, 1] + 20) < 6][:, 2])[-10:]
z0, s0 = ground_at(-7, -18, 3)
measured("tower-height", "Height of the bell tower above the street", top.mean() - z0, math.hypot(top.std(), s0), [[-7.2, -19, z0], [-7.2, -19, top.mean()]])  # fmt: skip


def across(p, id, what):
    """Distance between the fronts on either side of a point, from the laser hits on each front."""
    best = []
    for w in info["walls"]:
        a, b = np.array(w["a"]), np.array(w["b"])
        L = np.hypot(*(b - a))
        d = (b - a) / L
        n = np.array([d[1], -d[0]])
        s, o = (p - a) @ d, (p - a) @ n
        if L > 5 and 1 < s < L - 1 and 2 < o < 60:
            q = P[np.isin(C, [1, 6]) & (P[:, 2] > w["z0"] + 3) & (P[:, 2] < w["z1"] - 2)][:, :2] - a
            k = (abs(q @ n) < 0.6) & (q @ d > 0) & (q @ d < L)
            if k.sum() > 40:
                best.append((o, n, p - n * o, (q @ n)[k].std()))
    for i, (o, n, foot, s) in enumerate(best):
        for o2, n2, foot2, s2 in best[i + 1 :]:
            if n @ n2 < -0.985:
                z = ground_at(*p)[0] + 0.15
                return measured(id, what, o + o2, math.hypot(s, s2), [[*foot, z], [*foot2, z]])
    print("no opposite walls at", p)


across(np.array([39.5, 32.7]), "street-width", "Width of the side street between its two fronts")
hotel = np.array(next(w for w in info["walls"] if abs(w["a"][0] + 16.1) < 0.3 and abs(w["a"][1] - 43.2) < 0.3)["a"]), None
a, b = np.array([-16.1, 43.2]), np.array([16.8, 31.9])
d = (b - a) / np.hypot(*(b - a))
q = P[np.isin(C, [1, 6])]
s, depth = (q[:, :2] - a) @ d, (q[:, :2] - a) @ np.array([-d[1], d[0]])
ridge = q[(s > 2) & (s < 30) & (depth > 5) & (depth < 9)][:, 2]
ridge = np.sort(ridge)[int(len(ridge) * 0.5) : int(len(ridge) * 0.9)]
foot = a + d * 1.0 - np.array([-d[1], d[0]]) * 0.6
z0, s0 = ground_at(*foot, 4)
measured("roof-height", "Height of the roof opposite above the street", ridge.mean() - z0, math.hypot(ridge.std(), s0), [[*foot, z0], [*foot, ridge.mean()]])  # fmt: skip


def world(x, y, z=36.0):
    p = frame.to_world([x, y, z - 0])
    return LatLon(lat=p.lat, lon=p.lon)


ws.put(
    "gaps",
    Gap(what="Roofs and courtyards behind the street fronts", why="Every photograph used here was taken from a car on the road.", where=world(30, -10), tried=["panoramax"]),
    Gap(what="The garden between the two rows of trees", why="The trees hide it from every camera position on both streets.", where=world(-22, -30), tried=["panoramax"]),
)  # fmt: skip

used = info["sel"]
meta = dict(
    origin=[*CENTRE, GEOID], height="IGN69", range=[128, 128], ground=info["ground"], walls=walls, lines=lines,
    share_seen=dict(walls=round(seen_area / wall_area, 3), ground=round(float((g_who != UNSEEN).mean()), 3)),
    views=[dict(id=f"panoramax:{v['id']}", p=[round(v["x"], 2), round(v["y"], 2), round(v["z"], 2)], h=v["h"]) for v in used],
)  # fmt: skip
(place / "place.json").write_text(json.dumps(meta, separators=(",", ":")))

# --- front page: the same tower from every camera that has a clear line to it, at one scale
T = np.array([-2.5, -20.0, 56.0])
crops = []
sight = o3d.t.geometry.RaycastingScene()
for part in "wr":
    sight.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(o3d.io.read_triangle_mesh(str(CACHE / f"surface_{part}.ply"))))
leaves = P[np.isin(C, [4, 5])]
for v in json.loads((CACHE / "chosen.json").read_text()):
    d = T - [v["x"], v["y"], v["z"]]
    r = np.linalg.norm(d)
    if not 20 < r < 110:
        continue
    here = np.array([v["x"], v["y"], v["z"]])
    hit = sight.cast_rays(o3d.core.Tensor(np.r_[here, d / r][None].astype("f4")))["t_hit"].numpy()[0]
    along = (leaves - here) @ (d / r)
    leaf = np.linalg.norm(leaves - here - along[:, None] * (d / r), axis=1)
    if hit < r - 8 or ((leaf < 0.6) & (along > 0) & (along < r - 5)).any():
        continue
    n, m, f = 300, 176, 300 / 2 / 26 * r
    z = d / r
    right = np.cross(z, [0, 0, 1])
    right /= np.linalg.norm(right)
    down = np.cross(z, right)
    gx, gy = np.meshgrid(np.arange(m) - m / 2, np.arange(n) - n / 2)
    ray = gx[..., None] * right + gy[..., None] * down + f * z
    ray /= np.linalg.norm(ray, axis=2)[..., None]
    im = cv2.imread(str(CACHE / "sd" / f"{v['id']}.jpg"))
    u = ((np.degrees(np.arctan2(ray[..., 0], ray[..., 1])) - v["h"] + 180) % 360) / 360 * im.shape[1]
    w = (90 - np.degrees(np.arcsin(ray[..., 2]))) / 180 * im.shape[0]
    crops.append((math.atan2(-d[0], -d[1]), cv2.remap(im, u.astype("f4"), w.astype("f4"), cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP), v["id"]))  # fmt: skip
crops.sort(key=lambda c: c[0])
crops = crops[:: max(1, len(crops) // 48)][:48] if len(crops) > 72 else crops[:48]
sheet = np.vstack([np.hstack([c[1] for c in crops[i : i + 12]]) for i in range(0, 48, 12)])
Image.fromarray(sheet[:, :, ::-1]).save(PICS / "tower.webp", quality=72, method=6)
(PICS / "tower.json").write_text(json.dumps([f"panoramax:{c[2]}" for c in crops]))

records = {p.stem: sum(1 for _ in p.open()) for p in sorted((OUT / "records").glob("*.jsonl"))}
files = [dict(path=str(p.relative_to(OUT)), size=p.stat().st_size) for p in sorted((OUT / "files").rglob("*")) if p.is_file()]
(OUT / "index.json").write_text(json.dumps(dict(name="Paris, by the Louvre", records=records, files=files), indent=1))
print(json.dumps(dict(records=records, seen=meta["share_seen"], used=len(used), tower=len(crops), lines=lines)))
