"""The right model of each house, measured by proof, and the nine wrong ones made from it (see rule.md).

uv run python proof/compare_model/build.py <folder>
"""

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import trimesh
from trimesh.visual.material import PBRMaterial

k = 0.00117


def fx(x, y):
    return x * (1 - k * (19 - y))


def fy(y):
    return y - k * (y - 3.35) * (18.65 - y)


L = [
    (0.55, 1.87),
    (3.24, 4.51),
    (5.91, 7.16),
    (8.79, 10.03),
    (11.65, 12.88),
    (14.33, 15.60),
    (17.10, 18.36),
    (19.85, 21.19),
    (22.52, 23.81),
    (25.18, 26.55),
]
bays = [(fx(a, 9.5), fx(b, 9.5)) for a, b in L]
A = dict(
    w=27.45,
    h=21.0,
    eave=dict(y0=21.0, y1=21.25, out=0.55, side=0.35),
    recess=0.2,
    bays=bays,
    rows=[
        (fy(a), fy(b)) for a, b in ((3.5, 5.75), (7.0, 9.65), (11.12, 13.68), (15.1, 17.55), (18.92, 20.5))
    ],
    bands=[(fy(y), fy(y) + 0.13) for y in (3.35, 6.8, 10.95, 14.95, 18.65)],
    band_out=0.08,
    ground=[
        (fx(a, 1.2), fx(b, 1.2), 0.05, 2.33)
        for a, b in (
            (0.6, 2.1),
            (3.2, 4.7),
            (5.85, 7.4),
            (8.7, 10.3),
            (14.25, 15.95),
            (17.05, 18.75),
            (19.85, 21.6),
            (22.6, 24.25),
            (25.3, 27.0),
        )
    ],
    door=[(fx(11.55, 1.2), fx(13.25, 1.2), 0.05, 2.33)],
    wall=(225, 228, 232),
    frame=(235, 235, 235),
)
g = 2.3
o = 0.1
B = dict(
    w=4.62,
    h=7.7 + g,
    eave=dict(y0=7.7 + g, y1=8.15 + g, out=0.5, side=0.15),
    recess=0.12,
    bays=[(0.36 + o, 1.43 + o), (1.75 + o, 2.78 + o), (3.07 + o, 4.12 + o)],
    rows=[(0.75 + g, 2.45 + g), (3.12 + g, 4.97 + g), (5.53 + g, 7.2 + g)],
    bands=[(0 + g, 0.5 + g), (7.3 + g, 7.7 + g)],
    band_out=0.12,
    ground=[(0.5 + o, 2.85 + o, 0.05, g - 0.25)],
    door=[(3.45 + o, 4.1 + o, 0.05, g - 0.25)],
    wall=(120, 82, 68),
    frame=(225, 222, 205),
)


def mat(c):
    return PBRMaterial(baseColorFactor=[*c, 255], metallicFactor=0, roughnessFactor=0.9, doubleSided=True)


def box(x0, x1, y0, y1, z0, z1):
    return trimesh.creation.box(bounds=[(x0, y0, z0), (x1, y1, z1)])


def model(s, path):
    holes = [(a, b, c, d) for a, b in s["bays"] for c, d in s["rows"]] + s["ground"] + s["door"]
    X = sorted({0, s["w"], *[q for h in holes for q in h[:2]]})
    Y = sorted({0, s["h"], *[q for h in holes for q in h[2:]]})
    X = [x for x in X if 0 <= x <= s["w"]]
    Y = [y for y in Y if 0 <= y <= s["h"]]
    w = []
    for a, b in zip(X, X[1:], strict=False):
        for c, d in zip(Y, Y[1:], strict=False):
            m = ((a + b) / 2, (c + d) / 2)
            if (
                b - a > 1e-6
                and d - c > 1e-6
                and not any(h[0] < m[0] < h[1] and h[2] < m[1] < h[3] for h in holes)
            ):
                w.append(box(a, b, c, d, -0.45, 0))
    P = {"wall": (w, s["wall"])}
    r = s["recess"]
    gl = []
    fr = []
    for a, b in s["bays"]:
        for c, d in s["rows"]:
            gl.append(box(a, b, c, d, -r - 0.05, -r))
            fr += [
                box(a, a + 0.07, c, d, -r, -r + 0.04),
                box(b - 0.07, b, c, d, -r, -r + 0.04),
                box((a + b) / 2 - 0.04, (a + b) / 2 + 0.04, c, d, -r, -r + 0.04),
            ]
    P["windows"] = (gl, (60, 66, 72))
    P["window_frames"] = (fr, s["frame"])
    P["ground_openings"] = ([box(a, b, c, d, -r - 0.05, -r) for a, b, c, d in s["ground"]], (50, 52, 55))
    P["door"] = ([box(a, b, c, d, -r - 0.05, -r) for a, b, c, d in s["door"]], (82, 52, 42))
    P["floor_lines"] = (
        [box(0, s["w"], c, d, 0, s["band_out"]) for c, d in s["bands"]],
        tuple(min(255, v + 10) for v in s["frame"]),
    )
    e = s["eave"]
    P["eaves"] = ([box(-e["side"], s["w"] + e["side"], e["y0"], e["y1"], -0.4, e["out"])], (120, 112, 108))
    sc = trimesh.Scene()
    for n, (ms, c) in P.items():
        if ms:
            m = trimesh.util.concatenate(ms)
            m.apply_translation((s.get("dx", 0), 0, 0))
            m.visual = trimesh.visual.TextureVisuals(material=mat(c))
            sc.add_geometry(m, node_name=n, geom_name=n)
    sc.export(path)


def shift(s, d):
    t = copy.deepcopy(s)
    t["bays"] = [
        (max(0, a + d), min(s["w"], b + d)) for a, b in s["bays"] if a + d < s["w"] - 0.1 and b + d > 0.1
    ]
    return t


def variants(s, other):
    p = np.mean(np.diff([a for a, b in s["bays"]]))
    V = {"0": s, "1": shift(s, p), "2": shift(s, p / 2)}
    t = copy.deepcopy(s)
    n = len(s["rows"])
    y0 = s["rows"][0][0] - 0.15
    y1 = s["h"]
    H = y1 - y0
    f = n / (n + 1)
    hs = np.mean([d - c for c, d in s["rows"]]) * f
    t["rows"] = [
        (y0 + 0.15 * f + i * H / (n + 1), y0 + 0.15 * f + i * H / (n + 1) + hs) for i in range(n + 1)
    ]
    lows = [b for b in s["bands"] if b[0] < s["rows"][0][0]]
    tops = [b for b in s["bands"] if b[0] > s["rows"][-1][1]]
    inner = [b for b in s["bands"] if b not in lows and b not in tops]
    t["bands"] = (
        lows
        + tops
        + ([(y0 + i * H / (n + 1), y0 + i * H / (n + 1) + 0.13) for i in range(1, n + 1)] if inner else [])
    )
    V["3"] = t
    t = copy.deepcopy(s)
    n = len(s["bays"])
    w = np.mean([b - a for a, b in s["bays"]])
    c0 = np.mean(s["bays"][0])
    c1 = np.mean(s["bays"][-1])
    q = (c1 - c0 + p) / (n - 1)
    t["bays"] = [
        (c0 - p / 2 + q * (i + 0.5) - w / 2, c0 - p / 2 + q * (i + 0.5) + w / 2) for i in range(n - 1)
    ]
    V["4"] = t
    t = copy.deepcopy(s)
    W = s["w"]
    t["bays"] = [(W - b, W - a) for a, b in s["bays"]][::-1]
    for z in ("ground", "door"):
        t[z] = [(W - b, W - a, c, d) for a, b, c, d in s[z]]
    V["5"] = t

    def sc(s, fx, fy):
        t = copy.deepcopy(s)
        t["w"] *= fx
        t["h"] *= fy
        t["bays"] = [(a * fx, b * fx) for a, b in s["bays"]]
        for z in ("rows", "bands"):
            t[z] = [(c * fy, d * fy) for c, d in s[z]]
        for z in ("ground", "door"):
            t[z] = [(a * fx, b * fx, c * fy, d * fy) for a, b, c, d in s[z]]
        t["eave"]["y0"] *= fy
        t["eave"]["y1"] *= fy
        return t

    V["6"] = sc(s, 1, 1.08)
    V["7"] = sc(s, 1.08, 1.08)
    V["8"] = other
    t = copy.deepcopy(s)
    t["dx"] = 3.0
    V["9"] = t
    return V


la, lo = 45.779884, 4.841391
ka = 111320 * math.cos(math.radians(la))
P = {
    "A": dict(lat=la - 15.21 / 111200, lon=lo - 0.91 / ka, turn=math.degrees(math.atan2(-24.96, 11.62)) % 360)
}
la, lo = 52.378473, 4.892105
kb = 111320 * math.cos(math.radians(la))
u = np.array((3.75, -2.51)) / 4.513
q = np.array((-4.63, -3.15)) + u * -0.1 + np.array((-0.5562, -0.8310)) * 0.55
P["B"] = dict(lat=la + q[1] / 111200, lon=lo + q[0] / kb, turn=math.degrees(math.atan2(0.5562, 0.8310)))
if __name__ == "__main__":
    S = sys.argv[1] + "/"
    Path(S + "models").mkdir(parents=True, exist_ok=True)
    json.dump({k: {a: float(b) for a, b in v.items()} for k, v in P.items()}, open(S + "place.json", "w"))
    print(P)
    for n, s, t in (("A", A, B), ("B", B, A)):
        for v, m in variants(s, t).items():
            model(m, S + f"models/{n}{v}.glb")
