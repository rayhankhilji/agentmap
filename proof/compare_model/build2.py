"""The right models of the second test (houses C, D, E), measured by proof, and the eleven wrong ones made from each (see rule2.md).

uv run python proof/compare_model/build2.py <folder>

Measured on one street panorama per house: its attitude from line segments alone, then the wall straightened, in units of the
distance to the wall. The width of the outline gives the distance; the laser scan's eaves height agrees with it.
"""

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import trimesh
from build import box, mat


def house(d, left, base, bays, rows, **more):
    """From readings on the straightened wall to metres: d is the distance, left the wall's edge, base the street."""

    def x(v):
        return (v - left) * d

    def y(v):
        return (v - base) * d

    s = {
        "bays": [(x(a), x(b)) for a, b in bays],
        "rows": [(y(a), y(b)) for a, b in rows],
        "blind": 0,
        "sills": None,
        "fins": None,
    }
    s |= {"bands": [(y(a), y(b)) for a, b in more.pop("bands", [])], "boxes": []}
    for n in ("ground", "door"):
        s[n] = [(x(a), x(b), y(c), y(e)) for a, b, c, e in more.pop(n)]
    s["boxes"] = [(x(a), x(b), y(c), y(e), o) for a, b, c, e, o in more.pop("boxes", [])]
    # a part of the ground floor that stands further back: what was read there lies further away than the wall
    s["back"] = None
    if "back" in more:
        a, b, c, e, deep = more.pop("back")
        s["back"] = (x(a), x(b), y(c), y(e), deep)
        eye = (-left * d, -base * d)
        far = [
            tuple(v + (v - eye[i // 2]) * deep / d for i, v in enumerate(h))
            for h in s["ground"]
            if h[0] > x(a)
        ]
        s["ground"] = [h for h in s["ground"] if h[0] <= x(a)] + far
    return s | more


fin = [-2.388 + 0.2375 * i for i in range(20)]
C = house(
    6.21, -2.64, -0.41,
    [(a, b) for a, b in zip([-2.605] + [f + 0.02 for f in fin], [f - 0.02 for f in fin] + [2.335], strict=True)],
    [(v * 1.01, (v + 0.325) * 1.01) for v in (0.352, 0.86, 1.366, 1.873, 2.381, 2.889)],
    ground=[(a, b, -0.155, 0.115) for a, b in ((-2.6, -2.41), (-2.37, -2.17), (-2.13, -1.935), (-1.895, -1.695), (-1.655, -1.46), (-1.42, -1.22))]
    + [(a, b, -0.155, 0.155) for a, b in ((-1.17, -0.985), (-0.93, -0.75), (-0.7, -0.515), (-0.47, -0.275))]
    + [(a, b, -0.155, 0.08) for a, b in ((0.02, 0.19), (0.225, 0.385), (0.705, 0.84), (0.915, 1.04), (1.165, 1.29), (1.385, 1.495), (1.875, 1.965), (2.085, 2.17))],
    door=[(-0.225, -0.04, -0.34, 0.1)],
    back=(0.005, 2.335, -0.41, 0.165, 0.2),
    boxes=[(f - 0.02, f + 0.02, -0.41, 0.17, 0.07) for f in fin[:10]]
    + [(-2.64, -2.605, -0.41, 3.25, 0.07), (2.335, 2.39, -0.41, 3.25, 0.07), (0.055, 2.27, 0.1, 0.165, 0.2)]
    + [(-2.63, -1.24, 0.205, 0.325, 0.12), (-0.265, 1.2, 0.19, 0.305, 0.12)],
    w=31.73, h=23.0, eave=dict(y0=23.0, y1=23.25, out=0.45, side=0.2), recess=0.12, band_out=0.1,
    fins=(3.57, 22.7), wall=(150, 150, 152), frame=(150, 138, 120),
)  # fmt: skip
D = house(
    6.637, -1.045, -0.385,
    [(-0.964 + 0.3252 * i, -0.766 + 0.3252 * i) for i in range(9)],
    [(0.337, 0.803), (0.965, 1.409), (1.59, 2.014), (2.222, 2.592)],
    ground=[(a, b, -0.375, 0.155) for a, b in ((-0.975, -0.735), (-0.65, -0.41), (-0.33, -0.095), (-0.02, 0.235), (0.64, 0.87), (0.965, 1.195), (1.285, 1.52), (1.61, 1.845))],
    door=[(0.34, 0.52, -0.375, 0.11)],
    bands=[(0.225, 0.28)],
    w=20.11, h=20.05, eave=dict(y0=20.05, y1=20.55, out=0.49, side=0.3), recess=0.24, band_out=0.15,
    blind=2, sills=(0.24, 0.13), wall=(205, 192, 178), frame=(228, 226, 222),
)  # fmt: skip
E = house(
    4.42, -1.26, -0.455,
    [(-1.13, -0.815), (-0.7, -0.38)],
    [(0.398, 0.84), (0.968, 1.41), (1.532, 1.826)],
    ground=[(-1.17, -0.93, -0.265, 0.17), (-0.575, -0.345, -0.265, 0.17)],
    door=[(-0.865, -0.65, -0.42, 0.195)],
    bands=[(0.195, 0.262), (1.93, 1.985)],
    w=4.47, h=10.75, eave=dict(y0=10.75, y1=11.3, out=0.53, side=0.0), recess=0.12, band_out=0.12,
    sills=(0.08, 0.08), wall=(62, 60, 62), frame=(228, 226, 218),
)  # fmt: skip
HOUSES = {"C": C, "D": D, "E": E}
OTHER = {"C": D, "D": C, "E": C}
# left end of the front as seen from the street, right end: metres east and north of the first corner (OpenStreetMap outline)
FRONT = {
    "C": ((45.749719, 4.8755194), (0, 0), (-27.15, 16.42)),
    "D": ((45.7697337, 4.8523952), (0, 0), (2.62, -19.94)),
    "E": ((52.366613, 4.8957788), (0.45, -4.45), (0, 0)),
}
NAMES = [
    "right", "windows one bay to the right", "windows one bay to the left", "windows half a bay aside", "one floor added",
    "one floor removed", "one bay removed", "mirrored", "heights 8 % larger", "another house", "whole model 8 % larger",
    "moved 3 m along the street",
]  # fmt: skip


def place(k):
    (la, lo), a, b = FRONT[k]
    u = np.subtract(b, a) / math.dist(a, b)
    kx = 111320 * math.cos(math.radians(la))
    return {
        "lat": la + a[1] / 111200,
        "lon": lo + a[0] / kx,
        "turn": math.degrees(math.atan2(-u[1], u[0])) % 360,
    }


def model(s, path):
    r, w = s["recess"], s["w"]
    glass = [(a, b, c, d) for a, b in s["bays"][: len(s["bays"]) - s["blind"]] for c, d in s["rows"]]
    blind = (
        [(a, b, c, d) for a, b in s["bays"][len(s["bays"]) - s["blind"] :] for c, d in s["rows"]]
        if s["blind"]
        else []
    )
    back = [s["back"][:4]] if s["back"] else []
    behind = [h for h in s["ground"] if back and back[0][0] < h[0] < back[0][1]]
    holes = glass + blind + [h for h in s["ground"] if h not in behind] + s["door"] + back
    xs = [x for x in sorted({0, w, *[q for h in holes for q in h[:2]]}) if 0 <= x <= w]
    ys = [y for y in sorted({0, s["h"], *[q for h in holes for q in h[2:]]}) if 0 <= y <= s["h"]]
    wall = []
    for a, b in zip(xs, xs[1:], strict=False):
        for c, d in zip(ys, ys[1:], strict=False):
            m = ((a + b) / 2, (c + d) / 2)
            if (
                b - a > 1e-6
                and d - c > 1e-6
                and not any(h[0] < m[0] < h[1] and h[2] < m[1] < h[3] for h in holes)
            ):
                wall.append(box(a, b, c, d, -0.45, 0))
    wall += [box(a, b, c, d, -0.25, -0.2) for a, b, c, d in blind]
    if s["back"]:
        wall.append(box(*back[0], -s["back"][4] - 0.05, -s["back"][4]))
    frames = []
    for a, b, c, d in glass:
        frames += [box(a, a + 0.07, c, d, -r, -r + 0.04), box(b - 0.07, b, c, d, -r, -r + 0.04)]
        frames += [box((a + b) / 2 - 0.04, (a + b) / 2 + 0.04, c, d, -r, -r + 0.04)]
    trim = [box(0, w, c, d, 0, s["band_out"]) for c, d in s["bands"]] + [
        box(a, b, c, d, 0, o) for a, b, c, d, o in s["boxes"]
    ]
    if s["sills"]:
        high, out = s["sills"]
        trim += [
            box(max(0, a - 0.2), min(w, b + 0.2), c - high, c, 0, out)
            for a, b in s["bays"]
            for c, _ in s["rows"][1:]
        ]
    if s["fins"]:
        trim += [
            box(b, c, *s["fins"], 0, 0.07) for (_, b), (c, _) in zip(s["bays"], s["bays"][1:], strict=False)
        ]
    e = s["eave"]
    parts = {
        "wall": (wall, s["wall"]),
        "windows": ([box(*h, -r - 0.05, -r) for h in glass], (60, 66, 72)),
        "window_frames": (frames, s["frame"]),
        "ground_openings": (
            [
                box(*h, *((-s["back"][4], 0.01 - s["back"][4]) if h in behind else (-r - 0.05, -r)))
                for h in s["ground"]
            ],
            (50, 52, 55),
        ),
        "door": ([box(*h, -r - 0.05, -r) for h in s["door"]], (82, 52, 42)),
        "trim": (trim, tuple(min(255, v + 10) for v in s["frame"])),
        "eaves": ([box(-e["side"], w + e["side"], e["y0"], e["y1"], -0.4, e["out"])], (120, 112, 108)),
    }
    scene = trimesh.Scene()
    for name, (meshes, colour) in parts.items():
        if meshes:
            m = trimesh.util.concatenate(meshes)
            m.apply_translation((s.get("dx", 0), 0, 0))
            m.visual = trimesh.visual.TextureVisuals(material=mat(colour))
            scene.add_geometry(m, node_name=name, geom_name=name)
    scene.export(path)


def aside(s, d):
    t = copy.deepcopy(s)
    n = len(s["bays"]) - s["blind"]
    keep = [
        (max(0, a + d), min(s["w"], b + d), i >= n)
        for i, (a, b) in enumerate(s["bays"])
        if a + d < s["w"] - 0.1 and b + d > 0.1
    ]
    t["bays"] = [(a, b) for a, b, _ in keep]
    t["blind"] = sum(x for *_, x in keep)
    return t


def floors(s, n):
    """n floors of windows in the height of the old ones."""
    t = copy.deepcopy(s)
    old = len(s["rows"])
    low = s["rows"][0][0]
    step = (s["rows"][-1][0] - low) / (old - 1) * old / n
    high = float(np.mean([d - c for c, d in s["rows"]])) * min(1.0, old / n)
    t["rows"] = [(low + i * step, low + i * step + high) for i in range(n)]
    return t


def scaled(s, fx, fy):
    t = copy.deepcopy(s)
    t["w"] *= fx
    t["h"] *= fy
    t["bays"] = [(a * fx, b * fx) for a, b in s["bays"]]
    for z in ("rows", "bands"):
        t[z] = [(c * fy, d * fy) for c, d in s[z]]
    for z in ("ground", "door", "boxes"):
        t[z] = [(a * fx, b * fx, c * fy, d * fy, *o) for a, b, c, d, *o in s[z]]
    if s["back"]:
        a, b, c, d, deep = s["back"]
        t["back"] = (a * fx, b * fx, c * fy, d * fy, deep)
    if s["fins"]:
        t["fins"] = tuple(v * fy for v in s["fins"])
    t["eave"] |= {"y0": s["eave"]["y0"] * fy, "y1": s["eave"]["y1"] * fy}
    return t


def variants(s, other):
    p = float(np.mean(np.diff([a for a, _ in s["bays"]])))
    n, w = len(s["bays"]), s["w"]
    fewer = copy.deepcopy(s)
    first, last = float(np.mean(s["bays"][0])) - p / 2, float(np.mean(s["bays"][-1])) + p / 2
    q, half = (last - first) / (n - 1), float(np.mean([b - a for a, b in s["bays"]])) / 2
    fewer["bays"] = [(first + q * (i + 0.5) - half, first + q * (i + 0.5) + half) for i in range(n - 1)]
    mirrored = copy.deepcopy(s)
    mirrored["bays"] = [(w - b, w - a) for a, b in s["bays"]][::-1]
    for z in ("ground", "door", "boxes"):
        mirrored[z] = [(w - b, w - a, *o) for a, b, *o in s[z]]
    if s["back"]:
        a, b, *o = s["back"]
        mirrored["back"] = (w - b, w - a, *o)
    # the blind windows come first now: turn the order so that `model` still finds them at the end
    mirrored["bays"] = mirrored["bays"][s["blind"] :] + mirrored["bays"][: s["blind"]]
    rows = len(s["rows"])
    return [
        s, aside(s, p), aside(s, -p), aside(s, p / 2), floors(s, rows + 1), floors(s, rows - 1), fewer, mirrored,
        scaled(s, 1, 1.08), other, scaled(s, 1.08, 1.08), copy.deepcopy(s) | {"dx": 3.0},
    ]  # fmt: skip


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    (out / "place.json").write_text(json.dumps({k: place(k) for k in HOUSES}))
    for k, s in HOUSES.items():
        for i, v in enumerate(variants(s, OTHER[k])):
            model(v, str(out / f"{k}{i}.glb"))
