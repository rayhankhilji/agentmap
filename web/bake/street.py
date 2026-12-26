"""Turn the street file of `survey_place(photos=True)` into what web/street/ loads in a browser.

    AGENTMAP_HOME=WS agentmap survey_place --place "Rue Esquermoise, Lille" --size_m 240 --photos true --full > OUT.json
    python web/bake/street.py WS OUT.json web/demo/lille --typed "agentmap survey_place ..."

Nothing is added or retouched. Positions are rounded to 5 mm, pictures are made smaller (`far`) and kept at full size
(`near`); what the page says about a wall is copied from the file, its credits and the recorded call.
Needs numpy, Pillow and opencv.
"""

import argparse
import gzip
import io
import json
import re
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

STEP = 0.005  # metres
TILES = 4  # the ground picture is cut into TILES x TILES, so that only the part under foot is loaded sharp
MARGIN = 10.0  # metres that the picture from above reaches beyond the place
CELL = 0.5  # metres, of the grid that says where one can walk
HIDDEN = 112, 110, 106  # what forge/above.py paints where a leaning house hides the ground: not photographed

ap = argparse.ArgumentParser()
ap.add_argument("workspace", type=Path)
ap.add_argument("reply", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--typed", required=True, help="the command as it was typed")
a = ap.parse_args()

reply = json.loads(a.reply.read_text())
file = a.workspace / "files/forge" / f"{reply['scene_id']}.glb"
raw = file.read_bytes()
n = struct.unpack("<I", raw[12:16])[0]
G, B = json.loads(raw[20 : 20 + n]), raw[28 + n :]
KIND = {5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDE = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}


def read(i):
    x = G["accessors"][i]
    v = G["bufferViews"][x["bufferView"]]
    at = v.get("byteOffset", 0) + x.get("byteOffset", 0)
    assert "byteStride" not in v
    return np.frombuffer(B, KIND[x["componentType"]], x["count"] * WIDE[x["type"]], at).reshape(-1, WIDE[x["type"]])


def picture(material):
    image = G["images"][G["textures"][material["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]]
    v = G["bufferViews"][image["bufferView"]]
    return Image.open(io.BytesIO(B[v["byteOffset"] :][: v["byteLength"]])).convert("RGB")


def unwrapped(uv):
    """Repeating pictures may be addressed a whole width further on; bring that back to 0 to 1."""
    uv = uv - np.floor(uv.min(0) + 1e-4)
    assert uv.max() < 1.001, uv.max(0)
    return uv


def parts(node):
    move, size = np.array(node.get("translation", (0, 0, 0))), np.array(node.get("scale", (1, 1, 1)))
    assert "rotation" not in node and "matrix" not in node
    for p in G["meshes"][node["mesh"]]["primitives"]:
        uv = p["attributes"].get("TEXCOORD_0")
        yield (
            G["materials"][p["material"]],
            read(p["attributes"]["POSITION"]) * size + move,
            unwrapped(read(uv)) if uv is not None else None,
            read(p["indices"]).ravel(),
        )


class Pile:
    """Triangles of one look, welded, as whole numbers."""

    def __init__(self):
        self.rows, self.index, self.count = [], [], 0

    def add(self, xyz, uv, index, tag):
        q = np.round(xyz / STEP).astype(np.int64)
        assert np.abs(q).max() < 32768
        t = np.zeros((len(q), 2), np.int64) if uv is None else np.round(np.clip(uv, 0, 1) * 65535).astype(np.int64)
        self.rows.append(np.column_stack([q, t, np.full(len(q), tag)]))
        self.index.append(index.astype(np.int64) + self.count)
        self.count += len(q)

    def arrays(self):
        rows, first, back = np.unique(np.vstack(self.rows), axis=0, return_index=True, return_inverse=True)
        order = np.argsort(first)  # as they came: neighbours stay neighbours, which packs well
        rows, back = rows[order], np.argsort(order)[back.ravel()]
        f = back[np.concatenate(self.index)].reshape(-1, 3)
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
        used, f = np.unique(f, return_inverse=True)
        return rows[used], f.reshape(-1, 3)


root = G["nodes"][G["scenes"][0]["nodes"][0]]
groups = {G["nodes"][i]["name"]: G["nodes"][i] for i in root["children"]}
nodes = lambda k: [G["nodes"][i] for i in groups[k].get("children", [])]  # noqa: E731
about = lambda x: x["extras"]["agentmap"]  # noqa: E731

piles, buildings, fronts, pics = {}, [], [], {}
half = reply["size_m"] / 2
cells = round(2 * half / CELL)
solid = np.zeros((cells, cells), np.uint8)

for x in [groups["terrain"], *nodes("streets")]:
    for m, xyz, uv, index in parts(x):
        pics["ground"] = m
        assert np.abs(uv - (xyz[:, [0, 2]] + half + MARGIN) / (2 * (half + MARGIN))).max() < 1e-3
        f = index.reshape(-1, 3)
        c = np.clip((uv[f].mean(1) * TILES).astype(int), 0, TILES - 1)
        for t in range(TILES * TILES):
            mine = f[(c[:, 1] * TILES + c[:, 0]) == t]
            if len(mine):
                piles.setdefault(f"ground{t}", Pile()).add(xyz, uv, mine.ravel(), 0)

for x in nodes("buildings"):
    e = about(x)
    here = len(buildings)
    buildings.append({k: e[k] for k in ("id", "name", "height_m", "height_error_m", "evidence", "roof", "front", "note") if e.get(k) is not None})
    for m, xyz, uv, index in parts(x):
        if uv is not None:
            pics["roofs"] = m
        piles.setdefault("roofs" if uv is not None else m["name"], Pile()).add(xyz, uv, index, here)
        q = np.round((xyz[:, [0, 2]] + half) / CELL * 16 - 8).astype(np.int32)
        for t in index.reshape(-1, 3):
            cv2.fillConvexPoly(solid, q[t], 1, shift=4)

for k, x in enumerate(nodes("trees")):
    for m, xyz, _, index in parts(x):
        piles.setdefault(m["name"], Pile()).add(xyz, None, index, k)

sources = G["asset"]["extras"]["agentmap"]["sources"]
for x in nodes("fronts"):
    e = about(x)
    for m, xyz, uv, index in parts(x):
        name = m["name"]
        pics[name] = m
        piles.setdefault(name, Pile()).add(xyz, uv, index, e["number"])
        pts = xyz[np.unique(index)]
        e["middle"] = [round(float(v), 2) for v in (pts.min(0) + pts.max(0)) / 2]
    e["name"] = name
    e["photographs"] = [
        dict(taken=s.get("captured_at"), url=s["url"], credit=s["license"]["attribution"], license=s["license"]["id"], license_url=s["license"]["url"], source=s["source"])
        for s in (sources[i] for i in e["sources"])
    ]  # fmt: skip
    fronts.append(e)

# The fronts that stayed plain stand only in the credits, each with its reason.
credits = (file.parent / f"{reply['scene_id']}.credits.txt").read_text()
row = re.compile(r"^front (\d+), (\w+), ([\d.]+) m wide, building (\S+): plain; (.+)$", re.M)
plain = [dict(number=int(k), side=s, width_m=float(w), building=b, why=y) for k, s, w, b, y in row.findall(credits)]

a.out.mkdir(parents=True, exist_ok=True)
for old in a.out.glob("*"):
    if old.suffix in (".webp", ".gz", ".json", ".txt"):
        old.unlink()

blob, layout, tiles = bytearray(), {}, {}


def packed(x):
    """Column by column, each number less the one before it (mod 65536)."""
    return np.diff(x.astype(np.int64), axis=0, prepend=0).T.astype("<u2")


def put(x):
    while len(blob) % 4:
        blob.append(0)
    at = len(blob)
    blob.extend(np.ascontiguousarray(x).tobytes())
    return [at, int(x.size)]


for name, p in piles.items():
    rows, f = p.arrays()
    assert len(rows) < 65536
    ground = name.startswith("ground")
    layout[name] = dict(
        n=len(rows), at=put(packed(rows[:, :3])), uv=None if ground else put(packed(rows[:, 3:5])),
        tag=put(packed(rows[:, 5:])), index=put(packed(f.reshape(-1, 1))),
    )  # fmt: skip
    if ground:
        uv = rows[:, 3:5][np.unique(f)] / 65535
        tiles[name] = [*uv.min(0), *uv.max(0)]

# Height of the ground, from the corners of the terrain mesh.
_, xyz, _, index = next(parts(groups["terrain"]))
xs = np.unique(np.round(xyz[:, 0], 3))
side = len(xs)
high = np.full((side, side), np.nan)
high[np.searchsorted(xs, np.round(xyz[:, 2], 3)), np.searchsorted(xs, np.round(xyz[:, 0], 3))] = xyz[:, 1]
assert np.isfinite(high).all() and np.allclose(np.diff(xs), xs[1] - xs[0], atol=0.01)
solid = cv2.dilate(solid, np.ones((2, 2), np.uint8))
floor = dict(half=half, side=side, high=put(packed(np.round(high / STEP).reshape(-1, 1))), cells=cells, solid=put(np.packbits(solid)))

(a.out / "street.bin.gz").write_bytes(gzip.compress(bytes(blob), 9, mtime=0))


def save(im, name, scale, quality):
    if scale < 1:
        im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.LANCZOS)
    im.save(a.out / f"{name}.webp", quality=quality, method=4)


def painted(im, name):
    """Where the tool painted plain grey because a leaning house hid it: one flat colour, unlike any photograph."""
    near = np.abs(cv2.blur(np.asarray(im).astype(np.float32), (3, 3)) - HIDDEN).max(2) < 5
    mask = cv2.morphologyEx(near.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9)))
    print(name, f"{mask.mean():.1%} painted plain")
    Image.fromarray(mask * 255).resize((2048, 2048), Image.BILINEAR).save(a.out / f"{name}-plain.webp", quality=50, method=4)


def bake(name):
    im = picture(pics[name])
    if name == "ground":
        save(im, "ground-far", 0.45, 58)
        painted(im, "ground")
        for t, (u0, v0, u1, v1) in tiles.items():
            box = [int(u0 * im.width), int(v0 * im.height), int(np.ceil(u1 * im.width)), int(np.ceil(v1 * im.height))]
            im.crop(box).save(a.out / f"{t}-near.webp", quality=72, method=4)
            tiles[t] = [box[0] / im.width, box[1] / im.height, box[2] / im.width, box[3] / im.height]
    elif name == "roofs":
        save(im, "roofs-far", 0.35, 52)
        save(im, "roofs-near", 0.5 if im.width > 3000 else 1, 72)
        painted(im, "roofs")
    else:
        save(im, f"{name}-far", 0.5, 66)
        save(im, f"{name}-near", 1, 80)


with ThreadPoolExecutor(4) as pool:
    list(pool.map(bake, pics))

calls = (a.workspace / "records/calls.jsonl").read_text().splitlines()
line = [s for s in calls if json.loads(s)["result"].get("scene_id") == reply["scene_id"]][-1]
scene = json.loads((a.workspace / "files/ground" / reply["scene_id"] / "scene.json").read_text())
name = G["scenes"][0]["name"]
lines = [[[round(x, 2), round(-y, 2)] for x, y, *_ in r["line"]] for r in scene["roads"] if r["name"] == name]
over = next(s["license"] for k, s in sources.items() if k.startswith("above:"))
keep = ("place_taken_for", "size_m", "center", "model_placed", "counts", "building_heights", "median_height_error_m", "licenses", "share_alike")
(a.out / "street.json").write_text(
    json.dumps(
        dict(
            name=name, typed=a.typed, recorded=json.loads(line), recorded_line=line, reply={k: reply[k] for k in keep}, file_bytes=len(raw), step=STEP,
            layout=layout, tiles=tiles, floor=floor, line=lines, fronts=fronts, plain=plain, buildings=buildings,
            above=about(root)["from_above"] | dict(license=over["id"], credit=over["attribution"]),
        ),
        ensure_ascii=False, separators=(",", ":"),
    )
)  # fmt: skip
(a.out / "CREDITS.txt").write_text(credits)
far = sum(p.stat().st_size for p in a.out.iterdir() if "-near" not in p.name)
print(f"first load {far / 1e6:.2f} MB, all {sum(p.stat().st_size for p in a.out.iterdir()) / 1e6:.2f} MB")
