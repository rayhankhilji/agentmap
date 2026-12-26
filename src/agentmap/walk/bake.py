"""From the 3D file of a place to small numbers and pictures that a phone can load.

Positions are rounded to `STEP`; every picture is kept twice, small for the first view (`far`) and full for what is near
(`near`). What the page says about a wall is copied from the file and its credits.
"""

from __future__ import annotations

import gzip
import io
import json
import re
import struct
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageFilter

from agentmap.core import AgentMapError

STEP = 0.005  # metres, or coarser where the place is too wide for it
TILES = 4  # the ground picture is cut into TILES x TILES, so that only the part under foot is loaded sharp
CELL = 0.5  # metres, of the grid that says where one can walk
HIDDEN = 112, 110, 106  # what forge/above.py paints where a leaning house hides the ground: not photographed
KIND = {5121: "<u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDE = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}
PLAIN = re.compile(r"^front (\d+), (\w+), ([\d.]+) m wide, building (\S+): plain; (.+)$", re.M)


class File:
    """What is needed of a GLB as forge writes it."""

    def __init__(self, raw: bytes):
        if raw[:4] != b"glTF":
            raise AgentMapError("the page is made from a .glb file, and this is none")
        n = struct.unpack("<I", raw[12:16])[0]
        self.json, self.data = json.loads(raw[20 : 20 + n]), memoryview(raw)[28 + n :]
        self.nodes = self.json["nodes"]
        self.root = self.nodes[self.json["scenes"][0]["nodes"][0]]
        self.name = self.json["scenes"][0].get("name") or ""
        self.groups = {self.nodes[i]["name"]: self.nodes[i] for i in self.root.get("children", [])}
        self.sources = about(self.json["asset"]).get("sources", {})
        if "terrain" not in self.groups:
            raise AgentMapError(
                "the page needs a surveyed place with its ground: make the file with survey_place"
            )

    def inside(self, group: str) -> list[dict]:
        return [self.nodes[i] for i in self.groups.get(group, {}).get("children", [])]

    def _read(self, i: int) -> np.ndarray:
        x = self.json["accessors"][i]
        view, wide = self.json["bufferViews"][x["bufferView"]], WIDE[x["type"]]
        at = view.get("byteOffset", 0) + x.get("byteOffset", 0)
        return np.frombuffer(self.data, KIND[x["componentType"]], x["count"] * wide, at).reshape(-1, wide)

    def parts(self, node: dict):
        """Material, positions, picture coordinates or None, and corners of each part."""
        if "mesh" not in node:
            return
        move, size = np.array(node.get("translation", (0, 0, 0))), np.array(node.get("scale", (1, 1, 1)))
        for p in self.json["meshes"][node["mesh"]]["primitives"]:
            m, uv = self.json["materials"][p["material"]], p["attributes"].get("TEXCOORD_0")
            painted = uv is not None and "baseColorTexture" in m.get("pbrMetallicRoughness", {})
            yield (
                m,
                self._read(p["attributes"]["POSITION"]) * size + move,
                _unwrapped(self._read(uv)) if painted else None,
                self._read(p["indices"]).ravel(),
            )

    def picture(self, material: dict) -> Image.Image:
        texture = self.json["textures"][material["pbrMetallicRoughness"]["baseColorTexture"]["index"]]
        view = self.json["bufferViews"][self.json["images"][texture["source"]]["bufferView"]]
        at = view.get("byteOffset", 0)
        return Image.open(io.BytesIO(self.data[at : at + view["byteLength"]])).convert("RGB")


def about(x: dict) -> dict:
    return x.get("extras", {}).get("agentmap", {})


def _unwrapped(uv: np.ndarray) -> np.ndarray:
    """Repeating pictures may be addressed a whole width further on; bring that back to 0 to 1."""
    return uv - np.floor(uv.min(0) + 1e-4)


class _Pile:
    """Triangles of one look, welded, as whole numbers."""

    def __init__(self):
        self.rows, self.index, self.count = [], [], 0

    def add(self, xyz, uv, index, tag: int, step: float) -> None:
        q = np.round(xyz / step).astype(np.int64)
        t = np.zeros((len(q), 2), np.int64)
        if uv is not None:
            t = np.round(np.clip(uv, 0, 1) * 65535).astype(np.int64)
        self.rows.append(np.column_stack([q, t, np.full(len(q), tag)]))
        self.index.append(index.astype(np.int64) + self.count)
        self.count += len(q)

    def pieces(self):
        """Corners and triangles, in pieces of fewer than 65536 corners."""
        rows, first, back = np.unique(np.vstack(self.rows), axis=0, return_index=True, return_inverse=True)
        order = np.argsort(first)  # as they came: neighbours stay neighbours, which packs well
        rows, back = rows[order], np.argsort(order)[back.ravel()]
        f = back[np.concatenate(self.index)].reshape(-1, 3)
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
        for part in np.array_split(f, 1 + 3 * len(f) // 65535) if len(rows) > 65535 else [f]:
            if len(part):
                used, corner = np.unique(part, return_inverse=True)
                yield rows[used], corner.reshape(-1, 3)


class _Numbers:
    """One block of bytes. Columns are stored one after another, each number less the one before it."""

    def __init__(self):
        self.bytes = bytearray()

    def raw(self, x: np.ndarray) -> list[int]:
        self.bytes.extend(b"\0" * (-len(self.bytes) % 4))
        at = len(self.bytes)
        self.bytes.extend(np.ascontiguousarray(x).tobytes())
        return [at, int(x.size)]

    def packed(self, x: np.ndarray) -> list[int]:
        return self.raw(np.diff(x.astype(np.int64), axis=0, prepend=0).T.astype("<u2"))


def bake(raw: bytes, *, credits: str = "", lines: list | None = None) -> tuple[dict, dict[str, bytes]]:
    """What the page knows, and its files by name. `lines` are the centre lines of the street as (east, north)."""
    try:
        import cv2
    except ImportError as e:
        raise AgentMapError("the page needs the walk extra: pip install 'agentmap[walk]'") from e

    g = File(raw)
    piles: dict[str, _Pile] = {}
    pictures: dict[str, dict] = {}
    tones: dict[str, list[float]] = {}

    def pile(name: str) -> _Pile:
        return piles.setdefault(name, _Pile())

    _, corners, _, _ = next(g.parts(g.groups["terrain"]))
    half = float(np.abs(corners[:, [0, 2]]).max())
    farthest = max(
        float(np.abs(xyz).max())
        for group in ("terrain", *g.groups)
        for x in ([g.groups[group]] if group == "terrain" else g.inside(group))
        for _, xyz, _, _ in g.parts(x)
    )
    step = max(STEP, round(farthest / 32000 + 0.0005, 3))

    wide = None  # of the picture on the ground, in metres
    for x in [g.groups["terrain"], *g.inside("streets")]:
        for m, xyz, uv, index in g.parts(x):
            if uv is None:
                tones[m["name"]] = m["pbrMetallicRoughness"].get("baseColorFactor", [0.5] * 3)[:3]
                pile(m["name"]).add(xyz, None, index, 0, step)
                continue
            if wide is None:
                pictures["ground"] = m
                wide = float(np.ptp(xyz[:, 0]) / max(np.ptp(uv[:, 0]), 1e-6))
            uv = xyz[:, [0, 2]] / wide + 0.5
            f = index.reshape(-1, 3)
            c = np.clip((uv[f].mean(1) * TILES).astype(int), 0, TILES - 1)
            tile = c[:, 1] * TILES + c[:, 0]
            for t in np.unique(tile):
                pile(f"ground{t}").add(xyz, uv, f[tile == t].ravel(), 0, step)

    cells = round(2 * half / CELL)
    solid = np.zeros((cells, cells), np.uint8)
    buildings, known = [], Counter()
    keep = "id", "name", "height_m", "height_error_m", "evidence", "roof"
    for x in g.inside("buildings"):
        e = about(x)
        known[e.get("evidence", "unknown")] += 1
        for m, xyz, uv, index in g.parts(x):
            name = "roofs" if uv is not None else m["name"]
            if uv is not None:
                pictures["roofs"] = m
            pile(name).add(xyz, uv, index, len(buildings), step)
            q = np.round((xyz[:, [0, 2]] + half) / CELL * 16 - 8).astype(np.int32)
            for t in index.reshape(-1, 3):
                cv2.fillConvexPoly(solid, q[t], 1, shift=4)
        buildings.append({k: e[k] for k in keep if e.get(k) is not None})
    solid = cv2.dilate(solid, np.ones((2, 2), np.uint8))
    for k, x in enumerate(g.inside("trees")):
        for m, xyz, _, index in g.parts(x):
            pile(m["name"]).add(xyz, None, index, k, step)

    pieces = []
    for x in g.inside("paving"):  # the street's ground from its panoramas, in textures of its own
        for m, xyz, uv, index in g.parts(x):
            if uv is not None:
                pictures[m["name"]] = m
                mid = (xyz.min(0) + xyz.max(0)) / 2
                pieces.append(
                    {"at": [round(float(v), 1) for v in mid[[0, 2]]], "detail": _detail(g.picture(m))}
                )
            pile(m["name"]).add(xyz, uv, index, 0, step)

    fronts = []
    for x in g.inside("fronts"):
        e = dict(about(x))
        for m, xyz, uv, index in g.parts(x):
            e["name"] = m["name"]
            pictures[e["name"]] = m
            pile(e["name"]).add(xyz, uv, index, e["number"], step)
        e["photographs"] = [_source(g.sources[i]) for i in e.pop("sources", []) if i in g.sources]
        fronts.append(e)
    plain = [
        dict(number=int(k), side=s, width_m=float(w), building=b, why=y)
        for k, s, w, b, y in PLAIN.findall(credits)
    ]

    numbers, layout, tiles = _Numbers(), {}, {}
    for name, p in piles.items():
        for k, (rows, f) in enumerate(p.pieces()):
            ground = re.fullmatch(r"ground\d+", name)
            layout[f"{name}#{k}" if k else name] = dict(
                n=len(rows), at=numbers.packed(rows[:, :3]), index=numbers.packed(f.reshape(-1, 1)),
                uv=numbers.packed(rows[:, 3:5]) if name in pictures else None, tag=numbers.packed(rows[:, 5:]),
            )  # fmt: skip
            if ground:
                low, high = rows[:, 3:5].min(0) / 65535, rows[:, 3:5].max(0) / 65535
                a, b = tiles.get(name, (low, high))
                tiles[name] = np.minimum(a, low), np.maximum(b, high)

    axis = np.unique(np.round(corners[:, 0], 3))
    axis = axis[np.r_[True, np.diff(axis) > 0.01]]
    high = np.zeros((len(axis), len(axis)))
    i, j = (np.abs(corners[:, k, None] - axis).argmin(1) for k in (2, 0))
    high[i, j] = corners[:, 1]
    floor = dict(
        half=half, side=len(axis), high=numbers.packed(np.round(high / step).reshape(-1, 1)), cells=cells,
        solid=numbers.raw(np.packbits(solid)),
    )  # fmt: skip

    files = {"numbers.gz": gzip.compress(bytes(numbers.bytes), 9, mtime=0)}
    boxes: dict[str, list[float]] = {}

    def draw(name: str) -> None:
        im = g.picture(pictures[name])
        if name == "ground":
            files["ground-far"] = _webp(im, 0.45, 58)
            files["ground-plain"] = _webp(_hidden(im), 1, 50)
            for t, (low, up) in tiles.items():
                box = [int(low[0] * im.width), int(low[1] * im.height), int(np.ceil(up[0] * im.width)), int(np.ceil(up[1] * im.height))]  # fmt: skip
                box = [box[0], box[1], max(box[2], box[0] + 1), max(box[3], box[1] + 1)]
                files[f"{t}-near"] = _webp(im.crop(box), 1, 72)
                boxes[t] = [box[0] / im.width, box[1] / im.height, box[2] / im.width, box[3] / im.height]
        elif name == "roofs":
            files["roofs-far"] = _webp(im, 0.35, 52)
            files["roofs-near"] = _webp(im, min(1.0, 2048 / max(im.size)), 72)
        elif name.startswith("paving"):
            files[f"{name}-far"] = _webp(im, 0.5, 70)
            files[f"{name}-near"] = _webp(
                im, 1, 92
            )  # stones differ little from their joints: less would smear them
        else:
            files[f"{name}-far"] = _webp(im, 0.5, 66)
            files[f"{name}-near"] = _webp(im, 1, 80)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(draw, pictures))

    above = about(g.root).get("from_above") or {}
    if pictures.keys() & {"ground", "roofs"}:
        keys = about(pictures.get("ground") or pictures["roofs"]).get("sources", [])
        above = above | dict(photographs=[_source(g.sources[k]) for k in keys if k in g.sources])
    else:
        above = None
    paved = about(g.root).get("paving") or {}
    paved = {k: paved.get(k) for k in ("length_m", "pictures", "off_cm")} if pieces else None
    if paved:
        paved["pieces"] = pieces
    return dict(
        paving=paved, name=g.name, step=step, layout=layout, tones=tones, wide=wide, tiles=boxes, floor=floor, fronts=fronts,
        line=[[[round(x, 2), round(-y, 2)] for x, y, *_ in line] for line in lines or []], plain=plain, above=above,
        buildings=buildings, known=dict(known), trees=len(g.inside("trees")), sources=_sources(g.sources), file_bytes=len(raw),
    ), files  # fmt: skip


def _source(s: dict) -> dict:
    x = s.get("license") or {}
    return dict(
        taken=s.get("captured_at"), url=s.get("url"), credit=x.get("attribution") or s["source"],
        license=x.get("id") or "licence unknown", license_url=x.get("url"),
    )  # fmt: skip


def _sources(sources: dict) -> list[dict]:
    """Every credit of the file once, with its licence."""
    out = {}
    for s in sources.values():
        x = _source(s)
        share = bool((s.get("license") or {}).get("share_alike"))
        out.setdefault((x["license"], x["credit"]), dict(license=x["license"], license_url=x["license_url"], credit=x["credit"], share_alike=share))  # fmt: skip
    return [out[k] for k in sorted(out)]


def _detail(im: Image.Image) -> float:
    """How much fine structure the middle of a picture has: grey levels, after what is broader than a joint is taken off."""
    grey = im.convert("L").crop((0, im.height // 3, im.width, im.height * 2 // 3))
    fine = np.asarray(grey, float) - np.asarray(grey.filter(ImageFilter.GaussianBlur(3)), float)
    return round(float(fine.std()), 1)


def _webp(im: Image.Image, scale: float, quality: int) -> bytes:
    if scale < 1:
        size = max(1, round(im.width * scale)), max(1, round(im.height * scale))
        im = im.resize(size, Image.LANCZOS)
    out = io.BytesIO()
    im.save(out, "WEBP", quality=quality, method=4)
    return out.getvalue()


def _hidden(im: Image.Image) -> Image.Image:
    """White where the ground was painted plain because a leaning house hid it."""
    import cv2

    even = cv2.blur(np.asarray(im), (3, 3))
    mask = cv2.inRange(even, tuple(c - 4 for c in HIDDEN), tuple(c + 4 for c in HIDDEN))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    side = min(1024, *im.size)
    return Image.fromarray(cv2.resize(mask, (side, side), interpolation=cv2.INTER_AREA))
