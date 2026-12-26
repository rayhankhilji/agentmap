"""glTF 2.0 binary: the one file every engine reads.

Output is right-handed, y up, metres, with +z towards the viewer of a wall. Parts that share geometry
become instances of one mesh. Every node says in `extras.agentmap` what it is and how it is known; the asset
lists the sources with their licences.
"""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import numpy as np

from agentmap.core import AgentMapError

from .geo import finish
from .scene import Material, Model

Y_UP = np.array([[1.0, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])  # local frame to glTF
_FLOAT, _U16, _U32 = 5126, 5123, 5125


def linear(c) -> list[float]:
    """sRGB 0 to 1 to linear light."""
    c = np.asarray(c, float)
    return [float(x) for x in np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)]


def _trs(m: np.ndarray) -> dict:
    """Translation, rotation and scale, which importers handle better than a matrix. Sheared parts keep it."""
    a, out = m[:3, :3], {}
    s = np.linalg.norm(a, axis=0)
    if np.linalg.det(a) < 0:
        s[0] = -s[0]
    r = a / np.where(s == 0, 1, s)
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-6):
        return {"matrix": [float(x) for x in m.T.reshape(-1)]}
    if np.abs(m[:3, 3]).max() > 0:
        out["translation"] = [float(x) for x in m[:3, 3]]
    # Largest component first keeps the square root away from zero.
    q = np.array(
        [
            1 + r[0, 0] - r[1, 1] - r[2, 2],
            1 - r[0, 0] + r[1, 1] - r[2, 2],
            1 - r[0, 0] - r[1, 1] + r[2, 2],
            1 + r[0, 0] + r[1, 1] + r[2, 2],
        ]
    )
    k = int(np.argmax(q))
    t = 2 * np.sqrt(q[k])
    x = np.empty(4)
    x[k] = t / 4
    if k == 3:
        x[:3] = [(r[2, 1] - r[1, 2]) / t, (r[0, 2] - r[2, 0]) / t, (r[1, 0] - r[0, 1]) / t]
    else:
        i, j, h = k, (k + 1) % 3, (k + 2) % 3
        x[j], x[h], x[3] = (r[j, i] + r[i, j]) / t, (r[h, i] + r[i, h]) / t, (r[h, j] - r[j, h]) / t
    x /= np.linalg.norm(x)
    if not np.allclose(x, [0, 0, 0, 1], atol=1e-9):
        out["rotation"] = [float(v) for v in x]
    if not np.allclose(s, 1, atol=1e-9):
        out["scale"] = [float(v) for v in s]
    return out


def image_bytes(source, *, limit: int | None = None) -> tuple[bytes, str]:
    """Encode a texture. PNG and JPEG files, or their bytes, pass through untouched unless larger than `limit`."""
    from PIL import Image

    if isinstance(source, (str, Path, bytes)):
        raw = source if isinstance(source, bytes) else Path(source).read_bytes()
        im = Image.open(io.BytesIO(raw))
        if im.format in ("PNG", "JPEG") and (limit is None or max(im.size) <= limit):
            return raw, f"image/{im.format.lower()}"
    else:
        im = Image.fromarray(np.asarray(source))
    if limit and max(im.size) > limit:
        im.thumbnail((limit, limit), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    if im.mode in ("RGBA", "LA", "P"):
        im.save(buf, "PNG", optimize=True)
        return buf.getvalue(), "image/png"
    im.convert("RGB").save(buf, "JPEG", quality=92, subsampling=0)
    return buf.getvalue(), "image/jpeg"


class _Writer:
    def __init__(self, texture_limit: int | None):
        self.limit = texture_limit
        self.blob = bytearray()
        self.doc: dict = {"accessors": [], "bufferViews": [], "meshes": [], "nodes": [], "materials": []}
        self.images: dict[int | str, int] = {}

    def view(self, data: bytes, target: int | None = None) -> int:
        self.blob += b"\0" * (-len(self.blob) % 4)
        v = {"buffer": 0, "byteOffset": len(self.blob), "byteLength": len(data)}
        if target:
            v["target"] = target
        self.blob += data
        self.doc["bufferViews"].append(v)
        return len(self.doc["bufferViews"]) - 1

    def accessor(self, a: np.ndarray, kind: str, component: int, target: int, bounds: bool = False) -> int:
        dtype = {_FLOAT: "<f4", _U16: "<u2", _U32: "<u4"}[component]
        a = np.ascontiguousarray(a, dtype)
        acc = {
            "bufferView": self.view(a.tobytes(), target),
            "componentType": component,
            "count": len(a),
            "type": kind,
        }
        if bounds:
            acc["min"], acc["max"] = a.min(0).tolist(), a.max(0).tolist()
        self.doc["accessors"].append(acc)
        return len(self.doc["accessors"]) - 1

    def texture(self, source) -> dict:
        key = str(source) if isinstance(source, (str, Path)) else id(source)
        if key not in self.images:
            data, mime = image_bytes(source, limit=self.limit)
            for k in ("images", "textures"):
                self.doc.setdefault(k, [])
            self.doc.setdefault(
                "samplers", [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]
            )
            self.doc["images"].append({"bufferView": self.view(data), "mimeType": mime})
            self.doc["textures"].append({"source": len(self.doc["images"]) - 1, "sampler": 0})
            self.images[key] = len(self.doc["textures"]) - 1
        return {"index": self.images[key]}

    def material(self, m: Material) -> int:
        white = m.texture is not None
        pbr = {
            "baseColorFactor": [*([1.0, 1.0, 1.0] if white else linear(m.color)), float(m.opacity)],
            "metallicFactor": float(m.metallic) if m.orm is None else 1.0,
            "roughnessFactor": float(m.roughness) if m.orm is None else 1.0,
        }
        out: dict = {"name": m.name, "pbrMetallicRoughness": pbr}
        if white:
            pbr["baseColorTexture"] = self.texture(m.texture)
        if m.orm is not None:
            pbr["metallicRoughnessTexture"] = self.texture(m.orm)
            out["occlusionTexture"] = self.texture(m.orm)
        if m.normal is not None:
            out["normalTexture"] = self.texture(m.normal)
        if any(m.emission):
            out["emissiveFactor"] = linear(m.emission)
        if m.cutout:
            out["alphaMode"], out["alphaCutoff"] = "MASK", 0.5
        elif m.opacity < 1:
            out["alphaMode"] = "BLEND"
        if m.two_sided:
            out["doubleSided"] = True
        if m.unlit:
            out["extensions"] = {"KHR_materials_unlit": {}}
            if "KHR_materials_unlit" not in self.doc.setdefault("extensionsUsed", []):
                self.doc["extensionsUsed"].append("KHR_materials_unlit")
        elif abs(m.reflect - 0.04) > 1e-6:
            root = min(max(m.reflect, 0.0), 0.9) ** 0.5
            out["extensions"] = {"KHR_materials_ior": {"ior": round((1 + root) / (1 - root), 4)}}
            if "KHR_materials_ior" not in self.doc.setdefault("extensionsUsed", []):
                self.doc["extensionsUsed"].append("KHR_materials_ior")
        info = m.fact.as_dict() if m.fact else {}
        if m.pictures:
            info["pixels_copied_from"] = list(m.pictures)
        if info:
            out["extras"] = {"agentmap": info}
        self.doc["materials"].append(out)
        return len(self.doc["materials"]) - 1


def glb(model: Model, *, texture_limit: int | None = 4096) -> bytes:
    """The model as one binary glTF file. Raises when the model has problems a reader would stumble over."""
    problems = model.check()
    if problems:
        raise AgentMapError("cannot export: " + "; ".join(problems[:8]))
    w = _Writer(texture_limit)
    mats: dict[str, int] = {}
    meshes: dict[int, int | None] = {}
    names: dict[str, int] = {}

    def unique(name: str) -> str:
        names[name] = n = names.get(name, -1) + 1
        return unique(f"{name}_{n:03d}") if n else name

    def mesh(node) -> int | None:
        key = (id(node.geo), node.up)
        if key in meshes:
            return meshes[key]
        turn = Y_UP[:3, :3] if node.up == "z" else np.eye(3)
        prims = []
        for name, part in sorted(node.geo.parts.items()):
            pos, nor, uv, idx = finish(part)
            if not len(idx):
                continue
            if name not in mats:
                mats[name] = w.material(model.materials[name])
            size = np.asarray(model.materials[name].size, float)
            comp = _U16 if len(pos) < 65535 else _U32
            attr = {
                "POSITION": w.accessor(pos @ turn.T, "VEC3", _FLOAT, 34962, True),
                "NORMAL": w.accessor(_unit(nor @ turn.T), "VEC3", _FLOAT, 34962),
            }
            m = model.materials[name]
            if m.normal is not None:
                attr["TANGENT"] = w.accessor(_tangents(pos, nor, uv, idx, turn), "VEC4", _FLOAT, 34962)
            if m.texture is not None or m.normal is not None or m.orm is not None:
                attr["TEXCOORD_0"] = w.accessor(uv / size * (1, -1), "VEC2", _FLOAT, 34962)
            prims.append(
                {
                    "attributes": attr,
                    "material": mats[name],
                    "indices": w.accessor(idx.reshape(-1), "SCALAR", comp, 34963),
                }
            )
        if prims:
            w.doc["meshes"].append({"name": node.name, "primitives": prims})
        meshes[key] = len(w.doc["meshes"]) - 1 if prims else None
        return meshes[key]

    def write(node, parent_basis, fact) -> int:
        basis = Y_UP if node.up == "z" else np.eye(4)
        out: dict = {"name": unique(node.name), **_trs(parent_basis @ node.matrix @ np.linalg.inv(basis))}
        index = len(w.doc["nodes"])
        w.doc["nodes"].append(out)
        info = dict(node.extra)
        if node.kind:
            info["kind"] = node.kind
        if node.fact and node.fact != fact:
            info.update(node.fact.as_dict())
        if info:
            out["extras"] = {"agentmap": info}
        if node.geo:
            m = mesh(node)
            if m is not None:
                out["mesh"] = m
        kids = [write(c, basis, node.fact or fact) for c in node.children]
        if kids:
            out["children"] = kids
        return index

    root = write(model.root, Y_UP, None)
    sources = {
        k: p.model_dump(mode="json", exclude_none=True, exclude_defaults=True)
        for k, p in model.sources.items()
    }
    copied = model.copied_pictures()
    credit = sorted({p.license.attribution or p.source for p in model.sources.values()})
    info: dict = {
        "sources": sources,
        # Pictures whose pixels are in the textures, apart from sources that were only measured or read.
        "pictures_copied": copied,
        "measured_or_read_only": sorted(set(sources) - {c["picture"] for c in copied}),
        "contains_share_alike_pixels": any(c["share_alike"] for c in copied),
        "evidence": "extras.agentmap on nodes and materials; inherited from the parent",
    }
    if model.frame:
        info["origin_wgs84"] = model.frame.origin.model_dump(exclude_none=True)
        info["axes"] = "x east, y up, -z north, metres"
    asset = {"version": "2.0", "generator": "agentmap forge", "extras": {"agentmap": info}}
    if credit:
        asset["copyright"] = "; ".join(credit)
    doc = {"asset": asset, "scene": 0, "scenes": [{"name": model.name, "nodes": [root]}]}
    doc.update({k: v for k, v in w.doc.items() if v})
    doc["buffers"] = [{"byteLength": len(w.blob)}]
    if not w.blob:
        raise AgentMapError(f"model {model.name!r} has no geometry")
    text = json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode()
    text += b" " * (-len(text) % 4)
    w.blob += b"\0" * (-len(w.blob) % 4)
    size = 12 + 8 + len(text) + 8 + len(w.blob)
    return b"".join(
        [
            struct.pack("<4sII", b"glTF", 2, size),
            struct.pack("<I4s", len(text), b"JSON"),
            text,
            struct.pack("<I4s", len(w.blob), b"BIN\0"),
            bytes(w.blob),
        ]
    )


def _tangents(pos, nor, uv, idx, turn) -> np.ndarray:
    """The direction in which u grows, per vertex: without it every program works out its own for a normal map.

    The fourth number is always 1 here or -1 where the picture is mirrored: v grows upwards in the kit."""
    p, q = pos[idx], uv[idx]
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    (u1, v1), (u2, v2) = (q[:, 1] - q[:, 0]).T, (q[:, 2] - q[:, 0]).T
    det = u1 * v2 - u2 * v1
    sign = np.where(det < 0, -1.0, 1.0)[:, None]
    along, across = (e1 * v2[:, None] - e2 * v1[:, None]) * sign, (e2 * u1[:, None] - e1 * u2[:, None]) * sign
    t, b = np.zeros_like(pos, float), np.zeros_like(pos, float)
    for k in range(3):
        np.add.at(t, idx[:, k], along)
        np.add.at(b, idx[:, k], across)
    t -= nor * (t * nor).sum(1, keepdims=True)
    lost = np.linalg.norm(t, axis=1) < 1e-9
    if lost.any():  # no direction from the picture: any along the surface will do
        axis = np.eye(3)[np.abs(nor[lost]).argmin(1)]
        t[lost] = np.cross(nor[lost], axis)
    side = np.where((np.cross(nor, t) * b).sum(1) < 0, -1.0, 1.0)
    return np.column_stack([_unit(t @ turn.T), side]).astype(np.float32)


def _unit(n: np.ndarray) -> np.ndarray:
    n = n.astype(np.float32)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def save_glb(model: Model, path: str | Path, **options) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(glb(model, **options))
    return path
