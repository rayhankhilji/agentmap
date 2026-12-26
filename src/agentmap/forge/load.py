"""Read a binary glTF from any program into a `Model`, so that it can be rendered and compared like our own."""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import numpy as np

from agentmap.core import AgentMapError, Evidence, Frame, LatLon, Provenance

from .geo import Geo, Part
from .glb import Y_UP
from .scene import Fact, Material, Model, Node

_TYPE = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
_READ = {"KHR_mesh_quantization", "KHR_texture_transform", "EXT_mesh_gpu_instancing", "KHR_materials_unlit"}
_FATAL = ("KHR_draco_mesh_compression", "EXT_meshopt_compression", "KHR_meshopt_compression")


def _srgb(c) -> tuple[float, float, float]:
    c = np.clip(np.asarray(c[:3], float), 0, 1)
    c = np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
    return tuple(map(float, c))


def _matrix(n: dict) -> np.ndarray:
    if "matrix" in n:
        return np.array(n["matrix"], float).reshape(4, 4).T
    return _trs(n.get("translation", (0, 0, 0)), n.get("rotation", (0, 0, 0, 1)), n.get("scale", (1, 1, 1)))


def _trs(t, q, s) -> np.ndarray:
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    m = np.eye(4)
    m[:3, :3] = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    ) * np.asarray(s, float)
    m[:3, 3] = t
    return m


class _Reader:
    def __init__(self, raw: bytes, name: str):
        if raw[:4] != b"glTF" or len(raw) < 20 or struct.unpack("<I", raw[4:8])[0] != 2:
            raise AgentMapError(f"{name} is not a binary glTF 2.0 file (.glb)")
        self.doc, self.blob, at = {}, b"", 12
        try:
            while at + 8 <= len(raw):
                size, kind = struct.unpack("<I4s", raw[at : at + 8])
                body = raw[at + 8 : at + 8 + size]
                if kind == b"JSON":
                    self.doc = json.loads(body)
                elif kind == b"BIN\0" and not self.blob:
                    self.blob = body
                at += 8 + size
        except ValueError as e:
            raise AgentMapError(f"{name} is damaged: {e}") from e
        needs = set(self.doc.get("extensionsRequired", []))
        packed = sorted(needs & set(_FATAL))
        if packed:
            raise AgentMapError(f"{name} is compressed with {', '.join(packed)}; export it uncompressed")
        self.unread = sorted(needs - _READ)

    def view(self, index: int) -> bytes:
        v = self.doc["bufferViews"][index]
        if v["buffer"] != 0 or "uri" in self.doc["buffers"][0]:
            raise AgentMapError("the file keeps geometry in separate files; export it as one .glb")
        a = v.get("byteOffset", 0)
        return self.blob[a : a + v["byteLength"]]

    def array(self, index: int) -> np.ndarray:
        a = self.doc["accessors"][index]
        kind, width, n = np.dtype(_TYPE[a["componentType"]]), _WIDTH[a["type"]], a["count"]
        if "bufferView" in a:
            data, off = self.view(a["bufferView"]), a.get("byteOffset", 0)
            step = self.doc["bufferViews"][a["bufferView"]].get("byteStride") or kind.itemsize * width
            out = np.ndarray((n, width), kind, data, off, (step, kind.itemsize)).copy()
        else:
            out = np.zeros((n, width), kind)
        if "sparse" in a:
            s = a["sparse"]
            i, w = s["indices"], s["values"]
            at = np.frombuffer(
                self.view(i["bufferView"]), _TYPE[i["componentType"]], s["count"], i.get("byteOffset", 0)
            )
            new = np.frombuffer(self.view(w["bufferView"]), kind, s["count"] * width, w.get("byteOffset", 0))
            out[at] = new.reshape(-1, width)
        if a.get("normalized"):
            return np.maximum(out / np.iinfo(kind).max, -1.0)
        return out

    def image(self, texture: int) -> np.ndarray | None:
        from PIL import Image

        t = self.doc["textures"][texture]
        source = t.get("source", t.get("extensions", {}).get("EXT_texture_webp", {}).get("source"))
        image = self.doc["images"][source] if source is not None else {}
        if "bufferView" not in image:
            return None
        im = Image.open(io.BytesIO(self.view(image["bufferView"])))
        return np.asarray(im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB"))


def _keys(m: dict) -> tuple[str, ...]:
    info = (m.get("extras") or {}).get("agentmap") or {}
    return tuple(str(k) for k in info.get("pixels_copied_from", ()))


def _fact(info: dict | None) -> Fact | None:
    """How a part or material is known, as files of this kit state it."""
    info = info or {}
    if info.get("evidence") not in list(Evidence):
        return None
    error = info.get("error_m")
    return Fact(
        info["evidence"], tuple(map(str, info.get("sources") or ())), str(info.get("note", "")), error
    )


def _primitive(r: _Reader, p: dict) -> tuple[Part, dict | None] | None:
    mode = p.get("mode", 4)
    if mode not in (4, 5, 6) or "POSITION" not in p["attributes"]:
        return None
    v = r.array(p["attributes"]["POSITION"]).astype(float)
    i = r.array(p["indices"]).reshape(-1).astype(np.int64) if "indices" in p else np.arange(len(v))
    if mode == 4:
        f = i[: len(i) // 3 * 3].reshape(-1, 3)
    elif mode == 5:
        f = np.column_stack([i[:-2], i[1:-1], i[2:]])
        f[1::2] = f[1::2, ::-1]
    else:
        f = np.column_stack([np.full(len(i) - 2, i[0]), i[1:-1], i[2:]])
    if len(f) and (f.max() >= len(v)):
        raise AgentMapError("the file is damaged: a triangle refers to a missing corner")
    look = None
    if "material" in p:
        look = r.doc["materials"][p["material"]].get("pbrMetallicRoughness", {}).get("baseColorTexture")
    uv = np.zeros((len(v), 2))
    if look:
        move = look.get("extensions", {}).get("KHR_texture_transform", {})
        k = f"TEXCOORD_{move.get('texCoord', look.get('texCoord', 0))}"
        if k in p["attributes"]:
            uv = r.array(p["attributes"][k]).astype(float)
            c, s = np.cos(move.get("rotation", 0)), np.sin(move.get("rotation", 0))
            uv = (uv * move.get("scale", (1, 1))) @ np.array([[c, -s], [s, c]]) + move.get("offset", (0, 0))
            uv[:, 1] *= -1
    return Part(v, f, uv), look


def load_glb(path: str | Path, *, turn: float = 0.0) -> Model:
    """A model from a .glb file: names, materials, base colour textures and instances. Up becomes z.

    glTF's -z axis points north, or to the compass direction `turn`. Skins and animation are not applied.
    Files written by this kit also bring back their place on Earth as `Model.frame`.
    """
    path = Path(path)
    if not path.is_file():
        raise AgentMapError(f"no file {path}")
    r = _Reader(path.read_bytes(), path.name)
    d = r.doc
    try:
        return _model(r, d, path.stem, turn)
    except (KeyError, IndexError, TypeError, ValueError) as e:
        raise AgentMapError(f"{path.name} is damaged or not valid glTF: {type(e).__name__} {e}") from e


def _model(r: _Reader, d: dict, name: str, turn: float) -> Model:
    mats, keys, images = {}, {}, {}

    def material(i: int | None) -> str:
        if i in keys:
            return keys[i]
        m = d["materials"][i] if i is not None else {}
        label = m.get("name") or f"material_{i}"
        while label in mats:
            label += "_"
        keys[i] = label
        pbr = m.get("pbrMetallicRoughness", {})
        base = pbr.get("baseColorFactor", (1, 1, 1, 1))
        texture = None
        if "baseColorTexture" in pbr:
            t = pbr["baseColorTexture"]["index"]
            if t not in images:
                images[t] = r.image(t)
            texture = images[t]
            if texture is not None and min(base[:3]) < 0.999:
                texture = texture.copy()
                texture[..., :3] = np.round(texture[..., :3] * np.array(_srgb(base)))
        rough, metal = pbr.get("roughnessFactor", 1.0), pbr.get("metallicFactor", 1.0)
        orm = None
        if "metallicRoughnessTexture" in pbr:
            t = pbr["metallicRoughnessTexture"]["index"]
            orm = images[t] if t in images else images.setdefault(t, r.image(t))
            if orm is not None:  # the factors only scale the picture: green is roughness, blue metal
                orm = orm.copy()
                orm[..., 1], orm[..., 2] = orm[..., 1] * rough, orm[..., 2] * metal
                rough, metal = float(orm[..., 1].mean()) / 255, float(orm[..., 2].mean()) / 255
        about = _fact((m.get("extras") or {}).get("agentmap"))
        ior = (m.get("extensions") or {}).get("KHR_materials_ior", {}).get("ior", 1.5)
        mats[label] = Material(
            label, _srgb(base), rough, metal,
            base[3] if m.get("alphaMode") == "BLEND" else 1.0, _srgb(m.get("emissiveFactor", (0, 0, 0))),
            texture, orm=orm, fact=about, reflect=((ior - 1) / (ior + 1)) ** 2, pictures=_keys(m), cutout=m.get("alphaMode") == "MASK", two_sided=bool(m.get("doubleSided")),
            unlit="KHR_materials_unlit" in (m.get("extensions") or {}),
        )  # fmt: skip
        return label

    meshes: dict[int, Geo] = {}

    def mesh(i: int) -> Geo:
        if i not in meshes:
            parts = []
            for p in d["meshes"][i]["primitives"]:
                got = _primitive(r, p)
                if got and len(got[0].f):
                    parts.append(Geo({material(p.get("material")): got[0]}))
            meshes[i] = Geo.join(parts)
        return meshes[i]

    def node(i: int, seen: tuple[int, ...] = ()) -> Node:
        if i in seen:
            raise ValueError("nodes contain each other")
        n = d["nodes"][i]
        info = (n.get("extras") or {}).get("agentmap") or {}
        out = Node(
            n.get("name") or f"node_{i}",
            None,
            _matrix(n),
            kind=str(info.get("kind", "")),
            up="y",
            fact=_fact(info),
            extra={
                k: v for k, v in info.items() if k not in ("kind", "evidence", "sources", "note", "error_m")
            },
        )
        if "mesh" in n:
            g = mesh(n["mesh"])
            many = n.get("extensions", {}).get("EXT_mesh_gpu_instancing", {}).get("attributes")
            if many:
                a = {
                    k: r.array(v).astype(float)
                    for k, v in many.items()
                    if k in ("TRANSLATION", "ROTATION", "SCALE")
                }
                count = len(next(iter(a.values())))
                for k in range(count):
                    m = _trs(*(a[x][k] if x in a else y for x, y in
                               (("TRANSLATION", (0, 0, 0)), ("ROTATION", (0, 0, 0, 1)), ("SCALE", (1, 1, 1)))))  # fmt: skip
                    out.add(Node(out.name, g, m, up="y"))
            else:
                out.geo = g
        for c in n.get("children", []):
            out.add(node(c, (*seen, i)))
        return out

    scene = d["scenes"][d.get("scene", 0)] if d.get("scenes") else {"nodes": range(len(d.get("nodes", [])))}
    a = np.radians(turn)
    spin = np.eye(4)
    spin[:2, :2] = [[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]
    root = Node(name, None, spin @ np.linalg.inv(Y_UP), [node(i) for i in scene["nodes"]])
    model = Model(name, root, mats)
    info = (d.get("asset", {}).get("extras") or {}).get("agentmap") or {}
    where = info.get("origin_wgs84")
    model.sources = {str(k): Provenance.model_validate(p) for k, p in info.get("sources", {}).items()}
    if where:
        model.frame = Frame(origin=LatLon(**where))
    if not any(n.geo and n.geo.parts for n, _, _ in root.walk()):
        raise AgentMapError(f"{name}.glb has no triangles")
    return model


def from_meshes(name: str, meshes, frame: Frame | None = None, source: Provenance | None = None) -> Model:
    """A model from finished triangles, each mesh with its own picture or colour, such as a published 3D city.

    Every mesh has `xyz` (n x 3, metres, x east, y north, z up), `faces` (m x 3) and optionally `uv` (n x 2, 0 to 1,
    v down from the top of the picture), `image` (h x w x 3 bytes) and `color` (three bytes). `source` is named in
    the file, for every picture as well.
    """
    root = Node(name)
    if source:
        root.fact = Fact(Evidence.MEASURED, ("source",), "as published")
    model = Model(name, root, sources={"source": source} if source else {}, frame=frame)
    plain: dict[tuple, str] = {}
    for i, m in enumerate(meshes):
        if not len(m.faces):
            continue
        xyz, faces = np.asarray(m.xyz, float), np.asarray(m.faces)
        uv, image = getattr(m, "uv", None), getattr(m, "image", None)
        if image is not None and uv is not None:
            label, size = f"picture_{i:03d}", (image.shape[1] / 100, image.shape[0] / 100)
            pictures = ("source",) if source else ()
            model.paint(Material(label, texture=image, size=size, roughness=1.0, pictures=pictures))
            flat = np.asarray(uv, float) * (1, -1) * size
        else:
            color = tuple(int(c) for c in getattr(m, "color", None) or (200, 200, 200))[:3]
            label, flat = plain.setdefault(color, f"plain_{len(plain):02d}"), np.zeros((len(xyz), 2))
            model.paint(Material(label, tuple(c / 255 for c in color), 1.0))
        root.add(Node(f"part_{i:03d}", Geo({label: Part(xyz, faces, flat)})))
    return model
