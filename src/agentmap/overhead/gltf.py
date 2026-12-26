"""glTF, as 3D city tiles hold it, to triangles in metres with their pictures.

Reads b3dm, cmpt and glb, glTF 1.0 and 2.0, Draco and meshopt compression, and WebP, JPEG or PNG textures.
Pictures in Basis Universal are left out: those faces keep their plain colour.
"""

from __future__ import annotations

import base64
import io
import json
import struct
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from agentmap.core import AgentMapError

_TYPES = {5120: "i1", 5121: "u1", 5122: "i2", 5123: "u2", 5125: "u4", 5126: "f4"}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
Y_UP = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
PLAIN = (200, 200, 200)


@dataclass
class Part:
    """Triangles that share one picture."""

    xyz: np.ndarray  # n x 3
    faces: np.ndarray  # m x 3
    uv: np.ndarray | None = None  # n x 2, v down from the top of the picture
    image: np.ndarray | Packed | None = None
    color: tuple[int, int, int] = PLAIN
    feature: np.ndarray | None = None  # n, which building a corner belongs to


def unwrap(b: bytes) -> list[tuple[bytes, list[float] | None]]:
    """The glTF files inside one tile, each with the point its coordinates count from."""
    if b[:4] == b"glTF":
        return [(b, None)]
    if b[:4] == b"b3dm":
        total, fj, fb, bj, bb = struct.unpack("<5I", b[8:28])
        table = json.loads(b[28 : 28 + fj].rstrip(b" \0") or b"{}") if fj else {}
        centre = table.get("RTC_CENTER")
        if isinstance(centre, dict):
            centre = np.frombuffer(b[28 + fj : 28 + fj + fb], "<f4", 3, centre["byteOffset"]).tolist()
        return [(b[28 + fj + fb + bj + bb : total], centre)]
    if b[:4] == b"cmpt":
        out, o = [], 16
        for _ in range(struct.unpack("<I", b[12:16])[0]):
            n = struct.unpack("<I", b[o + 8 : o + 12])[0]
            out += unwrap(b[o : o + n])
            o += n
        return out
    return []


class Packed:
    """A picture as it came, decoded only once it is known how large it has to be."""

    def __init__(self, raw: bytes):
        self.raw = raw
        self.plain = None  # uncompressed: (width, height, bands, where the pixels start)
        if raw[:12] == b"\xabKTX 20\xbb\r\n\x1a\n":
            kind, _, w, h = struct.unpack("<4I", raw[12:28])
            known = kind in (23, 29, 37, 43) and not struct.unpack("<I", raw[44:48])[0]
            self.size = (w, h) if known else (0, 0)
            self.plain = (w, h, 3 if kind in (23, 29) else 4, struct.unpack("<Q", raw[80:88])[0])
        else:
            self.size = self._open().size

    def _open(self):
        from PIL import Image

        return Image.open(io.BytesIO(self.raw))

    def pixels(self, shrink: int = 1) -> np.ndarray | None:
        """[h, w, 3], every `shrink` x `shrink` pixels averaged to one."""
        from PIL import Image

        w, h = self.size
        if not w:
            return None
        shrink = max(1, min(shrink, w, h))
        if self.plain:
            _, _, k, start = self.plain
            a = np.frombuffer(self.raw, np.uint8, w * h * k, start).reshape(h, w, k)[..., :3]
            if shrink == 1:
                return a.copy()
            return np.asarray(Image.fromarray(np.ascontiguousarray(a)).reduce(shrink))
        im = self._open()
        if shrink > 1:
            im.draft("RGB", (w // shrink, h // shrink))  # JPEG can leave out detail while it decodes
        rest = round(w / shrink)
        if im.width > 1.5 * rest and im.mode != "P":
            im = im.reduce(round(im.width / rest))
        return np.asarray(im if im.mode == "RGB" else im.convert("RGB"))


def decode(b: bytes, load: Callable[[str], bytes]) -> tuple[list[Part], list[float] | None]:
    """The parts of one glTF file, in its own axes, and the point they count from."""
    if b[:4] != b"glTF":
        return _second(json.loads(b), b"", load)
    version, total = struct.unpack("<II", b[4:12])
    if version == 1:
        length = struct.unpack("<I", b[12:16])[0]
        return _first(json.loads(b[20 : 20 + length]), b[20 + length : total])
    head, body, o = None, b"", 12
    while o + 8 <= min(total, len(b)):
        n, kind = struct.unpack("<I4s", b[o : o + 8])
        if kind == b"JSON":
            head = json.loads(b[o + 8 : o + 8 + n])
        elif kind[:3] == b"BIN":
            body = b[o + 8 : o + 8 + n]
        o += 8 + n
    if head is None:
        raise AgentMapError("a tile without a description")
    return _second(head, body, load)


def _array(data, start: int, count: int, kind: str, width: int, stride: int | None) -> np.ndarray:
    dtype = np.dtype("<" + kind)
    return np.ndarray(
        (count, width), dtype, data, start, (stride or dtype.itemsize * width, dtype.itemsize)
    ).copy()


def _matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], float).reshape(4, 4).T
    x, y, z, w = node.get("rotation", (0, 0, 0, 1))
    m = np.eye(4)
    m[:3, :3] = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    ) * np.array(node.get("scale", (1, 1, 1)))
    m[:3, 3] = node.get("translation", (0, 0, 0))
    return m


def _first(js: dict, body: bytes) -> tuple[list[Part], list[float] | None]:
    """Binary glTF 1.0, where everything goes by name instead of number."""
    out: list[Part] = []

    def view(name):
        v = js["bufferViews"][name]
        return body[v["byteOffset"] : v["byteOffset"] + v["byteLength"]]

    def read(name):
        a = js["accessors"][name]
        return _array(
            view(a["bufferView"]), a.get("byteOffset", 0), a["count"],
            _TYPES[a["componentType"]], _WIDTH[a["type"]], a.get("byteStride"),
        )  # fmt: skip

    def picture(material):
        d = js["materials"][material].get("values", {}).get("diffuse")
        if not isinstance(d, str):
            return None
        im = js["images"][js["textures"][d]["source"]]
        return Packed(view(im["extensions"]["KHR_binary_glTF"]["bufferView"]))

    def walk(name, m):
        node = js["nodes"][name]
        m = m @ _matrix(node)
        for mesh in node.get("meshes", []):
            for p in js["meshes"][mesh]["primitives"]:
                at = p["attributes"]
                uv = next((read(at[k]).astype(float) for k in at if k.startswith("TEXCOORD")), None)
                out.append(
                    Part(
                        read(at["POSITION"]).astype(float) @ m[:3, :3].T + m[:3, 3],
                        read(p["indices"]).astype(np.int64).reshape(-1, 3),
                        uv,
                        picture(p["material"]) if uv is not None else None,
                    )
                )
        for child in node.get("children", []):
            walk(child, m)

    for root in js["scenes"][js.get("scene") or next(iter(js["scenes"]))]["nodes"]:
        walk(root, np.eye(4))
    return out, js.get("extensions", {}).get("CESIUM_RTC", {}).get("center")


def _meshopt(data: bytes, e: dict) -> bytes:
    import meshoptimizer

    n, stride, mode = e["count"], e["byteStride"], e["mode"]
    if mode == "ATTRIBUTES":
        raw = np.asarray(meshoptimizer.decode_vertex_buffer(n, stride, data)).tobytes()
        if e.get("filter") == "EXPONENTIAL":
            v = np.frombuffer(raw, "<i4")
            raw = np.ldexp(((v << 8) >> 8).astype("<f4"), v >> 24).astype("<f4").tobytes()
        return raw
    how = meshoptimizer.decode_index_buffer if mode == "TRIANGLES" else meshoptimizer.decode_index_sequence
    return np.asarray(how(n, stride, data)).astype(f"<u{stride}").tobytes()


def _second(js: dict, body: bytes, load) -> tuple[list[Part], list[float] | None]:
    out: list[Part] = []
    pictures: dict[int, np.ndarray | None] = {}

    def uri(text: str) -> bytes:
        return base64.b64decode(text.split(",", 1)[1]) if text.startswith("data:") else load(text)

    buffers = [uri(x["uri"]) if x.get("uri") else body for x in js.get("buffers", [])]

    def view(i):
        v = js["bufferViews"][i]
        packed = v.get("extensions", {}).get("EXT_meshopt_compression")
        if packed:
            start = packed.get("byteOffset", 0)
            data = buffers[packed["buffer"]][start : start + packed["byteLength"]]
            return _meshopt(data, packed), packed["byteStride"]
        start = v.get("byteOffset", 0)
        return buffers[v["buffer"]][start : start + v["byteLength"]], v.get("byteStride")

    def read(i):
        a = js["accessors"][i]
        if "bufferView" not in a:
            return np.zeros((a["count"], _WIDTH[a["type"]]))
        data, stride = view(a["bufferView"])
        kind = _TYPES[a["componentType"]]
        got = _array(data, a.get("byteOffset", 0), a["count"], kind, _WIDTH[a["type"]], stride)
        if a.get("normalized") and got.dtype.kind in "iu":
            got = np.maximum(got / np.iinfo(got.dtype).max, -1)
        return got

    def picture(i):
        if i not in pictures:
            t = js["textures"][i]
            source = t.get("source")
            for e in t.get("extensions", {}).values():
                source = e.get("source", source)
            im = js["images"][source]
            pictures[i] = Packed(view(im["bufferView"])[0] if "bufferView" in im else uri(im["uri"]))
        return pictures[i]

    def dress(part: Part, m: dict) -> None:
        pbr = m.get("pbrMetallicRoughness", {})
        gloss = m.get("extensions", {}).get("KHR_materials_pbrSpecularGlossiness", {})
        diffuse = m.get("values", {}).get("diffuse")
        found = pbr.get("baseColorTexture") or m.get("emissiveTexture") or gloss.get("diffuseTexture")
        found = found or (diffuse if isinstance(diffuse, dict) else None)
        factor = pbr.get("baseColorFactor") or gloss.get("diffuseFactor")
        if factor:
            part.color = tuple(int(255 * min(max(c, 0), 1) ** (1 / 2.2)) for c in factor[:3])
        if found and part.uv is not None:
            part.image = picture(found["index"])
            t = found.get("extensions", {}).get("KHR_texture_transform")
            if t:
                part.uv = part.uv * t.get("scale", (1, 1)) + t.get("offset", (0, 0))

    def primitive(p, m):
        at, mode = p["attributes"], p.get("mode", 4)
        if mode not in (4, 5):
            return
        packed = p.get("extensions", {}).get("KHR_draco_mesh_compression")
        if packed:
            import DracoPy

            d, ids = DracoPy.decode(bytes(view(packed["bufferView"])[0])), packed["attributes"]
            xyz = d.get_attribute_by_unique_id(ids["POSITION"])["data"]
            uv = d.get_attribute_by_unique_id(ids["TEXCOORD_0"])["data"] if "TEXCOORD_0" in ids else None
            owner = next((ids[k] for k in ("_BATCHID", "_FEATURE_ID_0") if k in ids), None)
            owner = None if owner is None else d.get_attribute_by_unique_id(owner)["data"]
            faces = np.asarray(d.faces).reshape(-1, 3)
        else:
            xyz = read(at["POSITION"])
            uv = read(at["TEXCOORD_0"]) if "TEXCOORD_0" in at else None
            owner = next((read(at[k]) for k in ("_BATCHID", "_FEATURE_ID_0") if k in at), None)
            order = read(p["indices"]).ravel().astype(np.int64) if "indices" in p else np.arange(len(xyz))
            faces = order.reshape(-1, 3) if mode == 4 else np.stack([order[:-2], order[1:-1], order[2:]], 1)
        xyz = np.asarray(xyz, float) @ m[:3, :3].T + m[:3, 3]
        part = Part(xyz, faces.astype(np.int64), None if uv is None else np.asarray(uv, float))
        if owner is not None:
            part.feature = np.asarray(owner).ravel().astype(np.int64)
        if "material" in p:
            dress(part, js["materials"][p["material"]])
        out.append(part)

    def walk(i, m):
        node = js["nodes"][i]
        m = m @ _matrix(node)
        if "mesh" in node:
            for p in js["meshes"][node["mesh"]]["primitives"]:
                primitive(p, m)
        for child in node.get("children", []):
            walk(child, m)

    for root in js["scenes"][js.get("scene", 0)]["nodes"]:
        walk(root, np.eye(4))
    return out, js.get("extensions", {}).get("CESIUM_RTC", {}).get("center")
