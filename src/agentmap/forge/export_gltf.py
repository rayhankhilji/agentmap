"""Changes to a finished GLB that only some readers want: instancing on the graphics card and WebP pictures."""

from __future__ import annotations

import io
import json
import struct

import numpy as np


def read(data: bytes) -> tuple[dict, bytes]:
    n = struct.unpack("<I", data[12:16])[0]
    return json.loads(data[20 : 20 + n]), data[28 + n :]


def write(doc: dict, blob: bytes) -> bytes:
    text = json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode()
    text += b" " * (-len(text) % 4)
    blob += b"\0" * (-len(blob) % 4)
    return b"".join(
        [
            struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(blob)),
            struct.pack("<I4s", len(text), b"JSON"),
            text,
            struct.pack("<I4s", len(blob), b"BIN\0"),
            blob,
        ]
    )


def _use(doc: dict, extension: str) -> None:
    for k in ("extensionsUsed", "extensionsRequired"):
        doc[k] = sorted({*doc.get(k, []), extension})


def _matrix(n: dict) -> np.ndarray:
    if "matrix" in n:
        return np.array(n["matrix"], float).reshape(4, 4).T
    x, y, z, w = n.get("rotation", (0, 0, 0, 1))
    r = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    m = np.eye(4)
    m[:3, :3] = r * np.array(n.get("scale", (1, 1, 1)))
    m[:3, 3] = n.get("translation", (0, 0, 0))
    return m


def instanced(data: bytes, least: int = 4) -> bytes:
    """Draw a mesh that at least `least` childless parts share in one call (EXT_mesh_gpu_instancing). The parts
    lose their own nodes; their names stay in `extras.agentmap.parts` in drawing order."""
    from .glb import _trs

    doc, blob = read(data)
    nodes, groups, world = doc["nodes"], {}, {}

    def walk(i: int, parent: np.ndarray) -> None:
        world[i] = parent @ _matrix(nodes[i])
        n = nodes[i]
        if "mesh" in n and "children" not in n:
            t = _trs(world[i])
            if "matrix" not in t:
                groups.setdefault(n["mesh"], []).append((i, t))
        for c in n.get("children", ()):
            walk(c, world[i])

    root = doc["scenes"][0]["nodes"][0]
    walk(root, np.eye(4))
    groups = {m: g for m, g in groups.items() if len(g) >= least}
    if not groups:
        return data
    blob, gone, new = bytearray(blob), set(), []
    for mesh, group in sorted(groups.items()):
        attributes = {}
        for key, name, kind, rest in (
            ("translation", "TRANSLATION", "VEC3", (0, 0, 0)),
            ("rotation", "ROTATION", "VEC4", (0, 0, 0, 1)),
            ("scale", "SCALE", "VEC3", (1, 1, 1)),
        ):
            values = np.array([t.get(key, rest) for _, t in group], "<f4")
            if np.allclose(values, rest) and (key != "translation"):
                continue
            blob += b"\0" * (-len(blob) % 4)
            doc["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": values.nbytes})
            blob += values.tobytes()
            doc["accessors"].append(
                {
                    "bufferView": len(doc["bufferViews"]) - 1,
                    "componentType": 5126,
                    "count": len(values),
                    "type": kind,
                }
            )
            attributes[name] = len(doc["accessors"]) - 1
        first = nodes[group[0][0]]
        info = {**first.get("extras", {}).get("agentmap", {}), "parts": [nodes[i]["name"] for i, _ in group]}
        new.append(
            {
                "name": f"{first['name']}_instances",
                "mesh": mesh,
                "extensions": {"EXT_mesh_gpu_instancing": {"attributes": attributes}},
                "extras": {"agentmap": info},
            }
        )
        gone |= {i for i, _ in group}
    # Number the remaining nodes afresh.
    keep = [i for i in range(len(nodes)) if i not in gone]
    index = {old: k for k, old in enumerate(keep)}
    out = []
    for i in keep:
        n = dict(nodes[i])
        kids = [index[c] for c in n.pop("children", ()) if c in index]
        if kids:
            n["children"] = kids
        out.append(n)
    doc["scenes"][0]["nodes"] = [index[root], *range(len(out), len(out) + len(new))]
    doc["nodes"] = out + new
    doc["buffers"][0]["byteLength"] = len(blob)
    _use(doc, "EXT_mesh_gpu_instancing")
    return write(doc, bytes(blob))


def webp(data: bytes, quality: int = 90) -> bytes:
    """Pictures as WebP (EXT_texture_webp): a fraction of the download, the same memory once shown."""
    from PIL import Image

    doc, blob = read(data)
    if not doc.get("images"):
        return data
    data_maps = {
        m[k]["index"]
        for x in doc.get("materials", [])
        for m, k in ((x, "normalTexture"), (x.get("pbrMetallicRoughness", {}), "metallicRoughnessTexture"))
        if k in m
    }
    # Channels that are numbers rather than colours suffer from lossy colour subsampling.
    exact = {doc["textures"][t]["source"] for t in data_maps}
    pictures = {i["bufferView"]: k for k, i in enumerate(doc["images"])}
    out = bytearray()
    for v, view in enumerate(doc["bufferViews"]):
        a = view.get("byteOffset", 0)
        piece = blob[a : a + view["byteLength"]]
        if v in pictures:
            k = pictures[v]
            buf = io.BytesIO()
            im = Image.open(io.BytesIO(piece))
            im = im.convert("RGBA" if "A" in im.getbands() else "RGB")
            if k in exact:
                im.save(buf, "WEBP", lossless=True, quality=60, method=4)
            else:
                im.save(buf, "WEBP", quality=quality, method=6)
            piece, doc["images"][k]["mimeType"] = buf.getvalue(), "image/webp"
        out += b"\0" * (-len(out) % 4)
        view["byteOffset"], view["byteLength"] = len(out), len(piece)
        out += piece
    for t in doc["textures"]:
        t["extensions"] = {"EXT_texture_webp": {"source": t.pop("source")}}
    doc["buffers"][0]["byteLength"] = len(out)
    _use(doc, "EXT_texture_webp")
    return write(doc, bytes(out))
