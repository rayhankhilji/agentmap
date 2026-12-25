"""Binary FBX 7.4, the format in which Unreal and Unity take levels of detail and collision without a plugin.

Lengths are written in centimetres with a scale factor of 1, the plainest form of the format, so no importer has a
unit to guess. Transforms are baked: every object sits at the origin with no rotation and a scale of 1.
"""

from __future__ import annotations

import struct
import zlib
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from .export_lod import SHEER, weld
from .geo import Geo, finish
from .glb import linear
from .scene import Material


@dataclass
class Thing:
    """An object in the file: a mesh in metres and in the local frame, or a group of them."""

    name: str
    geo: Geo | None = None
    children: list[Thing] = field(default_factory=list)
    lod_group: bool = False


# --- the container --------------------------------------------------------------------------------------


class _I32(int):
    pass


def _prop(x) -> bytes:
    if isinstance(x, bool):
        return b"C" + struct.pack("<B", x)
    if isinstance(x, _I32):
        return b"I" + struct.pack("<i", x)
    if isinstance(x, int):
        return b"L" + struct.pack("<q", x)
    if isinstance(x, float):
        return b"D" + struct.pack("<d", x)
    if isinstance(x, str):
        s = x.encode()
        return b"S" + struct.pack("<I", len(s)) + s
    if isinstance(x, bytes):
        return b"R" + struct.pack("<I", len(x)) + x
    code, dtype = {"f": (b"d", "<f8"), "i": (b"i", "<i4"), "u": (b"i", "<i4")}[x.dtype.kind]
    raw = np.ascontiguousarray(x, dtype).tobytes()
    packed = zlib.compress(raw, 6)
    small = len(packed) < len(raw)
    data = packed if small else raw
    return code + struct.pack("<III", x.size, int(small), len(data)) + data


def _node(out: bytearray, name: str, props: Iterable = (), kids: Iterable = ()) -> None:
    start = len(out)
    key, props, kids = name.encode(), [_prop(p) for p in props], list(kids)
    out += b"\0" * 12 + struct.pack("<B", len(key)) + key + b"".join(props)
    for k in kids:
        _node(out, *k)
    if kids or not props:
        out += b"\0" * 13
    struct.pack_into("<III", out, start, len(out), len(props), sum(map(len, props)))


def _file(nodes: list) -> bytes:
    out = bytearray(b"Kaydara FBX Binary  \0\x1a\0" + struct.pack("<I", 7400))
    for n in nodes:
        _node(out, *n)
    out += b"\0" * 13
    out += bytes.fromhex("fabcab09d0c8d466b176fb831cf7267e") + b"\0" * 4
    out += b"\0" * (16 - len(out) % 16)
    out += struct.pack("<I", 7400) + b"\0" * 120 + bytes.fromhex("f85a8c6adef5d97eece90ce3758f290b")
    return bytes(out)


def _p(name: str, kind: str, label: str, flags: str, *values) -> tuple:
    return ("P", (name, kind, label, flags, *values))


def _int(name, v):
    return _p(name, "int", "Integer", "", _I32(v))


def _enum(name, v):
    return _p(name, "enum", "", "", _I32(v))


def _num(name, v):
    return _p(name, "Number", "", "A", float(v))


def _color(name, c):
    return _p(name, "Color", "", "A", *(float(x) for x in c))


def _props(*p) -> tuple:
    return ("Properties70", (), p)


# --- content --------------------------------------------------------------------------------------------


def _smoothing(tri: np.ndarray, normals: np.ndarray, corner: np.ndarray) -> np.ndarray:
    """Smoothing groups as bits: faces that share an edge and its normals share a group, others differ."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(tri)
    edges = np.stack([corner, np.roll(corner, -1, 1)], 2).reshape(-1, 2)
    ends = np.stack([normals, np.roll(normals, -1, 1)], 2).reshape(-1, 2, 3)
    face = np.repeat(np.arange(n), 3)
    flip = edges[:, 0] > edges[:, 1]
    edges[flip], ends[flip] = edges[flip][:, ::-1], ends[flip][:, ::-1]
    order = np.lexsort((face, edges[:, 1], edges[:, 0]))
    edges, ends, face = edges[order], ends[order], face[order]
    same = (edges[1:] == edges[:-1]).all(1)
    a, b = face[:-1][same], face[1:][same]
    soft = (np.abs(ends[1:][same] - ends[:-1][same]) < 0.02).all((1, 2))
    _, group = connected_components(
        coo_matrix((np.ones(soft.sum()), (a[soft], b[soft])), (n, n)), directed=False
    )
    beside: dict[int, set] = {}
    for x, y in {(int(group[i]), int(group[j])) for i, j in zip(a[~soft], b[~soft], strict=True)}:
        beside.setdefault(x, set()).add(y)
        beside.setdefault(y, set()).add(x)
    bit: dict[int, int] = {}
    for g in range(int(group.max()) + 1 if n else 0):
        used = {bit.get(o) for o in beside.get(g, ())}
        bit[g] = next((k for k in range(31) if k not in used), g % 31)
    return np.array([1 << bit[int(g)] for g in group], np.int32)


class _Fbx:
    def __init__(self, materials, textures, basis, color):
        self.materials, self.textures, self.basis, self.color = materials, textures, basis, color
        self.objects, self.links, self.count = [], [], {}
        self.known: dict[str, int] = {}
        self.images: dict[str, int] = {}
        self.last = 1_000_000

    def add(self, kind: str, name: str, cls: str, sub: str, kids, extra=()) -> int:
        self.last += 1
        self.count[kind] = self.count.get(kind, 0) + 1
        self.objects.append((kind, (self.last, f"{name}\0\1{cls}", sub), [*extra, *kids]))
        return self.last

    def link(self, child: int, parent: int, prop: str | None = None) -> None:
        self.links.append(("C", ("OP", child, parent, prop) if prop else ("OO", child, parent)))

    def texture(self, file: str) -> int:
        if file not in self.images:
            name = file.rsplit("/", 1)[-1].rsplit(".", 1)[0]
            clip = self.add(
                "Video",
                name,
                "Video",
                "Clip",
                [
                    ("Type", ("Clip",)),
                    _props(_p("Path", "KString", "XRefUrl", "", file)),
                    ("UseMipMap", (_I32(0),)),
                    ("Filename", (file,)),
                    ("RelativeFilename", (file,)),
                ],
            )
            self.images[file] = self.add(
                "Texture",
                name,
                "Texture",
                "",
                [
                    ("Type", ("TextureVideoClip",)),
                    ("Version", (_I32(202),)),
                    ("TextureName", (f"{name}\0\1Texture",)),
                    ("Media", (f"{name}\0\1Video",)),
                    ("FileName", (file,)),
                    ("RelativeFilename", (file,)),
                    _props(
                        _p("UVSet", "KString", "", "", "UVMap"), _p("UseMaterial", "bool", "", "", _I32(1))
                    ),
                ],
            )
            self.link(clip, self.images[file])
        return self.images[file]

    def material(self, name: str) -> int:
        if name not in self.known:
            m: Material = self.materials[name]
            files = self.textures.get(name, {})
            rgb = (
                [1.0, 1.0, 1.0]
                if "base" in files
                else (linear(m.color) if self.color == "linear" else m.color)
            )
            gloss = (1 - m.roughness) * 10
            self.known[name] = i = self.add(
                "Material",
                name,
                "Material",
                "",
                [
                    ("Version", (_I32(102),)),
                    ("ShadingModel", ("phong",)),
                    ("MultiLayer", (_I32(0),)),
                    _props(
                        _color("DiffuseColor", rgb),
                        _num("DiffuseFactor", 1),
                        _color("EmissiveColor", linear(m.emission) if self.color == "linear" else m.emission),
                        _num("EmissiveFactor", 1 if any(m.emission) else 0),
                        _color("TransparentColor", (1, 1, 1)),
                        _num("TransparencyFactor", 1 - m.opacity),
                        _num("Opacity", m.opacity),
                        _color("SpecularColor", (0.8, 0.8, 0.8)),
                        _num("SpecularFactor", 0.25),
                        _num("Shininess", gloss**2),
                        _num("ShininessExponent", gloss**2),
                        _num("ReflectionFactor", m.metallic),
                    ),
                ],
            )
            for key, prop in (("base", "DiffuseColor"), ("normal", "NormalMap")):
                if key in files:
                    self.link(self.texture(files[key]), i, prop)
            if (m.cutout or m.opacity == SHEER) and "base" in files:
                self.link(self.texture(files["base"]), i, "TransparentColor")
        return self.known[name]

    def geometry(self, name: str, geo: Geo, used: list[str]) -> int:
        tri, nor, uvs, mat = [], [], [], []
        turn = self.basis
        for i, k in enumerate(used):
            pos, n, uv, idx = finish(geo.parts[k])
            tri.append(pos[idx] @ turn.T)
            nor.append(n[idx] @ turn.T)
            uvs.append(uv[idx] / np.asarray(self.materials[k].size if k in self.materials else (1, 1), float))
            mat.append(np.full(len(idx), i))
        tri, nor, uvs, mat = (np.concatenate(x) for x in (tri, nor, uvs, mat))
        flat = tri.reshape(-1, 3)
        points, corner = weld(flat, np.arange(len(flat)).reshape(-1, 3))
        keep = np.ones(len(tri), bool)
        if len(corner) != len(tri):  # a triangle thinner than the welding: find and leave it out everywhere
            _, inv = np.unique(np.round(flat * 1e4).astype(np.int64), axis=0, return_inverse=True)
            c = inv.reshape(-1, 3)
            keep = (c[:, 0] != c[:, 1]) & (c[:, 1] != c[:, 2]) & (c[:, 0] != c[:, 2])
        nor, uvs, mat = nor[keep], uvs[keep], mat[keep]
        flat_uv, uv_index = np.unique(np.round(uvs.reshape(-1, 2), 6), axis=0, return_inverse=True)
        poly = corner.astype(np.int32).copy()
        poly[:, 2] = -poly[:, 2] - 1
        smooth = _smoothing(corner, nor, corner)

        def layer(kind, name, mapping, reference, *data):
            head = [
                ("Version", (_I32(102 if kind == "LayerElementSmoothing" else 101),)),
                ("Name", (name,)),
                ("MappingInformationType", (mapping,)),
                ("ReferenceInformationType", (reference,)),
            ]
            return (kind, (_I32(0),), [*head, *data])

        kinds = ["LayerElementNormal", "LayerElementSmoothing", "LayerElementUV", "LayerElementMaterial"]
        kids = [
            _props(),
            ("GeometryVersion", (_I32(124),)),
            ("Vertices", (points.reshape(-1) * 100.0,)),
            ("PolygonVertexIndex", (poly.reshape(-1),)),
            layer(kinds[0], "", "ByPolygonVertex", "Direct", ("Normals", (nor.reshape(-1),))),
            layer(kinds[1], "", "ByPolygon", "Direct", ("Smoothing", (smooth,))),
            layer(
                kinds[2],
                "UVMap",
                "ByPolygonVertex",
                "IndexToDirect",
                ("UV", (flat_uv.reshape(-1),)),
                ("UVIndex", (uv_index.reshape(-1).astype(np.int32),)),
            ),
            layer(kinds[3], "", "ByPolygon", "IndexToDirect", ("Materials", (mat.astype(np.int32),))),
            (
                "Layer",
                (_I32(0),),
                [
                    ("Version", (_I32(100),)),
                    *(("LayerElement", (), [("Type", (k,)), ("TypedIndex", (_I32(0),))]) for k in kinds),
                ],
            ),
        ]
        return self.add("Geometry", name, "Geometry", "Mesh", kids)

    def thing(self, t: Thing, parent: int) -> None:
        geo = t.geo if t.geo and t.geo.triangles else None
        sub = "Mesh" if geo else "LodGroup" if t.lod_group else "Null"
        model = self.add(
            "Model",
            t.name,
            "Model",
            sub,
            [
                ("Version", (_I32(232),)),
                _props(
                    _p("Lcl Translation", "Lcl Translation", "", "A", 0.0, 0.0, 0.0),
                    _p("Lcl Rotation", "Lcl Rotation", "", "A", 0.0, 0.0, 0.0),
                    _p("Lcl Scaling", "Lcl Scaling", "", "A", 1.0, 1.0, 1.0),
                    _int("DefaultAttributeIndex", 0),
                    _enum("InheritType", 1),
                ),
                ("Shading", (True,)),
                ("Culling", ("CullingOff",)),
            ],
        )
        self.link(model, parent)
        if geo:
            used = sorted(k for k, p in geo.parts.items() if len(p.f))
            self.link(self.geometry(t.name, geo, used), model)
            for k in used:
                if k in self.materials:
                    self.link(self.material(k), model)
        elif t.lod_group:
            shown = [_enum(f"DisplayLevels|Level{i}", 0) for i in range(len(t.children))]
            attribute = self.add(
                "NodeAttribute",
                t.name,
                "NodeAttribute",
                "LodGroup",
                [
                    ("TypeFlags", ("LodGroup",)),
                    _props(
                        _p("ThresholdsUsedAsPercentage", "bool", "", "", _I32(1)),
                        _p("Thresholds", "Compound", "", ""),
                        *(
                            _p(f"Thresholds|Level{i}", "Percent", "", "", 100.0 / 3 ** (i + 1))
                            for i in range(len(t.children) - 1)
                        ),
                        _p("DisplayLevels", "Compound", "", ""),
                        *shown,
                    ),
                ],
            )
            self.link(attribute, model)
        else:
            self.link(
                self.add("NodeAttribute", t.name, "NodeAttribute", "Null", [("TypeFlags", ("Null",))]), model
            )
        for c in t.children:
            self.thing(c, model)


def fbx(
    things: list[Thing],
    materials: dict[str, Material],
    textures: dict[str, dict[str, str]] | None = None,
    *,
    up: str = "z",
    basis: np.ndarray | None = None,
    color: str = "linear",
    comment: str = "",
) -> bytes:
    """An FBX file. `basis` turns the local frame into the file's axes, `up` names its up axis; `textures` maps
    material names to {"base": file, "normal": file}, relative to the FBX. `color` is how the target reads plain
    colours: "linear" (Unreal) or "srgb" (Unity)."""
    w = _Fbx(materials, textures or {}, np.eye(3) if basis is None else np.asarray(basis, float), color)
    for t in things:
        w.thing(t, 0)
    # (up, up sign, front, front sign, right, right sign): the axis systems of Max and Maya.
    axes = (2, 1, 1, -1, 0, 1) if up == "z" else (1, 1, 2, 1, 0, 1)
    keys = ("UpAxis", "UpAxisSign", "FrontAxis", "FrontAxisSign", "CoordAxis", "CoordAxisSign")
    stamp = dict(Year=1970, Month=1, Day=1, Hour=10, Minute=0, Second=0, Millisecond=0)
    creator = "agentmap forge"
    total = sum(w.count.values()) + 1
    return _file(
        [
            (
                "FBXHeaderExtension",
                (),
                [
                    ("FBXHeaderVersion", (_I32(1003),)),
                    ("FBXVersion", (_I32(7400),)),
                    ("EncryptionType", (_I32(0),)),
                    (
                        "CreationTimeStamp",
                        (),
                        [("Version", (_I32(1000),)), *((k, (_I32(v),)) for k, v in stamp.items())],
                    ),
                    ("Creator", (creator,)),
                    (
                        "SceneInfo",
                        ("GlobalInfo\0\1SceneInfo", "UserData"),
                        [
                            ("Type", ("UserData",)),
                            ("Version", (_I32(100),)),
                            (
                                "MetaData",
                                (),
                                [
                                    ("Version", (_I32(100),)),
                                    ("Title", ("",)),
                                    ("Subject", ("",)),
                                    ("Author", ("",)),
                                    ("Keywords", ("",)),
                                    ("Revision", ("",)),
                                    ("Comment", (comment,)),
                                ],
                            ),
                            _props(_p("Original|ApplicationName", "KString", "", "", creator)),
                        ],
                    ),
                ],
            ),
            ("FileId", (bytes.fromhex("28b32aebb624ccc2bfc8b02aa92bfcf1"),)),
            ("CreationTime", ("1970-01-01 10:00:00:000",)),
            ("Creator", (creator,)),
            (
                "GlobalSettings",
                (),
                [
                    ("Version", (_I32(1000),)),
                    _props(
                        *(_int(k, v) for k, v in zip(keys, axes, strict=True)),
                        _int("OriginalUpAxis", axes[0]),
                        _int("OriginalUpAxisSign", 1),
                        _p("UnitScaleFactor", "double", "Number", "", 1.0),
                        _p("OriginalUnitScaleFactor", "double", "Number", "", 1.0),
                    ),
                ],
            ),
            (
                "Documents",
                (),
                [
                    ("Count", (_I32(1),)),
                    ("Document", (999_999, "Scene", "Scene"), [("RootNode", (0,))]),
                ],
            ),
            ("References", (), []),
            (
                "Definitions",
                (),
                [
                    ("Version", (_I32(100),)),
                    ("Count", (_I32(total),)),
                    ("ObjectType", ("GlobalSettings",), [("Count", (_I32(1),))]),
                    *(("ObjectType", (k,), [("Count", (_I32(n),))]) for k, n in w.count.items()),
                ],
            ),
            ("Objects", (), w.objects),
            ("Connections", (), w.links),
        ]
    )
