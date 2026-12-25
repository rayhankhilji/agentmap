"""Hand a model over: one folder per target, in the form that program takes without repairs, with a manifest.

`export(model, folder, "unreal")` writes geometry, levels of detail, collision, textures, `manifest.json` (what
each file is, how to bring it in, how the model is known) and `CREDITS.txt` (whom to name, and on what terms).
"""

from __future__ import annotations

import json
import math
import re
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from agentmap.core import AgentMapError

from .export_lod import FOV, reduce, switch_distance
from .geo import Geo, finish
from .glb import Y_UP, glb
from .scene import Material, Model, Node

LEVELS = (0.02, 0.1)  # metres anything may move in LOD1 and LOD2


@dataclass(frozen=True)
class Target:
    axes: str
    unit: str
    texture: int  # largest side in pixels
    what: str


TARGETS = {
    "gltf": Target("x east, y up, -z north; right-handed", "metre", 2048, "glTF 2.0, no extensions"),
    "unreal": Target(
        "x east, y south, z up; left-handed", "centimetre", 4096, "FBX static mesh with LODs and UCX"
    ),
    "unity": Target(
        "x east, y up, z north; left-handed", "metre", 2048, "FBX with a LOD Group, packed mask maps"
    ),
    "godot": Target("x east, y up, -z north; right-handed", "metre", 2048, "GLB scene with collision nodes"),
    "blender": Target("x east, y north, z up; right-handed", "metre", 8192, "GLB scene, everything kept"),
    "three": Target("x east, y up, -z north; right-handed", "metre", 2048, "GLB with instancing and WebP"),
    "usd": Target("x east, y north, z up; right-handed", "metre", 4096, "USD with LOD variants and physics"),
    "obj": Target("x east, y up, -z north; right-handed", "metre", 4096, "OBJ and MTL, one object per part"),
    "cad": Target("x east, y north, z up; right-handed", "metre", 0, "DXF drawings and IFC4"),
}
UNITY = np.array(
    [[-1.0, 0, 0], [0, 0, 1], [0, 1, 0]]
)  # Unity mirrors x on import; this lands on east, up, north


# --- names ----------------------------------------------------------------------------------------------


def _plain(name: str, spare: str = "part") -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_") or spare


# Godot reads these endings of node and material names as orders.
_HINT = re.compile(
    r"[-_$ ](noimp|col|convcol|colonly|convcolonly|occ|occonly|navmesh|vehicle|wheel|rigid|loop|cycle|alpha|vcol)$",
    re.I,
)


def _harmless(model: Model) -> Model:
    def node(n: Node) -> Node:
        name = n.name + "_part" if _HINT.search(n.name) else n.name
        return replace(n, name=name, children=[node(c) for c in n.children])

    return replace(model, root=node(model.root))


# --- textures -------------------------------------------------------------------------------------------


def _power(n: int, limit: int) -> int:
    return min(2 ** max(2, round(math.log2(n))), limit)


def _pixels(source) -> np.ndarray:
    from PIL import Image

    if isinstance(source, np.ndarray):
        a = source if source.dtype == np.uint8 else (np.clip(source, 0, 1) * 255 + 0.5).astype(np.uint8)
    else:
        im = Image.open(source)
        a = np.asarray(im.convert("RGBA" if "A" in im.getbands() or "transparency" in im.info else "RGB"))
    return np.repeat(a[..., None], 3, 2) if a.ndim == 2 else a


def _resize(a: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resample a repeating picture without a seam at its rim."""
    from PIL import Image

    h, w = a.shape[:2]
    if (w, h) == size:
        return a
    px, py = min(w, 3 * math.ceil(max(1, w / size[0])) + 1), min(h, 3 * math.ceil(max(1, h / size[1])) + 1)
    big = np.pad(a, ((py, py), (px, px), (0, 0)), mode="wrap")
    im = Image.fromarray(big).resize(size, Image.Resampling.LANCZOS, box=(px, py, px + w, py + h))
    return np.asarray(im)


class _Textures:
    """Writes the maps of materials as files, each a power of two on a side, and remembers what it wrote."""

    def __init__(self, folder: Path, limit: int, *, green_down: bool = False, mask: bool = False):
        self.folder, self.limit, self.green_down, self.mask = folder, limit, green_down, mask
        self.files: dict[str, dict[str, str]] = {}
        self.info: dict[str, dict] = {}
        self.known: dict = {}

    def write(self, model: Model) -> Model:
        """The model with its pictures replaced by the files written."""
        out = {}
        for name, m in model.materials.items():
            done = self.files.setdefault(name, {})
            for kind, source in (("base", m.texture), ("normal", m.normal), ("orm", m.orm)):
                if source is not None and kind not in done:
                    done[kind] = self._one(name, kind, source, m)
            path = {k: self.folder / Path(f).name for k, f in done.items()}
            out[name] = replace(m, texture=path.get("base"), normal=path.get("normal"), orm=path.get("orm"))
        return replace(model, materials=out)

    def _one(self, name: str, kind: str, source, m: Material) -> str:
        from PIL import Image

        key = (kind, str(source) if isinstance(source, (str, Path)) else id(source))
        if key in self.known:
            return self.known[key]
        a = _pixels(source)
        before = a.shape[:2]
        size = (_power(a.shape[1], self.limit), _power(a.shape[0], self.limit))
        if kind == "normal":
            a = a[..., :3]
            if size != before[::-1]:
                n = _resize(a, size).astype(float) / 127.5 - 1
                n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6)
                a = ((n + 1) * 127.5 + 0.5).astype(np.uint8)
            if self.green_down:
                a = np.dstack([a[..., 0], 255 - a[..., 1], a[..., 2]])
        else:
            a = _resize(a if kind == "base" else a[..., :3], size)
        suffix = {"base": "BaseColor", "normal": "Normal", "orm": "ORM"}[kind]
        if kind == "orm" and self.mask:
            # Metal, occlusion, detail, smoothness: the mask map of HDRP, and at once URP's metallic map (R, A)
            # and occlusion map (G).
            suffix = "MaskMap"
            a = np.dstack([a[..., 2], a[..., 0], np.zeros_like(a[..., 0]), 255 - a[..., 1]])
        if a.shape[2] == 4 and suffix == "BaseColor" and a[..., 3].min() == 255:
            a = a[..., :3]
        photo = kind == "base" and a.shape[2] == 3 and max(size) > 256
        self.folder.mkdir(parents=True, exist_ok=True)
        stem = "T_" + _plain(name, "material")
        k, file = 0, f"{stem}_{suffix}"
        while file in self.info:
            k += 1
            file = f"{stem}{k}_{suffix}"
        self.info[file] = {}
        path = self.folder / f"{file}.{'jpg' if photo else 'png'}"
        im = Image.fromarray(a)
        im.save(path, quality=95, subsampling=0) if photo else im.save(path, optimize=True)
        self.info[file] = {
            "file": f"{self.folder.name}/{path.name}",
            "map": suffix,
            "size": list(size),
            "color_space": "sRGB" if kind == "base" else "linear",
            "bytes": path.stat().st_size,
            "pixels_per_metre": [round(size[i] / m.size[i], 1) for i in (0, 1)],
        }
        if tuple(before[::-1]) != size:
            self.info[file]["made_from_size"] = [int(before[1]), int(before[0])]
        self.known[key] = f"{self.folder.name}/{path.name}"
        return self.known[key]


# --- pieces of the package ------------------------------------------------------------------------------


def _owners(model: Model) -> dict[int, str]:
    """For every part, the asset it goes into: its building, or the rest of the place."""
    out, names, spare = {}, {}, []

    def name_of(n: str) -> str:
        n = _plain(n, "model")
        names[n] = k = names.get(n, 0) + 1
        return f"{n}_{k}" if k > 1 else n

    def walk(n: Node, name: str | None) -> None:
        if n.kind == "building":
            name = name_of(n.name)
        out[id(n)] = name
        if n.geo and name is None:
            spare.append(n)
        for c in n.children:
            walk(c, name)

    walk(model.root, None)
    if spare:
        rest = name_of(f"{model.name} site" if names else model.name)
        out = {k: v or rest for k, v in out.items()}
    return out


def _assets(level: Model) -> dict[str, Geo]:
    """One merged mesh per building; what belongs to none is one more."""
    owner, found = _owners(level), {}
    for n, m, _ in level.root.walk():
        if n.geo:
            found.setdefault(owner[id(n)], []).append(n.geo.transform(m))
    return {k: Geo.join(v) for k, v in found.items()}


def _count(level: Model) -> dict:
    seen, stored, drawn, parts = set(), 0, 0, 0
    sizes: dict[int, int] = {}
    for n, _, _ in level.root.walk():
        if not n.geo:
            continue
        if id(n.geo) not in sizes:
            sizes[id(n.geo)] = sum(len(finish(p)[3]) for p in n.geo.parts.values())
        drawn += sizes[id(n.geo)]
        parts += 1
        if id(n.geo) not in seen:
            seen.add(id(n.geo))
            stored += sizes[id(n.geo)]
    return {"triangles": drawn, "triangles_stored": stored, "parts": parts, "meshes": len(seen)}


def _evidence(model: Model) -> dict:
    """How much of the surface rests on what: share of area and number of parts for each kind of evidence."""
    area, parts, gaps = {}, {}, []
    for n, m, fact in model.root.walk():
        if not n.geo:
            continue
        k = str(fact.evidence)
        for p in n.geo.parts.values():
            t = p.v[p.f] @ m[:3, :3].T
            s = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2
            area[k] = area.get(k, 0.0) + float(s)
        parts[k] = parts.get(k, 0) + 1
        if k == "assumed":
            gaps.append(n.name)
    total = max(sum(area.values()), 1e-9)
    errors = [f.error for _, _, f in model.root.walk() if f.error is not None]
    out = {k: {"parts": parts[k], "area_share": round(area[k] / total, 3)} for k in sorted(parts)}
    out["largest_stated_error_m"] = max(errors) if errors else None
    out["assumed_parts"] = sorted(set(gaps))[:50]
    return out


def credits(model: Model) -> dict:
    """Whom to name and on what terms, from the licences of the sources."""
    lines, share, terms = [], [], []
    for p in model.sources.values():
        lic = p.license
        line = f"{lic.attribution or p.source} ({lic.id})"
        lines.append(line)
        if lic.share_alike:
            share.append(f"{p.source} ({lic.id})")
        if lic.commercial is False:
            terms.append(f"{p.source} ({lic.id}) forbids commercial use")
        elif lic.commercial is None:
            terms.append(f"{p.source} ({lic.id}): commercial use is not stated")
        if lic.derivatives is False:
            terms.append(f"{p.source} ({lic.id}) forbids derived works, and this model is one")
    copied = model.copied_pictures()
    out: dict = {"credit": "; ".join(dict.fromkeys(lines)), "credit_required": bool(lines)}
    out["share_alike"] = bool(share)
    if share:
        names = ", ".join(dict.fromkeys(share))
        out["share_alike_note"] = (
            f"Contains share-alike material: {names}. Passing on this model, or data derived from it, "
            "can require offering it under the same licence."
        )
    out["terms"] = list(dict.fromkeys(terms))
    out["contains_share_alike_pixels"] = any(c["share_alike"] for c in copied)
    out["pixels_copied_from"] = [f"{c['picture']} ({c['license']})" for c in copied]
    return out


def _obj(model: Model, path: Path, textures: dict, credit: str) -> None:
    """Every part as an object of its own, in the model's frame turned to y up."""
    out = [f"# {credit}" if credit else "# agentmap forge", "# metres, y up", f"mtllib {path.stem}.mtl"]
    v0, n0, t0, names = 1, 1, 1, {}
    turn = Y_UP[:3, :3]
    mats: dict[str, str] = {}
    for n, m, _ in model.root.walk():
        if not (n.geo and n.geo.triangles):
            continue
        base = _plain(n.name)
        names[base] = k = names.get(base, -1) + 1
        out.append(f"o {base}_{k:03d}" if k else f"o {base}")
        out.append(f"g {_plain(n.kind, 'part')}")
        for name, part in sorted(n.geo.transform(m).parts.items()):
            pos, nor, uv, idx = finish(part)
            if not len(idx):
                continue
            mats.setdefault(name, _plain(name, "material"))
            uv = uv / np.asarray(model.materials[name].size, float)
            out += [f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in pos @ turn.T + 0.0]
            out += [f"vt {a:.5f} {b:.5f}" for a, b in uv + 0.0]
            out += [f"vn {x:.4f} {y:.4f} {z:.4f}" for x, y, z in nor @ turn.T + 0.0]
            out.append(f"usemtl {mats[name]}")
            out += ["f " + " ".join(f"{v0 + i}/{t0 + i}/{n0 + i}" for i in f) for f in idx]
            v0, t0, n0 = v0 + len(pos), t0 + len(pos), n0 + len(pos)
    path.write_text("\n".join(out) + "\n")
    lib = []
    for name, short in mats.items():
        m, files = model.materials[name], textures.get(name, {})
        c = (1, 1, 1) if "base" in files else m.color
        lib += [
            f"newmtl {short}",
            "Kd " + " ".join(f"{x:.4f}" for x in c),
            "Ks 0.04 0.04 0.04",
            f"Ns {max(1.0, 1000 * (1 - m.roughness) ** 2):.1f}",
            f"d {m.opacity:.3f}",
            "illum 2",
            f"Pr {m.roughness:.3f}",
            f"Pm {m.metallic:.3f}",
        ]
        if "base" in files:
            lib.append(f"map_Kd {files['base']}")
            if m.cutout:
                lib.append(f"map_d -imfchan m {files['base']}")
        if "normal" in files:
            lib.append(f"norm {files['normal']}")
        if "orm" in files:
            lib += [f"map_Pr -imfchan g {files['orm']}", f"map_Pm -imfchan b {files['orm']}"]
        if any(m.emission):
            lib.append("Ke " + " ".join(f"{x:.4f}" for x in m.emission))
        lib.append("")
    path.with_suffix(".mtl").write_text("\n".join(lib))


# --- the package ----------------------------------------------------------------------------------------


def export(
    model: Model,
    folder: str | Path,
    target: str = "gltf",
    *,
    lods: Sequence[float] = LEVELS,
    collision: bool = True,
    texture_limit: int | None = None,
) -> dict:
    """Write `folder` for one target and return its manifest (also saved there as manifest.json).

    Targets: gltf, unreal, unity, godot, blender, three, usd, obj, cad. `lods` are the lighter versions, each
    given as the distance in metres that anything may move in it; an empty tuple leaves them out. `texture_limit`
    is the longest side of a texture in pixels. Files in `folder` with the same names are replaced; others stay.
    """
    if target not in TARGETS:
        raise AgentMapError(f"unknown target {target!r}; available: {', '.join(TARGETS)}")
    problems = model.check()
    if problems:
        raise AgentMapError("cannot export: " + "; ".join(problems[:8]))
    if not model.flat().triangles:
        raise AgentMapError(f"model {model.name!r} has no geometry")
    if list(lods) != sorted(set(lods)) or any(e <= 0 for e in lods):
        raise AgentMapError(f"levels of detail are errors in metres, growing and above 0, not {tuple(lods)}")
    t = TARGETS[target]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    name = _plain(model.name, "model")
    limit = texture_limit or t.texture or 2048
    limit = 2 ** int(math.log2(max(4, limit)))
    credit = credits(model)
    if target in ("blender", "obj", "cad"):
        lods = ()  # tools for making things: one version, the full one
    levels = [model, *(reduce(model, e) for e in lods)]
    shapes: list[Node] = []
    solids: dict[str, list[Geo]] = {}  # the same shapes by asset
    if collision and target in ("gltf", "unreal", "unity", "godot", "three", "usd"):
        from .export_collision import collision as solid

        owner = _owners(model)
        for part, shape in solid(model):
            shapes.append(shape)
            solids.setdefault(owner[id(part)], []).append(shape.geo.transform(shape.matrix))
    files: list[dict] = []
    notes: list[str] = []

    def put(file: str, role: str, use: str, **more) -> Path:
        files.append({"file": file, "role": role, "use": use, **more})
        return folder / file

    scratch = None
    if target in ("gltf", "godot", "blender", "three"):  # these carry their textures inside
        scratch = tempfile.TemporaryDirectory()
        tex = _Textures(Path(scratch.name) / "inside", limit)
    else:
        tex = _Textures(folder / "textures", limit, green_down=target == "unreal", mask=target == "unity")
    try:
        ready = [tex.write(level) for level in levels] if target != "cad" else levels
        _write(target, name, model, ready, shapes, solids, tex, credit, put, notes)
    finally:
        if scratch:
            scratch.cleanup()
    manifest = _manifest(model, target, t, name, levels, lods, shapes, tex, credit, files, notes, folder)
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    text = [
        model.name,
        "",
        "Credit line to show with any use of this model:",
        credit["credit"] or "none needed",
        "",
    ]
    text += [credit["share_alike_note"], ""] if credit["share_alike"] else []
    text += credit["terms"] + ([""] if credit["terms"] else [])
    copied = model.copied_pictures()
    text += ["Pictures whose pixels are in the textures:"] + ([] if copied else ["none", ""])
    for c in copied:
        alike = "share-alike" if c["share_alike"] else "not share-alike"
        text.append(f"{c['picture']} | {c['license']}, {alike} | {c.get('attribution') or c['source']}")
        text.append(f"  in materials: {', '.join(c['materials'])}")
        text.append(f"  on parts: {', '.join(c['parts'])}")
    text += [""] if copied else []
    text.append("All sources, those that were only measured or read included:")
    for k, p in model.sources.items():
        text.append(
            " | ".join(x for x in (k, p.source, p.source_id, p.url, p.license.id, p.license.url) if x)
        )
    (folder / "CREDITS.txt").write_text("\n".join(text).rstrip() + "\n")
    return manifest


def _write(target, name, model, ready, shapes, solids, tex, credit, put, notes) -> None:
    levels = [f"LOD{i}" for i in range(len(ready))]
    if target in ("gltf", "three", "godot", "blender"):
        first = ready[0]
        if target == "godot":
            ready = [_harmless(m) for m in ready]
            first = ready[0]
            if shapes:
                inside = Node("collision", collide=False)
                inside.add(*(replace(s, name=f"{s.name}-convcolonly") for s in shapes))
                root = Node(first.root.name + "_scene", None).add(first.root, inside)
                first = replace(
                    first, root=root, materials={**first.materials, "collision": Material("collision")}
                )
        use = {
            "gltf": "opens in any glTF 2.0 reader",
            "godot": "copy into the project; nodes ending in -convcolonly become StaticBody3D on import",
            "blender": "File > Import > glTF 2.0; repeated parts share one mesh, evidence is in custom properties",
            "three": "GLTFLoader needs no decoder; repeated parts arrive as InstancedMesh",
        }[target]
        for i, m in enumerate([first, *ready[1:]]):
            data = glb(m, texture_limit=None)
            if target == "three":
                from .export_gltf import instanced, webp

                data = webp(instanced(data))
            file = f"{name}.glb" if i == 0 else f"{name}_LOD{i}.glb"
            put(
                file, levels[i], use if i == 0 else "the same place, lighter; swap in from its distance on"
            ).write_bytes(data)
        if shapes and target != "godot":
            solids = Model(
                name,
                Node("collision").add(*shapes),
                {"collision": Material("collision")},
                model.sources,
                model.frame,
            )
            what = "convex shapes for a physics engine, not for display"
            put(f"{name}_collision.glb", "collision", what).write_bytes(glb(solids))
        if target == "godot":
            notes += [
                "Godot makes its own mesh LODs on import; the LOD files are for swapping whole buildings with "
                "visibility ranges (HLOD).",
                "For baked light choose Light Baking: Static Lightmaps in the import dock, which makes the second UV set.",
            ]
        if target == "gltf":
            notes.append(
                "glTF has no ratified extension for levels of detail or collision, so each is a file."
            )
        if target == "three":
            notes += [
                "THREE.LOD takes the files with addLevel(scene, distance) and the distances under lods.",
                "Names and evidence of instanced parts are in userData.agentmap.parts, in instance order.",
            ]
    elif target in ("unreal", "unity"):
        _write_fbx(target, ready, solids, tex, credit, put, notes)
    elif target == "usd":
        from .export_usd import save_usd

        about = {
            **{k: v for k, v in credit.items() if v},
            "sources": {k: p.license.id for k, p in model.sources.items()},
        }
        path = put(f"{name}.usdc", "all", "variant set LOD on the root prim; textures lie beside it")
        put(f"{name}.usdz", "all", "the same in one file, for viewers and phones")
        save_usd(ready, path, tex.files, shapes, about=about)
        notes.append(
            "Collision is a hidden guide scope with UsdPhysics convex hulls; show it with the guide purpose."
        )
    elif target == "obj":
        _obj(
            ready[0],
            put(f"{name}.obj", "LOD0", "one object per part, grouped by kind; metres, y up"),
            tex.files,
            credit["credit"],
        )
        put(f"{name}.mtl", "materials", "read with the OBJ; holds the PBR extension (Pr, Pm, norm)")
        notes.append(
            "OBJ stores no unit, no instances and no evidence. Prefer gltf or usd where they can be read."
        )
    elif target == "cad":
        from .export_cad import draw, save_dxf
        from .export_ifc import ifc

        for d in draw(model):
            save_dxf(
                d,
                put(f"{name}_{d.name}.dxf", "drawing", f"{d.title}; 1 unit is 1 metre"),
                note=credit["credit"],
            )
        text = ifc(model, credit=credit["credit"])
        put(
            f"{name}.ifc", "model", "IFC4 elements by kind, evidence in property set AgentMap_Evidence"
        ).write_text(text)
        notes += [
            "Elevations: x runs along the side, y is height in the local frame. Plan and roof use the local frame.",
            "IFC shapes are triangulated surfaces for reference and coordination, not parametric walls.",
        ]


def _write_fbx(target, ready, solids, tex, credit, put, notes) -> None:
    from .export_fbx import Thing, fbx

    unreal = target == "unreal"
    materials = {}
    for m in ready:
        materials.update(m.materials)
    short = {k: f"M_{_plain(k, 'material')}" for k in materials}
    if len(set(short.values())) < len(short):
        short = {k: f"{v}_{i}" for i, (k, v) in enumerate(short.items())}
    renamed = {short[k]: v for k, v in materials.items()}
    pictures = {short[k]: v for k, v in tex.files.items()}
    assets = [_assets(m) for m in ready]
    options = dict(
        up="z" if unreal else "y",
        basis=None if unreal else UNITY,
        color="linear" if unreal else "srgb",
        comment=credit["credit"],
    )
    for asset, full in assets[0].items():
        mesh = f"SM_{asset}" if unreal else asset
        chain = [full, *(a[asset] for a in assets[1:] if asset in a)]
        things = []
        for i, g in enumerate(chain):
            g = Geo({short[k]: p for k, p in g.parts.items()})
            things.append(Thing(f"{mesh}_LOD{i}" if len(chain) > 1 else mesh, g))
        hulls = solids.get(asset, [])
        if len(chain) > 1:
            # The group must not carry the name of a mesh inside it: Unreal 5.5 then loses the collision.
            things = [Thing(f"{mesh}_LODGroup" if unreal else mesh, None, things, lod_group=unreal)]
        if unreal:
            things += [
                Thing(f"UCX_{mesh}{'_LOD0' if len(chain) > 1 else ''}_{i:02d}", h)
                for i, h in enumerate(hulls)
            ]
        use = (
            "import with Import LODs and Collision on; drop at 0,0,0 to keep places true to each other"
            if unreal
            else "drag into Assets; the _LOD names make a LOD Group; place at 0,0,0"
        )
        put(f"{mesh}.fbx", "all" if unreal else "LODs", use, collision_shapes=len(hulls)).write_bytes(
            fbx(things, renamed, pictures, **options)
        )
        if hulls and not unreal:
            things = [Thing(f"{mesh}_collision_{i:02d}", h) for i, h in enumerate(hulls)]
            what = "one convex mesh per shape: give each a Mesh Collider with Convex on, and no renderer"
            put(f"{mesh}_collision.fbx", "collision", what).write_bytes(fbx(things, {}, **options))
    if unreal:
        notes += [
            "Normal maps have green pointing down (DirectX), as Unreal reads them.",
            "ORM textures: occlusion in red, roughness in green, metal in blue; switch sRGB off and set the "
            "compression to Masks. FBX cannot connect them, so the material needs that link by hand.",
            "Lightmap UVs are left to the importer (Generate Lightmap UVs), which spaces them for the chosen resolution.",
            "Materials with alpha clip or blend (see materials) take opacity from the alpha of BaseColor.",
            "With Nanite use LOD0 alone.",
        ]
    else:
        notes += [
            "MaskMap: metal in red, occlusion in green, smoothness in alpha. HDRP takes it as Mask Map; URP takes it "
            "both as Metallic Map (smoothness from metallic alpha) and as Occlusion Map. Switch sRGB off.",
            "Materials with alpha clip or blend (see materials) take opacity from the alpha of BaseColor.",
            "Set Normal maps to texture type Normal map. For baked light switch on Generate Lightmap UVs.",
        ]


def _manifest(model, target, t, name, levels, lods, shapes, tex, credit, files, notes, folder) -> dict:
    lo, hi = model.flat().bounds
    span = float(np.linalg.norm(hi - lo))
    out_levels = []
    for i, level in enumerate(levels):
        row: dict = {"level": i, **_count(level)}
        if i:
            e = lods[i - 1]
            d = switch_distance(e)
            row["error_m"] = e
            row["from_distance_m"] = round(d, 1)
            row["screen_height"] = round(span / (2 * d * math.tan(math.radians(FOV / 2))), 3)
        out_levels.append(row)
    for f in files:
        f["bytes"] = (folder / f["file"]).stat().st_size
    used = {k for level in levels for n, _, _ in level.root.walk() if n.geo for k in n.geo.parts}
    materials = []
    for k in sorted(used):
        m = next(level.materials[k] for level in levels if k in level.materials)
        row = {"name": k, "color_srgb": [round(float(c), 3) for c in m.color], "roughness": m.roughness}
        row |= {"metallic": m.metallic, "opacity": m.opacity, "covers_m": list(m.size)}
        row["alpha"] = "clip" if m.cutout else "blend" if m.opacity < 1 else "opaque"
        if any(m.emission):
            row["emission_srgb"] = list(m.emission)
        if tex.files.get(k):
            row["maps"] = {a: Path(b).name for a, b in tex.files[k].items()}
        if m.fact:
            row["fact"] = m.fact.as_dict()
        materials.append(row)
    textures = list(tex.info.values())
    if target in ("gltf", "godot", "blender", "three"):
        for x in textures:
            x["file"] = Path(x["file"]).name + " (inside the GLB)"
            if target == "three":
                x["bytes"] = None
    out = {
        "name": model.name,
        "target": target,
        "format": t.what,
        "generator": "agentmap forge",
        "unit": t.unit,
        "axes_after_import": t.axes,
        "size_m": [round(float(x), 3) for x in hi - lo],
        "bounds_east_north_up_m": [[round(float(x), 3) for x in p] for p in (lo, hi)],
        "origin_wgs84": model.frame.origin.model_dump(exclude_none=True) if model.frame else None,
        "files": files,
        "lods": out_levels,
        "lod_rule": "from_distance_m: nothing has moved by more than a pixel at 1080 lines and 60 degrees; "
        "screen_height: share of the screen the model fills there",
        "collision": {
            "shapes": len(shapes),
            "triangles": sum(s.geo.triangles for s in shapes),
            "form": "convex",
        },
        "materials": materials,
        "textures": textures,
        "texture_memory_mb": round(sum(x["size"][0] * x["size"][1] for x in textures) * 4 * 4 / 3 / 2**20, 2),
        "evidence": _evidence(model),
        **credit,
        "pictures_copied": model.copied_pictures(),
        "sources": {k: p.model_dump(mode="json", exclude_none=True) for k, p in model.sources.items()},
        "notes": notes,
    }
    if not shapes:
        del out["collision"]
    return out
