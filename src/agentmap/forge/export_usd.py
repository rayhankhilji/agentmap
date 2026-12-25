"""OpenUSD: Z up, metres, one prim per part, shared geometry as native instances, levels of detail as variants.

Materials are UsdPreviewSurface, which every renderer reads. Collision shapes are invisible guides carrying
UsdPhysics convex hulls, as Omniverse and Isaac Sim expect them. usd-core has a permissive licence (TOST-1.0,
Apache-2.0 with a changed trademark clause) but weighs 30 MB, so it is not part of the extra.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from agentmap.core import AgentMapError

from .geo import finish
from .glb import linear
from .scene import Material, Model, Node


def _pxr():
    try:
        import pxr.Usd  # noqa: F401
    except ImportError as e:
        raise AgentMapError(
            "the usd target needs OpenUSD: install the package usd-core (30 MB). Without it, target 'gltf' holds "
            "the same geometry"
        ) from e
    import pxr

    return pxr


def _ident(name: str, taken: set[str]) -> str:
    name = re.sub(r"\W", "_", name, flags=re.ASCII) or "part"
    name = "_" + name if name[0].isdigit() else name
    k, out = 0, name
    while out in taken:
        k += 1
        out = f"{name}_{k:03d}"
    taken.add(out)
    return out


def _material(stage, path: str, m: Material, files: dict[str, str]):
    from pxr import Gf, Sdf, UsdShade

    out = UsdShade.Material.Define(stage, path)
    s = UsdShade.Shader.Define(stage, path + "/Surface")
    s.CreateIdAttr("UsdPreviewSurface")
    out.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
    kinds = Sdf.ValueTypeNames

    def picture(name, file, space, **more):
        t = UsdShade.Shader.Define(stage, f"{path}/{name}")
        t.CreateIdAttr("UsdUVTexture")
        t.CreateInput("file", kinds.Asset).Set("./" + file)
        t.CreateInput("sourceColorSpace", kinds.Token).Set(space)
        t.CreateInput("wrapS", kinds.Token).Set("repeat")
        t.CreateInput("wrapT", kinds.Token).Set("repeat")
        for k, v in more.items():
            t.CreateInput(k, kinds.Float4).Set(Gf.Vec4f(*v))
        t.CreateInput("st", kinds.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        return t

    if files:
        reader = UsdShade.Shader.Define(stage, path + "/UV")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", kinds.String).Set("st")
        reader.CreateOutput("result", kinds.Float2)

    def plug(name, kind, value, texture=None, channel=None):
        i = s.CreateInput(name, kind)
        if texture is None:
            i.Set(value)
        else:
            t = kinds.Float3 if channel == "rgb" else kinds.Float
            i.ConnectToSource(texture.CreateOutput(channel, t))

    alpha = m.cutout or m.opacity < 1
    base = (
        picture("BaseColor", files["base"], "sRGB", scale=(1, 1, 1, m.opacity)) if "base" in files else None
    )
    plug("diffuseColor", kinds.Color3f, Gf.Vec3f(*linear(m.color)), base, "rgb")
    if alpha and base:
        plug("opacity", kinds.Float, 1.0, base, "a")
        if m.cutout:
            s.CreateInput("opacityThreshold", kinds.Float).Set(0.5)
    else:
        plug("opacity", kinds.Float, float(m.opacity))
    orm = picture("OcclusionRoughnessMetallic", files["orm"], "raw") if "orm" in files else None
    plug("roughness", kinds.Float, float(m.roughness), orm, "g")
    plug("metallic", kinds.Float, float(m.metallic), orm, "b")
    if orm:
        plug("occlusion", kinds.Float, 1.0, orm, "r")
    if "normal" in files:
        n = picture("Normal", files["normal"], "raw", scale=(2, 2, 2, 1), bias=(-1, -1, -1, 0))
        plug("normal", kinds.Normal3f, None, n, "rgb")
    if any(m.emission):
        plug("emissiveColor", kinds.Color3f, Gf.Vec3f(*linear(m.emission)))
    return out


def _mesh(stage, path: str, pos, idx, nor=None, st=None):
    from pxr import Sdf, UsdGeom, Vt

    mesh = UsdGeom.Mesh.Define(stage, path)
    pos = np.asarray(pos, np.float32)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pos))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(len(idx), 3))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(idx.reshape(-1).astype(np.int32)))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack([pos.min(0), pos.max(0)])))
    if nor is not None:
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(nor, np.float32)))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    if st is not None:
        p = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
        )
        p.Set(Vt.Vec2fArray.FromNumpy(np.asarray(st, np.float32)))
    return mesh


def _place(prim, m: np.ndarray) -> None:
    from pxr import Gf, UsdGeom

    if not np.allclose(m, np.eye(4)):
        UsdGeom.Xformable(prim).AddTransformOp().Set(Gf.Matrix4d(*m.T.reshape(-1).tolist()))


def save_usd(
    levels: list[Model],
    path: str | Path,
    textures: dict[str, dict[str, str]],
    shapes: list[Node],
    *,
    about: dict | None = None,
    package: bool = True,
) -> list[Path]:
    """Write `path` (.usdc or .usda) with one variant per level, and beside it a .usdz with everything inside."""
    _pxr()
    from pxr import Kind, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils

    path = Path(path)
    path.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    first = levels[0]
    top = "/" + _ident(first.name, set())
    root = UsdGeom.Xform.Define(stage, top)
    stage.SetDefaultPrim(root.GetPrim())
    Usd.ModelAPI(root).SetKind(Kind.Tokens.component)
    Usd.ModelAPI(root).SetAssetName(first.name)
    root.GetPrim().SetCustomDataByKey("agentmap", _plain(about or {}))
    UsdGeom.Scope.Define(stage, top + "/Materials")
    names, bound = set(), {}
    every = {k: m for level in levels for k, m in level.materials.items()}
    used = {
        k
        for level in levels
        for n, _, _ in level.root.walk()
        if n.geo
        for k, p in n.geo.parts.items()
        if len(p.f)
    }
    for k in sorted(used):
        bound[k] = _material(stage, f"{top}/Materials/{_ident(k, names)}", every[k], textures.get(k, {}))

    def mesh(parent: str, geo) -> None:
        inside: set[str] = set()
        for k, part in sorted(geo.parts.items()):
            pos, nor, uv, idx = finish(part)
            if not len(idx):
                continue
            m = every[k]
            st = uv / np.asarray(m.size, float) if textures.get(k) else None
            out = _mesh(stage, f"{parent}/{_ident(k, inside)}", pos, idx, nor, st)
            if m.two_sided:
                out.CreateDoubleSidedAttr(True)
            UsdShade.MaterialBindingAPI.Apply(out.GetPrim()).Bind(bound[k])

    def write(model: Model) -> None:
        count: dict[int, int] = {}
        for n, _, _ in model.root.walk():
            if n.geo:
                count[id(n.geo)] = count.get(id(n.geo), 0) + 1
        shared: dict[int, str] = {}
        taken: set[str] = set()

        def node(n: Node, parent: str, beside: set[str]) -> None:
            here = f"{parent}/{_ident(n.name, beside)}"
            x = UsdGeom.Xform.Define(stage, here)
            _place(x, n.matrix)
            info = {**n.extra, **({"kind": n.kind} if n.kind else {}), **(n.fact.as_dict() if n.fact else {})}
            if info:
                x.GetPrim().SetCustomDataByKey("agentmap", _plain(info))
            inside = {"Geometry"}
            if n.geo and n.geo.triangles:
                at = here + "/Geometry"
                if count[id(n.geo)] > 1:
                    if id(n.geo) not in shared:
                        proto = f"{top}/Prototypes/{_ident(n.name, taken)}"
                        stage.CreateClassPrim(f"{top}/Prototypes")
                        shared[id(n.geo)] = proto
                        UsdGeom.Xform.Define(stage, proto)
                        mesh(proto, n.geo)
                    g = UsdGeom.Xform.Define(stage, at)
                    # An inherit, not a reference: only class arcs see materials outside the shared prim.
                    g.GetPrim().GetInherits().AddInherit(shared[id(n.geo)])
                    g.GetPrim().SetInstanceable(True)
                else:
                    UsdGeom.Xform.Define(stage, at)
                    mesh(at, n.geo)
            for c in n.children:
                node(c, here, inside)

        node(model.root, top + "/Parts", set())

    UsdGeom.Scope.Define(stage, top + "/Parts")
    if len(levels) == 1:
        write(first)
    else:
        sets = root.GetPrim().GetVariantSets().AddVariantSet("LOD")
        for i, level in enumerate(levels):
            sets.AddVariant(f"LOD{i}")
            sets.SetVariantSelection(f"LOD{i}")
            with sets.GetVariantEditContext():
                write(level)
        sets.SetVariantSelection("LOD0")
    if shapes:
        scope = UsdGeom.Scope.Define(stage, top + "/Collision")
        UsdGeom.Imageable(scope).CreatePurposeAttr(UsdGeom.Tokens.guide)
        beside: set[str] = set()
        for n in shapes:
            p = n.geo.parts["collision"]
            pts = p.v @ n.matrix[:3, :3].T + n.matrix[:3, 3]
            out = _mesh(stage, f"{top}/Collision/{_ident(n.name, beside)}", pts, p.f)
            UsdPhysics.CollisionAPI.Apply(out.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(out.GetPrim()).CreateApproximationAttr("convexHull")
    stage.GetRootLayer().comment = str((about or {}).get("credit", ""))
    stage.GetRootLayer().Save()
    out = [path]
    if package:
        z = path.with_suffix(".usdz")
        z.unlink(missing_ok=True)
        if not UsdUtils.CreateNewUsdzPackage(Sdf.AssetPath(str(path)), str(z)):
            raise AgentMapError(f"OpenUSD could not write the package {z.name}")
        out.append(z)
    return out


def _plain(d: dict) -> dict:
    """Only what USD can store in a dictionary."""
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out[str(k)] = _plain(v)
        elif isinstance(v, (list, tuple)):
            out[str(k)] = ", ".join(map(str, v))
        elif isinstance(v, (str, bool, int, float)):
            out[str(k)] = v
        elif v is not None:
            out[str(k)] = str(v)
    return out
