"""A model: named parts in a tree, their materials, and where each one comes from."""

from __future__ import annotations

import io
import re
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from textwrap import shorten

import numpy as np

from agentmap.core import AgentMapError, Evidence, Frame, Provenance

from .geo import Geo


@dataclass(frozen=True)
class Fact:
    """Why something looks the way it does. `sources` are keys of `Model.sources`; `error` is in metres."""

    evidence: Evidence = Evidence.ASSUMED
    sources: tuple[str, ...] = ()
    note: str = ""
    error: float | None = None

    def __post_init__(self):
        object.__setattr__(self, "evidence", Evidence(self.evidence))
        object.__setattr__(self, "sources", tuple(self.sources))

    def as_dict(self) -> dict:
        d = {
            "evidence": str(self.evidence),
            "sources": list(self.sources),
            "note": self.note,
            "error_m": self.error,
        }
        return {k: v for k, v in d.items() if v not in ("", None, [])}


def _guess(fact: Fact | None) -> bool:
    return fact is not None and fact.evidence == Evidence.ASSUMED


def family(name: str) -> str:
    """The name without its number: window_012 is one of the parts called window."""
    return re.sub(r"[_\-. ]?\d+$", "", name)


@dataclass
class Material:
    """A physically based surface. Colours are sRGB 0 to 1, as picked from a picture.

    Textures are image arrays, files or the bytes of a PNG or JPEG file, covering `size` metres (width, height) and repeating:
    `texture` base colour, `normal` tangent-space (OpenGL, green up), `orm` occlusion/roughness/metal.
    """

    name: str
    color: tuple[float, float, float] = (0.8, 0.8, 0.8)
    roughness: float = 0.8
    metallic: float = 0.0
    opacity: float = 1.0
    emission: tuple[float, float, float] = (0.0, 0.0, 0.0)
    texture: np.ndarray | Path | str | bytes | None = None
    normal: np.ndarray | Path | str | None = None
    orm: np.ndarray | Path | str | None = None
    size: tuple[float, float] = (1.0, 1.0)
    cutout: bool = False  # the texture's alpha cuts holes
    two_sided: bool = False
    fact: Fact | None = None
    reflect: float = 0.04  # share of light mirrored head-on: 0.04 one pane or varnish, 0.15 double glazing
    unlit: bool = False  # shown as it is, for photographs that carry their own light
    pictures: tuple[str, ...] = ()  # keys of `Model.sources` whose pixels were copied into the textures

    def pixels(self) -> np.ndarray | None:
        """The base colour texture as an array, however it is held."""
        if self.texture is None or isinstance(self.texture, np.ndarray):
            return self.texture
        from PIL import Image

        with Image.open(io.BytesIO(self.texture) if isinstance(self.texture, bytes) else self.texture) as im:
            return np.asarray(im.convert("RGB"))

    def pack(self) -> None:
        """Holds the base colour texture as the JPEG or PNG that the file will carry: a tenth of the memory."""
        if isinstance(self.texture, np.ndarray):
            from .glb import image_bytes

            self.texture = image_bytes(self.texture)[0]


@dataclass
class Node:
    """A thing with a name. Nodes that hold the same `Geo` object are exported as instances of one mesh."""

    name: str
    geo: Geo | None = None
    matrix: np.ndarray = field(default_factory=lambda: np.eye(4))
    children: list[Node] = field(default_factory=list)
    kind: str = ""  # wall, window, door, roof, balcony, ... : what an engine or a script selects by
    fact: Fact | None = None  # None: the same as the parent
    extra: dict = field(default_factory=dict)
    collide: bool = True
    up: str = "z"  # "y" for parts drawn on a wall (u, v, w); keeps every exported mesh upright on its own

    def add(self, *nodes: Node) -> Node:
        self.children.extend(nodes)
        return self

    def walk(
        self, parent: np.ndarray | None = None, fact: Fact | None = None
    ) -> Iterator[tuple[Node, np.ndarray, Fact]]:
        """Every node below and including this one, with its world matrix and its effective evidence."""
        m = self.matrix if parent is None else parent @ self.matrix
        fact = self.fact or fact or Fact()
        yield self, m, fact
        for c in self.children:
            yield from c.walk(m, fact)

    def find(self, name: str) -> Node:
        for n, _, _ in self.walk():
            if n.name == name:
                return n
        raise AgentMapError(f"no part named {name!r}")


def at(x=0.0, y=0.0, z=0.0, turn: float = 0.0) -> np.ndarray:
    """A matrix that turns by `turn` degrees around z, then moves."""
    a = np.radians(turn)
    m = np.eye(4)
    m[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    m[:3, 3] = (x, y, z)
    return m


@dataclass
class Model:
    """Everything needed to export a place: geometry in a local east-north-up frame, materials, evidence."""

    name: str
    root: Node
    materials: dict[str, Material] = field(default_factory=dict)
    sources: dict[str, Provenance] = field(default_factory=dict)
    frame: Frame | None = None

    def paint(self, *materials: Material) -> Model:
        for m in materials:
            self.materials[m.name] = m
        return self

    def flat(self) -> Geo:
        """All parts as one geometry in the local frame."""
        return Geo.join(n.geo.transform(m) for n, m, _ in self.root.walk() if n.geo)

    def check(self) -> list[str]:
        """Problems that would embarrass an export. Empty means none found."""
        problems, used, seen = [], set(), set()
        for n, m, fact in self.root.walk():
            if not np.isfinite(m).all():
                problems.append(f"{n.name}: transform is not finite")
            for s in fact.sources:
                if s not in self.sources:
                    problems.append(f"{n.name}: source {s!r} is not listed in the model's sources")
            if n.geo and id(n.geo) not in seen:
                seen.add(id(n.geo))
                used.update(n.geo.parts)
                for k, p in n.geo.parts.items():
                    if not np.isfinite(p.v).all():
                        problems.append(f"{n.name}: {k} has corners that are not finite")
        for k in sorted(used & set(self.materials)):
            for s in self.materials[k].pictures:
                if s not in self.sources:
                    problems.append(
                        f"material {k!r} holds pixels of {s!r}, which is not in the model's sources"
                    )
        problems += [f"material {k!r} is used but not defined" for k in sorted(used - set(self.materials))]
        return list(dict.fromkeys(problems))

    def summary(self) -> dict:
        kinds, evidence, meshes, tris = {}, {}, {}, 0
        for n, _, fact in self.root.walk():
            if n.kind:
                kinds[n.kind] = kinds.get(n.kind, 0) + 1
            if n.geo:
                evidence[str(fact.evidence)] = evidence.get(str(fact.evidence), 0) + 1
                meshes[id(n.geo)] = n.geo.triangles
                tris += n.geo.triangles
        lo, hi = self.flat().bounds
        return {
            "name": self.name,
            "size_m": [round(float(x), 2) for x in hi - lo],
            "triangles_drawn": tris,
            "triangles_stored": sum(meshes.values()),
            "meshes": len(meshes),
            "parts": kinds,
            "evidence": evidence,
            "materials": sorted(self.materials),
        }

    def made_up(self) -> list[str]:
        """What the model itself says is assumed: materials in use and parts, each with the reason given."""
        used = {m for n, _, _ in self.root.walk() if n.geo for m in n.geo.parts}
        found = {(m.name, m.fact.note) for k, m in self.materials.items() if k in used and _guess(m.fact)}
        found |= {(family(n.name), n.fact.note) for n, _, _ in self.root.walk() if _guess(n.fact)}
        return [
            f"{name}: {shorten(note, 100, placeholder=' ...')}" if note else name
            for name, note in sorted(found)
        ]

    def copied_pictures(self) -> list[dict]:
        """Every picture whose pixels are in this model, with its terms and the materials and parts that show it."""
        where: dict[str, tuple[set, set]] = {}
        for node, _, _ in self.root.walk():
            for m in node.geo.parts if node.geo else ():
                for key in self.materials[m].pictures if m in self.materials else ():
                    where.setdefault(key, (set(), set()))
                    where[key][0].add(m)
                    where[key][1].add(node.name)
        out = []
        for key, (materials, parts) in sorted(where.items()):
            p = self.sources[key]
            out.append({
                "picture": key, "source": p.source, "source_id": p.source_id, "url": p.url,
                "license": p.license.id, "license_url": p.license.url, "attribution": p.license.attribution,
                "share_alike": p.license.share_alike, "materials": sorted(materials), "parts": sorted(parts),
            })  # fmt: skip
        return [{k: v for k, v in d.items() if v is not None} for d in out]

    def with_materials(self, **changes) -> Model:
        """A copy with some fields of materials changed: `with_materials(stone={"roughness": 0.6})`."""
        mats = {k: replace(m, **changes.get(k, {})) for k, m in self.materials.items()}
        return replace(self, materials=mats)
