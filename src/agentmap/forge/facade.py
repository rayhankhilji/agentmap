"""Walls and what sits in them.

An `Element` is drawn once around its own origin (bottom centre, z = 0 on the wall face, z towards the street) and
knows the opening it needs. Placing it cuts the wall, builds the reveal and adds an instance.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace

import numpy as np

from agentmap.core import AgentMapError

from .geo import Geo
from .ops import face, ribbon, sweep
from .plane import Plane
from .scene import Fact, Node, at
from .shape import ccw, rect

# Turns plan drawings (x right, y into the wall, z up) into wall drawings (u, v up, w out).
PLAN = np.array([[1.0, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])


@dataclass
class Element:
    name: str
    geo: Geo
    kind: str = ""
    cut: np.ndarray | None = None  # outline of the hole in the wall, around the element's origin
    reveal: float = 0.0  # depth of the hole
    collide: bool = True

    def plus(self, *geos: Geo) -> Element:
        """The same element with more geometry on it."""
        return replace(self, geo=Geo.join([self.geo, *geos]))


@dataclass
class Facade:
    """One flat wall. `outline` may be any polygon in (u, v), so gables and steps are fine."""

    outline: np.ndarray
    material: str
    name: str = "wall"
    fact: Fact | None = None
    holes: list[np.ndarray] = field(default_factory=list)
    reveals: list[Geo] = field(default_factory=list)
    nodes: list[Node] = field(default_factory=list)

    @classmethod
    def box(cls, width: float, height: float, material: str, name: str = "wall", base: float = 0.0,
            fact: Fact | None = None) -> Facade:  # fmt: skip
        return cls(rect(width, height - base, width / 2, base), material, name, fact)

    def place(
        self,
        element: Element,
        u: float | Iterable[float],
        v: float = 0.0,
        w: float = 0.0,
        *,
        fact: Fact | None = None,
        reveal_material: str | None = None,
        name: str | None = None,
        mirror: bool = False,
    ) -> Facade:
        """Put an element at one or many positions along the wall, standing at height v."""
        for x in np.atleast_1d(np.asarray(u, float)):
            m = at(float(x), v, w)
            if mirror:
                m = m @ np.diag([-1.0, 1, 1, 1])
            if element.cut is not None:
                cut = ccw((element.cut * ((-1, 1) if mirror else (1, 1))) + (x, v))
                self.holes.append(cut)
                stone = reveal_material or self.material
                self.reveals.append(ribbon(cut, -element.reveal, 0.0, stone, inward=True))
            if element.geo.parts:
                self.nodes.append(
                    Node(
                        name or element.name,
                        element.geo,
                        m,
                        kind=element.kind,
                        fact=fact,
                        up="y",
                        collide=element.collide,
                    )  # fmt: skip
                )
        return self

    def cut(self, outline, reveal: float = 0.0, material: str | None = None) -> Facade:
        """An empty opening; `reveal` metres of its sides are built."""
        o = ccw(outline)
        self.holes.append(o)
        if reveal:
            self.reveals.append(ribbon(o, -reveal, 0.0, material or self.material, inward=True))
        return self

    def add(
        self, geo: Geo, name: str, kind: str = "", fact: Fact | None = None, collide: bool = True
    ) -> Facade:
        """Geometry drawn directly in (u, v, w)."""
        self.nodes.append(Node(name, geo, kind=kind, fact=fact, up="y", collide=collide))
        return self

    def build(self) -> Geo:
        """The wall face with its holes, and their reveals."""
        from shapely.geometry import MultiPolygon, Polygon
        from shapely.ops import unary_union

        wall = Polygon(self.outline)
        if not wall.is_valid:
            raise AgentMapError(f"{self.name}: the wall outline crosses itself")
        solid = (
            wall.difference(unary_union([Polygon(h).buffer(0) for h in self.holes])) if self.holes else wall
        )
        polys = list(solid.geoms) if isinstance(solid, MultiPolygon) else [solid]
        faces = [
            face(
                np.array(p.exterior.coords)[:-1],
                self.material,
                [np.array(i.coords)[:-1] for i in p.interiors],
            )
            for p in polys
            if p.area > 1e-6
        ]
        return Geo.join(faces + self.reveals)

    def node(self, plane: Plane | None = None) -> Node:
        """The finished wall, standing on its plane in the local frame."""
        m = plane.matrix if plane else np.eye(4)
        return Node(self.name, self.build(), m, list(self.nodes), kind="wall", fact=self.fact, up="y")


def ledge(
    width: float, profile, material: str, depth: float = 0.0, v: float = 0.0, returns: bool = True
) -> Geo:
    """A moulded shelf on the wall, centred on u = 0: sills, hoods, balcony slabs, impost bands, capitals.

    `profile` is (out, up) from bottom to top. The moulding wraps around both ends when `returns` is set.
    `depth` is how far the block behind the moulding stands out already.
    """
    a = width / 2
    prof = np.asarray(profile, float) + (0, v)
    if returns:
        path = [(-a, 0.0), (-a, -depth), (a, -depth), (a, 0.0)]
        if depth < 1e-6:
            # Without a block the ends start at the wall: a hair of depth gives the corner its direction.
            path = [(-a, 0.0), (-a, -1e-4), (a, -1e-4), (a, 0.0)]
    else:
        path = [(-a, -depth), (a, -depth)]
    body = sweep(path, prof, material, caps=not returns)
    lids = []
    for k, down in ((0, True), (-1, False)):
        o = float(prof[k, 0])
        if depth + o > 1e-3:
            b = a + (o if returns else 0)
            lids.append(
                face([(-b, -depth - o), (b, -depth - o), (b, 0), (-b, 0)], material, z=prof[k, 1], down=down)
            )
    return Geo.join([body, *lids]).transform(PLAN)
