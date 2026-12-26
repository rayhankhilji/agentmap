"""A surveyed scene as one 3D file: terrain, a block for every building, a strip for every street.

Written with forge's `Model`, so names, evidence and sources read like every other model here. Each building is an
object of its own that stands on its own origin. The colour says how its height is known, and so does the name of the
material: `height_measured`, `height_recorded` or `height_guessed`, which is see-through. Roofs are flat: the scene
knows the top of a building, seldom the shape of its roof.
"""

from __future__ import annotations

import math

import numpy as np

from agentmap.core import AgentMapError, Evidence, Workspace

from .model import Building, Road, Scene

SINK = 0.5  # metres that blocks reach into the ground, which is never quite level along a wall
LIFT = 0.12  # metres of a street above the terrain, so that neither hides the other
CELLS = 200  # of the terrain, along one side
PLACED = "metres; x east, y up, -z north; the origin is `center` on the ground"


def save(scene: Scene, workspace: Workspace | None = None) -> str:
    """Writes `blocks.glb` next to scene.json. Returns its path relative to the workspace."""
    from agentmap.forge.glb import glb

    return (workspace or Workspace()).write("ground", f"{scene.id}/blocks.glb", glb(model(scene, workspace)))


def model(scene: Scene, workspace: Workspace | None = None):
    """The scene as a forge `Model` in the scene's own frame: x east, y north, z up."""
    try:
        import mapbox_earcut  # noqa: F401, needed by forge to fill a polygon
    except ImportError as e:
        raise AgentMapError("the 3D file needs the forge extra: pip install 'agentmap[forge]'") from e
    from agentmap.forge.scene import Fact, Material, Model, Node

    ground = _Ground(scene, workspace or Workspace())
    out = Model(name=scene.id, root=Node(name="place"), frame=scene.frame)
    out.paint(
        Material("terrain", (0.62, 0.62, 0.57), 0.95),
        Material("street", (0.30, 0.30, 0.31), 0.9),
        Material("street_width_guessed", (0.45, 0.44, 0.42), 0.9),
        Material("height_measured", (0.80, 0.74, 0.62), 0.85),
        Material("height_recorded", (0.62, 0.70, 0.80), 0.85),
        Material("height_guessed", (0.86, 0.48, 0.36), 0.85, opacity=0.45),
    )

    def fact(q, provenance, note=""):
        used = [p for p in (provenance, q.provenance if q else None) if p]
        for p in used:
            out.sources.setdefault(p.source, p.model_copy(update={"source_id": None, "url": None}))
        return Fact(
            q.evidence if q else Evidence.ASSUMED,
            tuple(dict.fromkeys(p.source for p in used)),
            note,
            q.error if q else None,
        )

    if scene.terrain:
        made = scene.terrain.provenance
        out.sources.setdefault(made.source, made)
        about = Fact(Evidence.MEASURED, (made.source,))
    else:
        about = Fact(Evidence.ASSUMED, note="no elevation known here: drawn level")
    out.root.add(Node(name="terrain", kind="terrain", geo=ground.mesh(), fact=about))

    blocks = Node(name="buildings")
    for b in scene.buildings:
        if b.has_parts or b.height is None:
            continue
        geo, origin = _block(b)
        if geo is None:
            continue
        low, high = b.height.range95 or (None, None)
        extra = {"id": b.id, "use": b.use, "part_of": b.part_of, "height_m": b.height.value}
        extra |= {
            "height_error_m": b.height.error,
            "height_range95_m": [low, high] if low is not None else None,
        }
        extra["height_known_well_enough"] = not b.height.vague
        node = Node(
            name=f"{b.name or b.use or 'building'} [{b.id}]",
            kind="building",
            geo=geo.material(paint(b)),
            matrix=origin,
            extra={k: v for k, v in extra.items() if v is not None},
            fact=fact(b.height, b.provenance, b.height.method),
        )
        blocks.add(node)
    streets = Node(name="streets")
    for r in scene.roads:
        if r.level < 0 or r.kind.startswith("rail") or len(r.line) < 2:
            continue
        guessed = r.width is None or r.width.evidence == Evidence.ASSUMED
        geo = _strip(r, width(r), ground, "street_width_guessed" if guessed else "street")
        extra = {"id": r.id, "use": r.kind, "width_m": width(r)}
        note = "" if r.width else "no width known: drawn as wide as such ways usually are"
        streets.add(
            Node(
                name=f"{r.name or r.kind} [{r.id}]",
                kind="street",
                geo=geo,
                extra=extra,
                fact=fact(r.width, r.provenance, note),
            )
        )
    out.root.add(*(n for n in (blocks, streets) if n.children))
    return out


def paint(b: Building) -> str:
    if b.height.vague or b.height.evidence == Evidence.ASSUMED:
        return "height_guessed"
    return "height_measured" if b.height.evidence == Evidence.MEASURED else "height_recorded"


def width(r: Road) -> float:
    if r.width:
        return r.width.value
    return 1.5 if r.kind in ("footway", "path", "steps", "cycleway", "pedestrian") else 4.0


def _block(b: Building):
    """The outline raised to the height, around a corner of its own, and where that corner stands."""
    from agentmap.forge.geo import Geo
    from agentmap.forge.ops import extrude
    from agentmap.forge.scene import at

    corner = np.min([np.min(np.asarray(p.outer, float)[:, :2], axis=0) for p in b.polygons], axis=0)
    low, solids = b.base if b.base >= 1 else -SINK, []
    for p in b.polygons:
        rings = [_open(np.asarray(r, float)[:, :2] - corner) for r in (p.outer, *p.holes)]
        if len(rings[0]) < 3 or b.height.value <= low:
            continue
        solids.append(
            extrude(rings[0], low, b.height.value, "block", holes=[r for r in rings[1:] if len(r) > 2])
        )
    return (Geo.join(solids) if solids else None), at(*corner, b.ground_z or 0.0)


def _open(ring: np.ndarray) -> np.ndarray:
    """Without corners that repeat the one before, the closing one included."""
    return ring[np.hypot(*(ring - np.roll(ring, 1, axis=0)).T) > 1e-3]


def _strip(r: Road, wide: float, ground: _Ground, material: str):
    """A band along the centreline, laid on the terrain, with mitred corners."""
    import shapely

    from agentmap.forge.geo import Geo

    line = shapely.segmentize(shapely.LineString([p[:2] for p in r.line]), max(ground.step, 2.0))
    p = shapely.get_coordinates(line)
    p = p[np.r_[True, np.hypot(*np.diff(p, axis=0).T) > 1e-3]]
    if len(p) < 2:
        return None
    d = np.diff(p, axis=0)
    d /= np.hypot(*d.T)[:, None]
    n = np.column_stack([-d[:, 1], d[:, 0]])
    a, b = np.vstack([n[:1], n]), np.vstack([n, n[-1:]])
    side = (a + b) / np.maximum(1 + (a * b).sum(1), 0.5)[:, None]  # at sharp bends the mitre stays short
    # As many points across as the terrain has, or its triangles would stick out of a wide street.
    across = np.linspace(0.5, -0.5, 1 + math.ceil(wide / ground.step)) * wide
    rows = (p[:, None] + side[:, None] * across[None, :, None]).reshape(-1, 2)
    k = len(across)
    i = (np.arange(len(p) - 1)[:, None] * k + np.arange(k - 1)).ravel()
    f = np.vstack([np.column_stack([i + 1, i + k + 1, i]), np.column_stack([i + k + 1, i + k, i])])
    return Geo.of(material, np.column_stack([rows, ground.at(rows) + LIFT]), f, rows)


class _Ground:
    """The terrain on a grid coarse enough to draw. Holes are filled from the nearest cell that is known."""

    def __init__(self, scene: Scene, ws: Workspace):
        from scipy.ndimage import distance_transform_edt

        from .render import _grid

        self.half = scene.size_m[0] / 2
        n = min(CELLS, max(2, round(scene.size_m[0] / 2))) + 1
        self.axis = np.linspace(-self.half, self.half, n)
        self.step = self.axis[1] - self.axis[0]
        self.gx, self.gy = np.meshgrid(self.axis, self.axis)
        z = _grid(scene, "terrain", ws, self.gx, self.gy) if scene.terrain else np.zeros(self.gx.shape)
        known = np.isfinite(z)
        if not known.any():
            z, known = np.zeros(self.gx.shape), np.ones(self.gx.shape, bool)
        near = distance_transform_edt(~known, return_distances=False, return_indices=True)
        self.z = z[tuple(near)]

    def at(self, xy: np.ndarray) -> np.ndarray:
        """Height of the drawn triangles, which between the points of the grid is not the same as the terrain."""
        t = np.clip((xy + self.half) / self.step, 0, len(self.axis) - 1.000001)
        (c, r), (u, v) = t.astype(int).T, (t % 1).T
        a, b, d, e = self.z[r, c], self.z[r, c + 1], self.z[r + 1, c], self.z[r + 1, c + 1]
        return np.where(u >= v, a + u * (b - a) + v * (e - b), a + v * (d - a) + u * (e - d))

    def mesh(self):
        from agentmap.forge.geo import Geo

        n = len(self.axis)
        i = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
        v = np.column_stack([self.gx.ravel(), self.gy.ravel(), self.z.ravel()])
        f = np.vstack([np.column_stack([i, i + 1, i + n + 1]), np.column_stack([i, i + n + 1, i + n])])
        return Geo.of("terrain", v, f, v[:, :2])
