"""True-scale line drawings: plan, roof and elevations as DXF, in metres, on named layers.

Lines are the real edges of the model: outlines, folds, openings and changes of material. What lies behind
something else is left out. Each visible end is found to a tenth of a millimetre by casting rays, so lines meet.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from agentmap.core import AgentMapError

from .export_lod import _unit_normals
from .scene import Model

# kind -> layer, AutoCAD colour, line weight in 1/100 mm. Names follow the AIA discipline-major pattern.
LAYERS = {
    "wall": ("A-WALL", 7, 18),
    "window": ("A-GLAZ", 4, 13),
    "door": ("A-DOOR", 3, 18),
    "roof": ("A-ROOF", 6, 18),
    "cornice": ("A-DETL", 8, 13),
    "moulding": ("A-DETL", 8, 13),
    "railing": ("A-HRAL", 2, 13),
    "column": ("A-COLS", 7, 18),
    "stair": ("A-FLOR-STRS", 2, 13),
    "road": ("C-ROAD", 8, 13),
    "tree": ("L-PLNT", 3, 13),
}
OTHER = ("A-DETL-GENF", 9, 13)
OUTLINE, CUT, HATCH = ("A-ELEV-OTLN", 7, 50), ("A-WALL-CUT", 7, 50), ("A-WALL-PATT", 253, 5)
TEXT, DIMS = ("A-ANNO-TEXT", 7, 18), ("A-ANNO-DIMS", 1, 13)
COMPASS = ("north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west")


@dataclass
class Drawing:
    """Lines in metres. `lines` maps a layer to an n x 2 x 2 array; `cut` and `outline` are shapely areas."""

    name: str
    title: str
    lines: dict[tuple, np.ndarray]
    outline: object
    cut: object = None


class Edges:
    """The edges of a model that a draughtsman would draw, ready to be seen from any side."""

    def __init__(self, model: Model, fold: float = 20.0):
        from embreex.mesh_construction import TriangleMesh
        from embreex.rtcore_scene import EmbreeScene

        tris, ends, n1, n2, kinds, looks = [], [], [], [], [], []
        look: dict[tuple, int] = {}
        known: dict = {}
        self.kinds: list[str] = []
        for node, m, _ in model.root.walk():
            if not node.geo or not node.geo.triangles:
                continue
            if id(node.geo) not in known:
                known[id(node.geo)] = _edges(node.geo)
            tri, edge, a, b, mat = known[id(node.geo)]
            key = [look.setdefault((node.kind, k), len(look)) for k in node.geo.parts]
            looks.append(np.array(key)[mat])
            turn = np.linalg.inv(m[:3, :3]).T
            world = tri @ m[:3, :3].T + m[:3, 3]
            if np.linalg.det(m[:3, :3]) < 0:
                world = world[:, ::-1]
            tris.append(world)
            ends.append(edge @ m[:3, :3].T + m[:3, 3])
            for out, n in ((n1, a), (n2, b)):
                n = n @ turn.T
                out.append(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12))
            if node.kind not in self.kinds:
                self.kinds.append(node.kind)
            kinds.append(np.full(len(edge), self.kinds.index(node.kind)))
        if not tris:
            raise AgentMapError(f"model {model.name!r} has no geometry to draw")
        self.tri = np.concatenate(tris)
        self.look, self.normal = np.concatenate(looks), _unit_normals(self.tri)[0]
        self.ends, self.kind = np.concatenate(ends), np.concatenate(kinds)
        self.n1, self.n2 = np.concatenate(n1), np.concatenate(n2)
        both = (np.abs(self.n1).sum(1) > 0) & (np.abs(self.n2).sum(1) > 0)
        self.sharp = ~both | ((self.n1 * self.n2).sum(1) < math.cos(math.radians(fold)))
        self._scene = EmbreeScene()
        self._mesh = TriangleMesh(self._scene, self.tri.astype(np.float32))

    def seen(self, axes: np.ndarray, below: float | None = None, step: float = 0.03) -> dict[int, np.ndarray]:
        """Visible lines per kind, looking along -axes[2]; rows of `axes` are right, up and towards the viewer.
        `below` removes everything nearer to the viewer than that distance along axes[2]."""
        view = axes[2]
        c1, c2 = self.n1 @ view, self.n2 @ view
        # An edge is drawn when it is a fold with a side that can be seen, or the rim of something round.
        front = (c1 > 1e-3) | (c2 > 1e-3) | (np.abs(self.n1).sum(1) == 0) | (np.abs(self.n2).sum(1) == 0)
        pick = (self.sharp & front) | (c1 * c2 < -1e-6)
        q, kind = self.ends[pick] @ axes.T, self.kind[pick]
        if below is not None:
            za, zb = q[:, 0, 2], q[:, 1, 2]
            keep = np.minimum(za, zb) < below - 1e-6
            q, kind = q[keep], kind[keep]
            for i, j in ((0, 1), (1, 0)):
                over = q[:, i, 2] > below
                t = (below - q[over, j, 2]) / (q[over, i, 2] - q[over, j, 2])
                q[over, i] = q[over, j] + t[:, None] * (q[over, i] - q[over, j])
        length = np.linalg.norm(q[:, 1, :2] - q[:, 0, :2], axis=1)
        q, kind, length = q[length > 1e-4], kind[length > 1e-4], length[length > 1e-4]
        if not len(q):
            return {}
        count = np.maximum(np.ceil(length / step).astype(int), 2)
        who = np.repeat(np.arange(len(q)), count)
        first = np.concatenate([[0], np.cumsum(count)[:-1]])
        t = (np.arange(len(who)) - first[who] + 0.5) / count[who]
        side = np.column_stack([-(q[:, 1, 1] - q[:, 0, 1]), q[:, 1, 0] - q[:, 0, 0]]) / length[:, None]

        top = float((self.tri @ view).max()) + 1 if below is None else below - 1e-6
        look = np.broadcast_to(-view, (len(q), 3))

        def beside(who, p, s):
            """What the viewer sees just next to a point: how high it is, the way it faces, and what it is."""
            o = np.column_stack([p[:, :2] + side[who] * s, np.full(len(p), top)]) @ axes
            hit = self._scene.run(
                o.astype(np.float32),
                look[:1].repeat(len(o), 0).astype(np.float32),
                output=True,
                dists=np.full(len(o), 1e5, np.float32),
            )
            i = hit["primID"]
            normal = np.where((i >= 0)[:, None], self.normal[i], 0)
            # A back side seen from the front means that the cut went through something solid here.
            inside = (i >= 0) & (normal @ view < -1e-3) & (below is not None)
            z = np.where(i >= 0, top - hit["tfar"], -np.inf)
            return np.where(inside, np.inf, z), normal, np.where(i >= 0, self.look[i], -1)

        def visible(who, t):
            p = q[who, 0] + t[:, None] * (q[who, 1] - q[who, 0])
            reach = 4e-4
            za, na, ma = beside(who, p, reach)
            zb, nb, mb = beside(who, p, -reach)
            near = (za <= p[:, 2] + 3e-3) | (zb <= p[:, 2] + 3e-3)
            # Where the same flat surface goes on across the line, there is nothing to draw.
            across = (na * np.column_stack([side[who] * -2 * reach, np.zeros(len(p))]).dot(axes)).sum(1)
            both = np.isfinite(za) & np.isfinite(zb)
            step = (
                np.where(both, za, 0)
                - np.where(both, zb, 0)
                + across / np.where(np.abs(na @ view) < 1e-3, np.inf, -(na @ view))
            )
            same = both & (ma == mb) & ((na * nb).sum(1) > 0.9998) & (np.abs(step) < 4e-4)
            return near & ~same

        on = visible(who, t)
        start = np.zeros(len(who), bool)
        start[first] = True
        flips = np.flatnonzero((on[1:] != on[:-1]) & ~start[1:]) + 1
        lo, hi, was = t[flips - 1].copy(), t[flips].copy(), on[flips - 1]
        for _ in range(9):
            mid = (lo + hi) / 2
            same = visible(who[flips], mid) == was
            lo, hi = np.where(same, mid, lo), np.where(same, hi, mid)
        change = (lo + hi) / 2
        # Cut every edge at its changes and keep the visible pieces.
        begins, stops, owner = [], [], []
        a = np.flatnonzero(on & (start | np.concatenate([[True], ~on[:-1]])))
        last = np.concatenate([start[1:], [True]])
        b = np.flatnonzero(on & (last | np.concatenate([~on[1:], [True]])))
        at = dict(zip(flips.tolist(), change.tolist(), strict=True))
        for i, j in zip(a.tolist(), b.tolist(), strict=True):
            begins.append(0.0 if start[i] else at[i])
            stops.append(1.0 if last[j] else at[j + 1])
            owner.append(who[i])
        if not owner:
            return {}
        owner, begins, stops = np.array(owner), np.array(begins)[:, None], np.array(stops)[:, None]
        d = q[owner, 1, :2] - q[owner, 0, :2]
        seg = np.stack([q[owner, 0, :2] + begins * d, q[owner, 0, :2] + stops * d], 1)
        return {k: tidy(seg[kind[owner] == k]) for k in np.unique(kind[owner])}

    def section(self, z: float):
        """The solid area cut at height z, and open cut lines where a thing has no thickness."""
        import shapely

        d = self.tri[..., 2] - z
        d[np.abs(d) < 1e-7] = 1e-7
        cross = (d > 0).any(1) & (d < 0).any(1)
        tri, d = self.tri[cross], d[cross]
        pts = []
        for i in range(3):
            j = (i + 1) % 3
            gap = d[:, i] - d[:, j]
            t = np.where(d[:, i] * d[:, j] < 0, d[:, i] / np.where(gap == 0, 1, gap), np.nan)
            pts.append(tri[:, i, :2] + t[:, None] * (tri[:, j, :2] - tri[:, i, :2]))
        p = np.stack(pts, 1)
        seg = p[~np.isnan(p[..., 0])].reshape(-1, 2, 2)
        seg = seg[np.linalg.norm(seg[:, 0] - seg[:, 1], axis=1) > 1e-5]
        lines = shapely.linestrings(np.round(seg, 5))
        rings = shapely.get_parts(shapely.polygonize([shapely.unary_union(lines)]))
        # A face of the drawing is solid when a ray from inside it to the outside crosses an odd number of walls.
        solid = [r for r in rings if r.area > 1e-5 and self._inside(r.representative_point(), z)]
        return shapely.unary_union(solid)

    def _inside(self, p, z: float) -> bool:
        """Winding number: the share of the surroundings that is surface seen from behind. Unlike counting
        crossings it is not misled by a pane or a sheet without thickness."""
        r = self.tri - np.array([p.x, p.y, z])
        a, b, c = r[:, 0], r[:, 1], r[:, 2]
        la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
        top = (a * np.cross(b, c)).sum(1)
        low = la * lb * lc + (a * b).sum(1) * lc + (b * c).sum(1) * la + (c * a).sum(1) * lb
        return np.arctan2(top, low).sum() / (2 * math.pi) > 0.5

    def outline(self, axes: np.ndarray):
        import shapely

        q = (self.tri @ axes.T)[..., :2]
        a, b = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
        q = q[np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > 1e-8]
        shape = shapely.union_all(shapely.polygons(q), grid_size=1e-5)
        return shape.buffer(1e-4, join_style="mitre").buffer(-1e-4, join_style="mitre").simplify(2e-4)


def _edges(geo):
    """Triangles, and the edges that may matter with the normals of the faces on both sides (zero: none)."""
    tri = np.concatenate([p.v[p.f] for p in geo.parts.values() if len(p.f)])
    mat = np.concatenate([np.full(len(p.f), i) for i, p in enumerate(geo.parts.values()) if len(p.f)])
    n, area = _unit_normals(tri)
    ok = area > 1e-10
    every = mat
    t2, n, mat = tri[ok], n[ok], mat[ok]
    _, first, inv = np.unique(
        np.round(t2.reshape(-1, 3) * 1e4).astype(np.int64), axis=0, return_index=True, return_inverse=True
    )
    v, f = t2.reshape(-1, 3)[first], inv.reshape(-1, 3)
    e = np.sort(np.stack([f, np.roll(f, -1, 1)], 2).reshape(-1, 2), 1)
    face = np.repeat(np.arange(len(f)), 3)
    order = np.lexsort((face, e[:, 1], e[:, 0]))
    e, face = e[order], face[order]
    new = np.concatenate([[True], (e[1:] != e[:-1]).any(1)])
    start = np.flatnonzero(new)
    count = np.diff(np.append(start, len(e)))
    a, b = face[start], face[np.minimum(start + 1, len(e) - 1)]
    n1, n2 = n[a], np.where((count > 1)[:, None], n[b], 0)
    # A flat neighbour in another material is a line too: treat it as an open edge.
    n2 = np.where(((count == 2) & (mat[a] != mat[b]))[:, None], 0, n2)
    n2[count > 2] = 0
    flat = (count == 2) & ((n1 * n2).sum(1) > 1 - 1e-6)
    return tri, v[e[start][~flat]], n1[~flat], n2[~flat], every


def tidy(seg: np.ndarray) -> np.ndarray:
    """Overlapping and touching pieces of the same straight line become one."""
    if not len(seg):
        return seg
    d = seg[:, 1] - seg[:, 0]
    a = np.arctan2(d[:, 1], d[:, 0]) % math.pi
    a[a > math.pi - 5e-4] -= math.pi
    direction = np.stack([np.cos(a), np.sin(a)], 1)
    off = seg[:, 0, 0] * -direction[:, 1] + seg[:, 0, 1] * direction[:, 0]
    order = np.lexsort((np.round(off, 3), np.round(a, 3)))
    group, out, k = np.zeros(len(seg), int), [], 0
    for i, j in zip(order[:-1], order[1:], strict=True):
        k += abs(a[i] - a[j]) > 1.5e-3 or abs(off[i] - off[j]) > 6e-4
        group[j] = k
    for g in range(k + 1):
        s = np.flatnonzero(group == g)
        long = s[np.argmax(np.linalg.norm(d[s], axis=1))]
        u, base = direction[long], seg[long, 0]
        w = np.sort((seg[s] - base) @ u, 1)
        w = w[np.argsort(w[:, 0])]
        lo, hi = w[0]
        for x, y in w[1:]:
            if x <= hi + 1e-3:
                hi = max(hi, y)
            else:
                out.append((base + lo * u, base + hi * u))
                lo, hi = x, y
        out.append((base + lo * u, base + hi * u))
    out = np.array(out)
    return out[np.linalg.norm(out[:, 1] - out[:, 0], axis=1) > 2e-3]


def directions(model: Model) -> list[tuple[str, float]]:
    """The four sides of a building as (name, compass heading the side faces), following its walls."""
    weight = np.zeros(90)
    for want in ("wall", None):
        for n, m, _ in model.root.walk():
            if not n.geo or (want and n.kind != want):
                continue
            for p in n.geo.parts.values():
                normal, area = _unit_normals(p.v[p.f] @ m[:3, :3].T)
                side = np.abs(normal[:, 2]) < 0.2
                a = np.degrees(np.arctan2(normal[side, 0], normal[side, 1])) % 90
                np.add.at(weight, np.round(a).astype(int) % 90, area[side])
        if weight.sum() > 0:
            break
    smooth = weight + 0.5 * np.roll(weight, 1) + 0.5 * np.roll(weight, -1)
    k = int(np.argmax(smooth))
    near = np.array([(k - 1) % 90, k, (k + 1) % 90])
    share = weight[near] / max(weight[near].sum(), 1e-9)
    turn = k + share[2] - share[0]
    return [(COMPASS[round(((turn + q) % 360) / 45) % 8], (turn + q) % 360) for q in (0, 90, 180, 270)]


def _axes(heading: float) -> np.ndarray:
    a = math.radians(heading)
    view = np.array([math.sin(a), math.cos(a), 0.0])  # the way the side faces, towards the viewer
    return np.stack([np.cross([0.0, 0, 1], view), [0.0, 0, 1], view])


def draw(model: Model, *, cut: float = 1.2) -> list[Drawing]:
    """Plan (cut `cut` metres above the lowest point), roof plan and an elevation of each side."""
    edges = Edges(model)

    def layered(found: dict[int, np.ndarray]) -> dict[tuple, np.ndarray]:
        out: dict[tuple, list] = {}
        for k, seg in found.items():
            if len(seg):
                out.setdefault(LAYERS.get(edges.kinds[k], OTHER), []).append(seg)
        return {k: tidy(np.concatenate(v)) for k, v in out.items()}

    down = np.eye(3)
    z = float(edges.tri[..., 2].min()) + cut
    out = []
    solid = edges.section(z)
    out.append(
        Drawing("plan", f"Plan, cut {cut:g} m above ground", layered(edges.seen(down, below=z)), None, solid)
    )
    out.append(Drawing("roof", "Roof plan", layered(edges.seen(down)), edges.outline(down)))
    for name, heading in directions(model):
        axes = _axes(heading)
        title = f"{name.capitalize()} elevation (faces {heading:.0f} degrees)"
        out.append(Drawing(f"elevation_{name}", title, layered(edges.seen(axes)), edges.outline(axes)))
    return out


def save_dxf(drawing: Drawing, path, *, note: str = "") -> None:
    """One drawing as DXF R2010, one unit being one metre, with overall dimensions and a title."""
    try:
        import ezdxf
        from ezdxf.enums import TextEntityAlignment
    except ImportError as e:
        raise AgentMapError("the cad target needs the package ezdxf (extra 'forge')") from e
    doc = ezdxf.new("R2010", setup=True)
    doc.header["$INSUNITS"], doc.header["$MEASUREMENT"], doc.header["$LUNITS"] = 6, 1, 2
    doc.header["$LUPREC"] = 3
    doc.styles.get("Standard").dxf.font = "arial.ttf"
    if note:
        doc.header.custom_vars.append("Credit", note)
    space = doc.modelspace()

    def layer(spec) -> str:
        name, color, weight = spec
        if name not in doc.layers:
            doc.layers.add(name, color=color, lineweight=weight)
        return name

    boxes = []
    if drawing.cut is not None and not drawing.cut.is_empty:
        hatch = space.add_hatch(color=253, dxfattribs={"layer": layer(HATCH)})
        for poly in getattr(drawing.cut, "geoms", [drawing.cut]):
            boxes.append(poly.bounds)
            for i, ring in enumerate((poly.exterior, *poly.interiors)):
                pts = np.asarray(ring.coords)[:-1]
                space.add_lwpolyline(pts, close=True, dxfattribs={"layer": layer(CUT)})
                hatch.paths.add_polyline_path(pts, is_closed=True, flags=1 if i == 0 else 16)
    for spec, seg in sorted(drawing.lines.items()):
        for a, b in seg:
            space.add_line(a, b, dxfattribs={"layer": layer(spec)})
        boxes.append((*seg.reshape(-1, 2).min(0), *seg.reshape(-1, 2).max(0)))
    if drawing.outline is not None and not drawing.outline.is_empty:
        for poly in getattr(drawing.outline, "geoms", [drawing.outline]):
            boxes.append(poly.bounds)
            for ring in (poly.exterior, *poly.interiors):
                space.add_lwpolyline(
                    np.asarray(ring.coords)[:-1], close=True, dxfattribs={"layer": layer(OUTLINE)}
                )
    if not boxes:
        raise AgentMapError(f"nothing to draw in {drawing.name}")
    b = np.array(boxes)
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    size = max(0.12, round(max(x1 - x0, y1 - y0) / 80, 2))
    style = doc.dimstyles.new("metres")
    style.dxf.dimtxt, style.dxf.dimasz, style.dxf.dimexe, style.dxf.dimexo = (
        size,
        size * 0.6,
        size / 2,
        size / 2,
    )
    style.dxf.dimdec, style.dxf.dimtad, style.dxf.dimgap, style.dxf.dimzin = 2, 1, size / 3, 0
    style.dxf.dimtsz, style.dxf.dimdsep, style.dxf.dimtxsty = size * 0.4, ord("."), "Standard"
    where = {"dimstyle": "metres", "dxfattribs": {"layer": layer(DIMS)}}
    space.add_linear_dim(base=(x0, y0 - 4 * size), p1=(x0, y0), p2=(x1, y0), **where).render()
    space.add_linear_dim(base=(x0 - 4 * size, y0), p1=(x0, y0), p2=(x0, y1), angle=90, **where).render()
    text = {"height": size * 1.5, "dxfattribs": {"layer": layer(TEXT)}}
    space.add_text(drawing.title, **text).set_placement((x0, y0 - 8 * size), align=TextEntityAlignment.LEFT)
    if note:
        text["height"] = size
        space.add_text(note, **text).set_placement((x0, y0 - 10 * size), align=TextEntityAlignment.LEFT)
    doc.set_modelspace_vport(max(x1 - x0, y1 - y0) * 1.4, center=((x0 + x1) / 2, (y0 + y1) / 2))
    doc.saveas(path)
