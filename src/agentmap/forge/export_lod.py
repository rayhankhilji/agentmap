"""Lighter versions of a model that look the same from further away.

A level is described by one number: how far, in metres, anything may move. From that follow all decisions.
Thin details smaller than half of it go. A flat assembly (window, railing, grille) whose relief is within it becomes
one quad with its true picture. What is left loses triangles only while both surfaces stay within it, so an opening
cannot close and an outline cannot wander. Meshes that were shared stay shared.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from agentmap.core import AgentMapError

from .geo import Geo, Part
from .scene import Material, Model, Node

SCREEN, FOV = 1080, 60  # the viewer that `switch_distance` is worked out for
SHEER = 0.999  # opacity that marks a picture as blended by its alpha, for things that are mostly gaps
CARD_MAX = 6.0  # metres; a larger flat thing is a wall, which stays geometry


def switch_distance(error: float) -> float:
    """From how many metres an error covers less than a pixel (1080 lines, 60 degrees vertical view)."""
    return error * SCREEN / (2 * math.tan(math.radians(FOV / 2)))


def weld(v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shared corners by position (0.1 mm); triangles that collapse are dropped."""
    _, first, inverse = np.unique(
        np.round(v * 1e4).astype(np.int64), axis=0, return_index=True, return_inverse=True
    )
    g = inverse.reshape(-1)[f]
    return v[first], g[(g[:, 0] != g[:, 1]) & (g[:, 1] != g[:, 2]) & (g[:, 0] != g[:, 2])]


def islands(f: np.ndarray, n: int) -> np.ndarray:
    """For each triangle, the number of the connected piece it belongs to."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    a, b = f[:, [0, 1]].reshape(-1), f[:, [1, 2]].reshape(-1)
    _, label = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (n, n)), directed=False)
    return np.unique(label[f[:, 0]], return_inverse=True)[1]


def _unit_normals(tri: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    size = np.linalg.norm(n, axis=1)
    return n / np.maximum(size, 1e-20)[:, None], size / 2


def _samples(tri: np.ndarray, step: float, most: int = 30000) -> tuple[np.ndarray, np.ndarray]:
    """Points spread evenly over triangles, corners and edge middles always included, and whose they are."""
    _, area = _unit_normals(tri)
    step = max(step, math.sqrt(area.sum() / most))
    count = np.ceil(area / step**2).astype(int)
    who = np.repeat(np.arange(len(tri)), count)
    k = np.arange(len(who)) + 0.5
    a, b = (k * 0.7548776662) % 1, (k * 0.5698402910) % 1  # an even, repeatable scatter
    over = a + b > 1
    a[over], b[over] = 1 - a[over], 1 - b[over]
    inside = tri[who, 0] + a[:, None] * (tri[who, 1] - tri[who, 0]) + b[:, None] * (tri[who, 2] - tri[who, 0])
    middles = (tri + np.roll(tri, -1, 1)) / 2
    every = np.repeat(np.arange(len(tri)), 3)
    return np.concatenate([inside, tri.reshape(-1, 3), middles.reshape(-1, 3)]), np.concatenate(
        [who, every, every]
    )


def _to_triangle(p: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Distance from each point to its triangle."""
    best = np.full(len(p), np.inf)
    n, _ = _unit_normals(tri)
    inside = np.ones(len(p), bool)
    for i in range(3):
        a, b = tri[:, i], tri[:, (i + 1) % 3]
        e, r = b - a, p - a
        t = np.clip((r * e).sum(1) / np.maximum((e * e).sum(1), 1e-20), 0, 1)
        best = np.minimum(best, np.linalg.norm(r - t[:, None] * e, axis=1))
        inside &= (np.cross(e, r) * n).sum(1) >= 0
    return np.where(inside, np.abs(((p - tri[:, 0]) * n).sum(1)), best)


def _reach(points: np.ndarray, tree, owner: np.ndarray, tri: np.ndarray) -> float:
    """The largest distance from the points to a surface given by samples in a tree."""
    _, near = tree.query(points, k=min(6, tree.n))
    near = near.reshape(len(points), -1)
    d = np.min([_to_triangle(points, tri[owner[near[:, j]]]) for j in range(near.shape[1])], 0)
    return float(d.max())


def _collapse(v: np.ndarray, f: np.ndarray, error: float) -> np.ndarray:
    """Slide corners onto neighbours, cheapest first, while they stay within `error` of every plane they belonged
    to. Corners that remain keep their exact place, so straight runs and right angles survive."""
    import heapq

    n, _ = _unit_normals(v[f])
    q = np.column_stack([n, -(n * v[f[:, 0]]).sum(1)])
    quad = np.zeros((len(v), 4, 4))
    np.add.at(quad, f.reshape(-1), np.repeat(q[:, :, None] * q[:, None, :], 3, 0))
    # The rim of an open sheet is held by a plane standing on it.
    e = np.stack([f, np.roll(f, -1, 1)], 2).reshape(-1, 2)
    _, where, count = np.unique(np.sort(e, 1), axis=0, return_index=True, return_counts=True)
    for k in where[count == 1]:
        a, b = e[k]
        w = np.cross(v[b] - v[a], n[k // 3])
        w /= max(np.linalg.norm(w), 1e-20)
        w = np.append(w, -w @ v[a])
        quad[a] += np.outer(w, w)
        quad[b] += np.outer(w, w)
    faces = {i: tuple(t) for i, t in enumerate(f.tolist())}
    around: list[set] = [set() for _ in range(len(v))]
    for i, t in faces.items():
        for c in t:
            around[c].add(i)
    h = np.column_stack([v, np.ones(len(v))])
    limit, pts, turn = error * error, v.tolist(), [0] * len(v)

    def price(a: int, b: int) -> float:
        return float(h[b] @ (quad[a] + quad[b]) @ h[b])

    def normal(t) -> tuple[float, float, float]:
        (ax, ay, az), (bx, by, bz), (cx, cy, cz) = pts[t[0]], pts[t[1]], pts[t[2]]
        ux, uy, uz, wx, wy, wz = bx - ax, by - ay, bz - az, cx - ax, cy - ay, cz - az
        return uy * wz - uz * wy, uz * wx - ux * wz, ux * wy - uy * wx

    def offers(a: int):
        for b in {c for i in around[a] for c in faces[i]} - {a}:
            for x, y in ((a, b), (b, a)):
                c = price(x, y)
                if c <= limit:
                    yield c, x, y, turn[x], turn[y]

    heap = [o for a in range(len(v)) for o in offers(a) if o[1] == a]
    heapq.heapify(heap)
    while heap:
        _, a, b, ta, tb = heapq.heappop(heap)
        if turn[a] != ta or turn[b] != tb or not around[a]:
            continue
        shared = around[a] & around[b]
        near_a = {c for i in around[a] for c in faces[i]}
        near_b = {c for i in around[b] for c in faces[i]}
        if len((near_a & near_b) - {a, b}) != len(shared):
            continue  # would pinch the surface
        moved, fine = {}, True
        for i in around[a] - shared:
            t = tuple(b if c == a else c for c in faces[i])
            (x, y, z), (p, r, s) = normal(faces[i]), normal(t)
            size = math.sqrt((x * x + y * y + z * z) * (p * p + r * r + s * s))
            if x * p + y * r + z * s < 0.3 * size or p * p + r * r + s * s < 1e-14:
                fine = False
                break
            moved[i] = t
        if not fine or len(faces) - len(shared) < 4:
            continue
        for i in shared:
            for c in faces.pop(i):
                around[c].discard(i)
        for i, t in moved.items():
            faces[i] = t
            around[b].add(i)
        around[a] = set()
        quad[b] += quad[a]
        turn[a] += 1
        turn[b] += 1
        for o in offers(b):
            heapq.heappush(heap, o)
    return np.array(list(faces.values()), np.int64)


def _fewer(v: np.ndarray, f: np.ndarray, error: float):
    """Candidates with ever fewer triangles, best first."""
    if len(f) <= 6000:
        for k in (1.0, 0.5, 0.25):
            yield v, _collapse(v, f, error * k)
        return
    # Large scanned surfaces: compiled code, which cannot be told an error, so the check has to find the limit.
    try:
        import fast_simplification
    except ImportError as e:
        raise AgentMapError(
            "levels of detail of large meshes need fast-simplification (extra 'forge')"
        ) from e
    for share in (0.03, 0.06, 0.12, 0.25, 0.4, 0.6, 0.8):
        nv, nf = fast_simplification.simplify(
            v.astype(np.float64), f.astype(np.int64), target_count=int(len(f) * share)
        )
        yield weld(np.asarray(nv, float), np.asarray(nf, np.int64))


def simplify(part: Part, error: float) -> Part:
    """Fewer triangles with both surfaces within `error` metres of each other. Texture scale is kept."""
    from scipy.spatial import cKDTree

    v, f = weld(part.v, part.f)
    if len(f) < 13:
        return part
    old = v[f]
    points, owner = _samples(old, error / 2)
    tree = cKDTree(points)
    best = None
    for nv, nf in _fewer(v, f, error):
        if not 0 < len(nf) < len(f):
            continue
        new = nv[nf]
        p2, o2 = _samples(new, error / 2)
        if _reach(p2, tree, owner, old) <= error and _reach(points, cKDTree(p2), o2, new) <= error:
            best = new
            break
    if best is None:
        return part
    # Texture coordinates: continue the flat mapping of the nearest original triangle facing the same way.
    src = part.v[part.f]
    n_old, area = _unit_normals(src)
    src, uv, n_old = src[area > 1e-10], part.uv[part.f][area > 1e-10], n_old[area > 1e-10]
    p, who = _samples(src, error)
    n_new, _ = _unit_normals(best)
    dist, near = cKDTree(p).query(best.mean(1), k=min(12, len(p)))
    dist, near = dist.reshape(len(best), -1), near.reshape(len(best), -1)
    facing = (n_old[who[near]] * n_new[:, None]).sum(2)
    pick = who[near[np.arange(len(best)), np.argmax(facing - dist / max(error, 1e-6) * 0.05, 1)]]
    t, tuv = src[pick], uv[pick]
    e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    a, b, c = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1)
    det = np.maximum(a * c - b * b, 1e-20)
    r = best - t[:, :1]
    x, y = (r * e1[:, None]).sum(2), (r * e2[:, None]).sum(2)
    s = (c[:, None] * x - b[:, None] * y) / det[:, None]
    q = (a[:, None] * y - b[:, None] * x) / det[:, None]
    new_uv = tuv[:, :1] + s[..., None] * (tuv[:, 1:2] - tuv[:, :1]) + q[..., None] * (tuv[:, 2:] - tuv[:, :1])
    return Part(best.reshape(-1, 3), np.arange(best.size // 3).reshape(-1, 3), new_uv.reshape(-1, 2))


def lighten(geo: Geo, error: float) -> Geo:
    """Drop pieces thinner than half of `error`, simplify the others."""
    out = []
    for name, part in geo.parts.items():
        if not len(part.f):
            continue
        v, f = weld(part.v, part.f)
        if not len(f):
            continue
        # The same welding for the labels, on the unwelded triangles.
        _, inv = np.unique(np.round(part.v * 1e4).astype(np.int64), axis=0, return_inverse=True)
        label = islands(inv.reshape(-1)[part.f], len(v))
        for k in range(label.max() + 1):
            pf = part.f[label == k]
            size = np.sort(np.ptp(part.v[pf].reshape(-1, 3), axis=0))
            if size[1] < error / 2:
                continue
            out.append(Geo({name: simplify(Part(part.v, pf, part.uv), error)}))
    return Geo.join(out)


# --- flat assemblies as pictures ------------------------------------------------------------------------


@dataclass
class _Card:
    corners: np.ndarray  # 4 x 3 in the node's own frame, from lower left, counter-clockwise from the front
    rgba: np.ndarray  # h x w x 4 bytes, top row first
    orm: np.ndarray
    node: list[Node]

    @property
    def sheer(self) -> bool:
        return float((self.rgba[..., 3] / 255).mean()) < 0.8


def _area(geo: Geo) -> float:
    return sum(float(_unit_normals(p.v[p.f])[1].sum()) for p in geo.parts.values())


def _bake(node: Node, model: Model, front: np.ndarray, ppm: float) -> _Card | None:
    """The straight view of a part from its front, without light, as colour, coverage and roughness."""
    from .render import Scene, srgb

    own = replace(node, matrix=np.eye(4))
    used = {k for n, _, _ in own.walk() if n.geo for k in n.geo.parts}
    scene = Scene(replace(model, root=own, materials={k: model.materials[k] for k in used}))
    up = np.array([0.0, 1, 0]) if node.up == "y" else np.array([0.0, 0, 1])
    right = np.cross(up, front)
    axes = np.stack([right, up, front])
    q = scene.v @ axes.T
    lo, hi = q.min(0), q.max(0)
    w, h = (max(4, math.ceil((hi[i] - lo[i]) * ppm)) for i in (0, 1))
    over = 3
    x = lo[0] + (np.arange(w * over) + 0.5) / (w * over) * (hi[0] - lo[0])
    y = hi[1] - (np.arange(h * over) + 0.5) / (h * over) * (hi[1] - lo[1])
    gx, gy = np.meshgrid(x, y)
    start = np.stack([gx, gy, np.full_like(gx, hi[2] + 0.5)], -1).reshape(-1, 3) @ axes
    hit = scene.cast(start, np.broadcast_to(-front, start.shape))
    ok = hit["tri"] >= 0
    if not ok.any():
        return None
    t = hit["tri"][ok]
    b1, b2 = hit["u"][ok][:, None], hit["v"][ok][:, None]
    uv = scene.uv[scene.f[t]]
    uv = uv[:, 0] * (1 - b1 - b2) + uv[:, 1] * b1 + uv[:, 2] * b2
    mat = scene.mat[t]
    names = scene.material_names
    color, solid = scene.color[mat].copy(), np.ones(len(t), bool)
    for i, tex in enumerate(scene.tex):
        s = mat == i
        if tex is None or not s.any():
            continue
        th, tw = tex.shape[:2]
        at = (np.floor(-uv[s, 1] * th).astype(int) % th, np.floor(uv[s, 0] * tw).astype(int) % tw)
        color[s] = tex[at]
        m = model.materials[names[i]]
        if m.cutout:
            solid[np.flatnonzero(s)] = _alpha(m.texture)[at] > 127
    # What lies behind glass is unknown here; dark is what a window shows by day.
    clear = np.array([model.materials[k].opacity for k in names])[mat]
    color *= clear[:, None]
    n = over * w * over * h
    full = np.zeros((n, 3 + 1 + 2))
    where = np.flatnonzero(ok)[solid]
    full[where] = np.column_stack(
        [color[solid], np.ones(solid.sum()), scene.rough[mat][solid], scene.metal[mat][solid]]
    )
    small = full.reshape(h, over, w, over, 6).mean((1, 3))
    cover = small[..., 3]
    small[..., [0, 1, 2, 4, 5]] /= np.maximum(cover, 1e-6)[..., None]
    rgba = np.concatenate([srgb(small[..., :3]), cover[..., None]], -1)
    orm = np.stack([np.ones_like(cover), small[..., 4], small[..., 5]], -1)
    depth = float(np.median(hi[2] + 0.5 - hit["t"][ok][solid])) if solid.any() else (lo[2] + hi[2]) / 2
    corners = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    corners = np.column_stack([corners, np.full(4, depth)]) @ axes
    return _Card(corners, _bytes(rgba), _bytes(orm), [])


def _alpha(texture) -> np.ndarray:
    from PIL import Image

    im = texture if isinstance(texture, np.ndarray) else np.asarray(Image.open(texture).convert("RGBA"))
    return im[..., 3] if im.ndim == 3 and im.shape[2] == 4 else np.full(im.shape[:2], 255)


def _bytes(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def _pack(sizes: list[tuple[int, int]], pad: int) -> tuple[int, int, list[tuple[int, int]]]:
    """Shelves in the smallest power-of-two sheet: width, height, top left corner of each."""
    order = sorted(range(len(sizes)), key=lambda i: (-sizes[i][1], -sizes[i][0], i))
    best = None
    for p in range(5, 13):
        width, x, y, shelf, spots = 2**p, 0, 0, 0, [(0, 0)] * len(sizes)
        if max(w for w, _ in sizes) + 2 * pad > width:
            continue
        for i in order:
            w, h = sizes[i][0] + 2 * pad, sizes[i][1] + 2 * pad
            if x + w > width:
                x, y, shelf = 0, y + shelf, 0
            spots[i] = (x + pad, y + pad)
            x, shelf = x + w, max(shelf, h)
        height = 2 ** max(5, math.ceil(math.log2(y + shelf)))
        if best is None or (width * height, abs(width - height)) < (
            best[0] * best[1],
            abs(best[0] - best[1]),
        ):
            best = (width, height, spots)
    if best is None:
        raise AgentMapError("a picture of a part is larger than 4096 pixels")
    return best


def _atlas(cards: list[_Card], name: str, sheer: bool, pad: int = 4) -> Material:
    from scipy.ndimage import distance_transform_edt

    w, h, spots = _pack([(c.rgba.shape[1], c.rgba.shape[0]) for c in cards], pad)
    rgba, orm = np.zeros((h, w, 4), np.uint8), np.zeros((h, w, 3), np.uint8)
    known, cut = np.zeros((h, w), bool), False
    for c, (x, y) in zip(cards, spots, strict=True):
        ch, cw = c.rgba.shape[:2]
        block = (slice(y, y + ch), slice(x, x + cw))
        rgba[block], orm[block] = c.rgba, c.orm
        known[block] = c.rgba[..., 3] > 8
        # A solid picture stays solid at its rim in smaller mip levels.
        if c.rgba[..., 3].min() > 250:
            rgba[max(0, y - pad) : y + ch + pad, max(0, x - pad) : x + cw + pad, 3] = 255
        else:
            cut = True
        uv = np.array([[x, h - y - ch], [x + cw, h - y - ch], [x + cw, h - y], [x, h - y]]) / (w, h)
        geo = Geo({name: Part(c.corners, np.array([[0, 1, 2], [0, 2, 3]]), uv)})
        for n in c.node:
            n.geo = geo
    # Carry colour outwards so that no dark rim appears when the texture is filtered.
    near = distance_transform_edt(~known, return_distances=False, return_indices=True)
    rgba[..., :3], orm = rgba[near[0], near[1], :3], orm[near[0], near[1]]
    return Material(
        name,
        texture=rgba if cut or sheer else rgba[..., :3],
        orm=orm,
        cutout=cut and not sheer,
        opacity=SHEER if sheer else 1.0,
        two_sided=True,
    )


def _signature(node: Node) -> tuple:
    kids = tuple((_signature(c), np.round(c.matrix, 4).tobytes()) for c in node.children)
    return id(node.geo), node.up, kids


def reduce(model: Model, error: float, *, cards: bool = True) -> Model:
    """The same model for a viewer to whom `error` metres is less than a pixel. See `switch_distance`."""
    if not error > 0:
        raise AgentMapError(f"a level of detail needs an error above 0 m, not {error}")
    light: dict[int, Geo] = {}
    baked: dict[tuple, _Card | None] = {}
    lo, hi = model.flat().bounds
    middle = (lo + hi) / 2

    def _light(geo: Geo) -> Geo:
        if id(geo) not in light:
            light[id(geo)] = lighten(geo, error)
        return light[id(geo)]

    def card(node: Node, world: np.ndarray) -> _Card | None:
        if node.kind in ("wall", "roof", "ground", "road", "floor", "slab"):
            return None
        key = _signature(node)
        if key in baked:
            return baked[key]
        baked[key] = None
        own = replace(node, matrix=np.eye(4))
        geo = Geo.join(n.geo.transform(m) for n, m, _ in own.walk() if n.geo)
        if geo.triangles < 24:
            return None
        a, b = geo.bounds
        size = b - a
        axis = int(np.argmin(size))
        if size[axis] / 2 > error or size.max() > CARD_MAX or axis == (1 if node.up == "y" else 2):
            return None
        front = np.eye(3)[axis]
        out = world[:3, :3] @ front
        if abs(out[2]) > 0.3 * np.linalg.norm(out):
            return None
        if node.up != "y" and out @ (world[:3, :3] @ ((a + b) / 2) + world[:3, 3] - middle) < 0:
            front = -front
        c = _bake(node, model, front, 4 / error)
        if c is not None and c.sheer:
            # Mostly gaps: while its bars survive as geometry they look better than any picture of them.
            kept = {id(n.geo): _light(n.geo) for n, _, _ in own.walk() if n.geo}
            full = sum(_area(n.geo) for n, _, _ in own.walk() if n.geo)
            if sum(_area(kept[id(n.geo)]) for n, _, _ in own.walk() if n.geo) > 0.6 * full:
                return None
        baked[key] = c
        return c

    def copy(node: Node, parent: np.ndarray) -> Node | None:
        world = parent @ node.matrix
        c = card(node, world) if cards else None
        if c is not None:
            new = replace(node, geo=None, children=[], extra={**node.extra, "simplified": "picture"})
            c.node.append(new)
            return new
        geo = None
        if node.geo:
            geo = _light(node.geo)
        kids = [k for k in (copy(c, world) for c in node.children) if k]
        if not kids and (geo is None or not geo.triangles):
            return None
        return replace(node, geo=geo if geo is not None and geo.triangles else None, children=kids)

    root = copy(model.root, np.eye(4)) or replace(model.root, geo=None, children=[])
    materials = dict(model.materials)
    pictures = [c for c in baked.values() if c is not None]
    # Bars thinner than a pixel vanish or flicker under a hard alpha cut, because smaller mip levels average them
    # with the gaps. Blending shows that average, which is what the eye sees. Panes keep the cheaper hard cut.
    sheer = [c for c in pictures if c.sheer]
    solid = [c for c in pictures if not c.sheer]
    for group, ending in ((solid, ""), (sheer, "_sheer")):
        if group:
            name = f"pictures_{round(error * 1000)}mm{ending}"
            materials[name] = _atlas(group, name, bool(ending))
    return replace(model, root=root, materials=materials)
