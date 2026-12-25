"""Roofs over real footprints, and what stands on them.

`roof(footprint, kind, ...)` covers any outline: concave, noisy, with courtyards. The result is a `Roof`: a
`Geo` that also knows its slopes, so things can be placed on it (`frame`, `depth`, `height_at`, `lines`).

One idea carries most kinds. The outline rises like a water level and every edge moves inwards at its own
speed (the weighted straight skeleton): time is height, speed is horizontal run per metre of rise. Speed 0 is a
vertical wall (gable, party wall). A speed that changes with height gives mansards, curved slopes, half-hips and
the rounded shoulders of plaster parapets. Neighbouring faces share their corners, so there are no gaps.

Edge `i` runs from footprint corner `i` to `i + 1` as given by the caller; the edges of the holes follow,
hole after hole. Heights are absolute z in metres, pitches are degrees above the horizontal. Texture coordinates
are metres: u along the eaves (to the right seen from outside), v up the slope.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass, field

import numpy as np

from agentmap.core import AgentMapError

from .geo import Geo
from .ops import box, extrude, face, lathe, ribbon, sweep, tube
from .shape import area, ccw, mitres, opening, rect

TOL = 1e-6  # metres: corners closer than this are the same corner
MATERIALS = {
    "slope": "roof",
    "lower": "roof_lower",  # the steep part of a mansard
    "flat": "roof_flat",
    "wall": "wall",  # gables, party walls, parapets
    "coping": "coping",
    "soffit": "soffit",
    "glazing": "glass",
}


# ---------------------------------------------------------------- the rising front


class _Open(Exception):
    """Part of the front stopped shrinking: only vertical walls are left around it."""


class _Broken(Exception):
    """Rounding produced something inconsistent; a tiny nudge of the outline cures it."""


@dataclass
class _Label:
    """One plane: the line through `o` along `d`, moving to the left by `w` per metre of height from `z`."""

    edge: int
    o: np.ndarray
    d: np.ndarray
    w: float
    z: float
    v: float  # slope length already covered below z
    stage: int
    step: bool = False

    @property
    def n(self):
        return np.array([-self.d[1], self.d[0]])


def _meet(a: _Label, b: _Label):
    """Velocity of the corner between two moving edges, or None when they are almost in line but move at
    different speeds: then a vertical step has to open between them."""
    c = float(a.d @ b.d)
    if 1 + c < 1e-12:
        return np.zeros(2)
    v = (a.w + b.w) / 2 * (a.n + b.n) / (1 + c)
    k = (a.w - b.w) / 2
    if abs(k) > 1e-9:
        if c > 0 and abs(k) * math.sqrt(2 / max(1 - c, 1e-18)) > 4 * max(a.w, b.w):
            return None
        v = v + k * (a.n - b.n) / (1 - c)
    return v


class _Front:
    def __init__(self, rings, labels, z):
        self.z = z
        self.labels: list[_Label] = []
        self.nodes: list[tuple] = []
        self.half: list[list] = []  # per label, directed borders of its face, counter-clockwise
        self.loops: list[list] = []  # entries (corner, label of the edge that leaves it)
        self.p, self.t, self.node, self.vel = [], [], [], []
        self.lids = []  # (height, borders) of flat tops
        for ring, labs in zip(rings, labels, strict=True):
            ids = [self._node(q, z) for q in ring]
            ls = [self._label(lab) for lab in labs]
            for i, lab in enumerate(ls):
                self.half[lab].append((ids[i], ids[(i + 1) % len(ids)]))
            self.loops.append(self._corners([(ids[i], None, ls[i]) for i in range(len(ids))]))
        self._group()

    def _node(self, q, z):
        self.nodes.append((float(q[0]), float(q[1]), float(z)))
        return len(self.nodes) - 1

    def _label(self, lab):
        self.labels.append(lab)
        self.half.append([])
        return len(self.labels) - 1

    def _corner(self, node, a, b, v=None):
        self.p.append(np.array(self.nodes[node][:2]))
        self.t.append(self.z)
        self.node.append(node)
        self.vel.append(_meet(self.labels[a], self.labels[b]) if v is None else v)
        return len(self.p) - 1

    def _corners(self, entries):
        """Turn (node, surviving corner or None, label) entries into a loop with moving corners."""
        entries = [e for i, e in enumerate(entries) if e[1] is not None or entries[i - 1][2] != e[2]]
        out = []
        for i, (node, old, lab) in enumerate(entries):
            before = entries[i - 1][2]
            if old is not None:
                out.append((old, lab))
                continue
            a, b = self.labels[before], self.labels[lab]
            v = _meet(a, b)
            if v is not None:
                out.append((self._corner(node, before, lab, v), lab))
                continue
            fast = b if b.w > a.w else a
            d = fast.n if b.w > a.w else -fast.n
            step = self._label(
                _Label(-1, np.array(self.nodes[node][:2]), d, 0.0, self.z, 0.0, fast.stage, True)
            )
            out.append((self._corner(node, before, step), step))
            out.append((self._corner(node, step, lab), lab))
        return out

    def _where(self, c):
        return self.p[c] + self.vel[c] * (self.z - self.t[c])

    def _group(self):
        """Which loops bound the same region. Only those can run into each other."""
        polys = [np.array([self._where(c) for c, _ in loop]) for loop in self.loops]
        areas = [area(q) for q in polys]
        outer = [i for i, a in enumerate(areas) if a >= 0]
        self.comp = list(range(len(polys)))
        for i, a in enumerate(areas):
            if a < 0 and outer:
                inside = [j for j in outer if _inside(polys[i][0], polys[j])]
                self.comp[i] = min(inside or outer, key=lambda j: areas[j])
        # A shaft between vertical steps alone never closes: it gets a flat top where it forms.
        moving = {
            g
            for g, q in zip(self.comp, self.loops, strict=True)
            if any(not self.labels[i].step for _, i in q)
        }
        frozen = [q for g, q in zip(self.comp, self.loops, strict=True) if g not in moving]
        if frozen:
            keep = [(g, q) for g, q in zip(self.comp, self.loops, strict=True) if g in moving]
            self.loops = frozen
            self.lids.append((self.z, self._lid()))
            self.comp, self.loops = [g for g, _ in keep], [q for _, q in keep]

    def _arrays(self):
        c, lab, nxt, prv, comp = [], [], [], [], []
        for loop, g in zip(self.loops, self.comp, strict=True):
            s, k = len(c), len(loop)
            c += [e[0] for e in loop]
            lab += [e[1] for e in loop]
            nxt += [s + (i + 1) % k for i in range(k)]
            prv += [s + (i - 1) % k for i in range(k)]
            comp += [g] * k
        c, lab = np.array(c), np.array(lab)
        used, back = np.unique(lab, return_inverse=True)
        d = np.array([self.labels[i].d for i in used])[back]
        w = np.array([self.labels[i].w for i in used])[back]
        vel = np.array([self.vel[i] for i in c])
        pos = np.array([self.p[i] for i in c]) + vel * (self.z - np.array([self.t[i] for i in c]))[:, None]
        node = np.array([self.node[i] for i in c])
        return c, lab, np.array(nxt), np.array(prv), np.array(comp), d, w, pos, vel, node

    def _next(self):
        """Time to the next change of shape, and what causes it: (corner, corner) or (corner, edge)."""
        _, _, nxt, prv, comp, d, w, pos, vel, node = self._arrays()
        long = ((pos[nxt] - pos) * d).sum(1)
        rate = ((vel[nxt] - vel) * d).sum(1)
        shut = np.where(rate < -1e-10, np.maximum(long, 0) / np.maximum(-rate, 1e-10), np.inf)
        i = int(np.argmin(shut))
        best, cause = shut[i], ("shut", i, int(nxt[i]))
        turn = d[prv][:, 0] * d[:, 1] - d[prv][:, 1] * d[:, 0]
        ahead = (d[prv] * d).sum(1) > 0
        r = np.flatnonzero((turn < -1e-12) | ((np.abs(turn) <= 1e-12) & ahead))
        if len(r):
            n = np.column_stack([-d[:, 1], d[:, 0]])
            gap = pos[r] @ n.T - (pos * n).sum(1)
            speed = vel[r] @ n.T - w
            idx = np.arange(len(pos))
            ok = (speed < -1e-10) & (gap > -TOL) & (comp[r][:, None] == comp)
            ok &= (r[:, None] != idx) & (prv[r][:, None] != idx)
            ok &= (node[r][:, None] != node) & (node[r][:, None] != node[nxt])
            a, b = np.nonzero(ok)
            dt = np.maximum(gap[a, b], 0) / -speed[a, b]
            near = dt < best
            a, b, dt = a[near], b[near], dt[near]
            q = pos[r[a]] + vel[r[a]] * dt[:, None]
            lo = pos[b] + vel[b] * dt[:, None]
            hi = pos[nxt[b]] + vel[nxt[b]] * dt[:, None]
            hit = (((q - lo) * d[b]).sum(1) >= -TOL) & (((hi - q) * d[b]).sum(1) >= -TOL)
            if hit.any():
                k = np.flatnonzero(hit)[np.argmin(dt[hit])]
                best, cause = dt[k], ("split", int(r[a[k]]), int(b[k]))
        return best, cause

    def rise(self, top):
        """Let the front rise to `top` (or until it vanishes)."""
        for _ in range(60 + 40 * sum(len(q) for q in self.loops)):
            if not self.loops:
                return
            dt, cause = self._next()
            if not math.isfinite(dt) and not math.isfinite(top):
                raise _Open(sorted({self.labels[i].edge for q in self.loops for _, i in q} - {-1}))
            stop = self.z + dt >= top - 1e-9
            self.z = top if stop else self.z + dt
            self._change(None if stop else cause)
            if stop:
                return
        raise _Broken("the front does not settle")

    def _change(self, cause):
        """Bring the outline in order at the current height: merge corners that met, split edges that were hit,
        turn edges that fell onto each other into ridges, and trace the loops that remain."""
        c, lab, nxt, prv, comp, d, _, pos, _, _ = self._arrays()
        m = len(c)
        same = comp[:, None] == comp
        root = np.arange(m)

        def find(i):
            while root[i] != i:
                i = root[i]
            return i

        close = same & (np.abs(pos[:, None] - pos).max(2) < TOL)
        for i, j in np.argwhere(np.triu(close, 1)):
            root[find(j)] = find(i)
        if cause and cause[0] == "shut":
            root[find(cause[2])] = find(cause[1])
        n = np.column_stack([-d[:, 1], d[:, 0]])
        length = ((pos[nxt] - pos) * d).sum(1)
        gap = np.abs(pos @ n.T - (pos * n).sum(1))
        along = pos @ d.T - (pos * d).sum(1)
        on = same & (gap < TOL) & (along > TOL) & (along < length - TOL)
        if cause and cause[0] == "split":
            i, j = cause[1:]
            if along[i, j] <= TOL:
                root[find(i)] = find(j)
            elif along[i, j] >= length[j] - TOL:
                root[find(i)] = find(int(nxt[j]))
            else:
                on[i, j] = True
        spot = np.array([find(i) for i in range(m)])
        count = np.bincount(spot, minlength=m)
        dirty = set(spot[count[spot] > 1].tolist())
        edges = []  # from, to, label, corner index where the original edge starts or -1
        for j in range(m):
            stops = sorted({(float(along[i, j]), int(spot[i])) for i in np.flatnonzero(on[:, j])})
            chain = [int(spot[j])]
            for _, s in stops:
                if s not in chain and s != spot[nxt[j]]:
                    chain.append(s)
                    dirty.add(s)
            chain.append(int(spot[nxt[j]]))
            edges += [(a, b, int(lab[j])) for a, b in zip(chain[:-1], chain[1:], strict=True) if a != b]
        if not dirty and len(edges) == m:
            return
        left, ridges, waiting = [], [], {}
        for e in edges:
            twin = waiting.get((e[1], e[0]))
            if twin:
                ridges.append((twin.pop(), e))
                if not twin:
                    del waiting[(e[1], e[0])]
            else:
                waiting.setdefault((e[0], e[1]), []).append(e)
        for es in waiting.values():
            left += es
        for e, _ in ridges:
            dirty.update(e[:2])
        # Corners that end here leave an arris behind: the hip, valley or ridge they drew.
        ids = {}
        for s in sorted(dirty):
            group = np.flatnonzero(spot == s)
            fresh = [i for i in group if self.t[c[i]] >= self.z - 1e-12]
            old = self.node[c[fresh[0]]] if fresh else None
            ids[s] = old if old is not None else self._node(pos[group].mean(0), self.z)
            for i in group:
                a, b = self.node[c[i]], ids[s]
                self._border(int(lab[prv[i]]), int(lab[i]), a, b)
        for (a, b, e), (_, _, f) in ridges:
            self._border(f, e, ids[a], ids[b])
        out = {}
        for e in left:
            out.setdefault(e[0], []).append(e)
        corner = {int(spot[i]): int(c[i]) for i in range(m)}

        def follow(e):
            choice = out[e[1]]
            if len(choice) == 1:
                return choice.pop()
            back = -self.labels[e[2]].d
            here = math.atan2(back[1], back[0])

            def swing(o):
                dd = self.labels[o[2]].d
                a = (here - math.atan2(dd[1], dd[0])) % (2 * math.pi)
                return a if a > 1e-9 else 2 * math.pi

            best = min(choice, key=swing)
            choice.remove(best)
            return best

        loops = []
        for start in left:
            if start not in out.get(start[0], ()):
                continue
            out[start[0]].remove(start)
            loop, e = [start], start
            while True:
                # The loop closes where the best continuation is the edge it began with.
                if e[1] == start[0]:
                    out[start[0]].append(start)
                    nx = follow(e)
                    if nx is start:
                        break
                    out[start[0]].remove(start)
                else:
                    if not out.get(e[1]):
                        raise _Broken("an outline does not close")
                    nx = follow(e)
                loop.append(nx)
                e = nx
            loops.append(loop)
        self.loops = []
        for loop in loops:
            entries = [(ids.get(e[0]), None if e[0] in dirty else corner[e[0]], e[2]) for e in loop]
            made = self._corners(entries)
            if len(made) > 1:
                self.loops.append(made)
        self._group()

    def _border(self, a, b, x, y):
        """The line x to y has the face of label `a` on its left and of `b` on its right."""
        if a != b and x != y:
            self.half[a].append((x, y))
            self.half[b].append((y, x))

    def bend(self, speed, stage, always=False):
        """Give the edges new speeds from here up. A plane that keeps its speed stays one face."""
        new = {}
        for _, i in (e for loop in self.loops for e in loop):
            lab = self.labels[i]
            w = 0.0 if lab.step else speed(lab.edge)
            if i in new or (abs(w - lab.w) < 1e-12 and (w == 0 or not always)):
                continue
            rise = self.z - lab.z
            up = _Label(
                lab.edge, lab.o + lab.n * lab.w * rise, lab.d, w, self.z, lab.v + rise * math.hypot(1, lab.w),
                stage, lab.step,
            )  # fmt: skip
            new[i] = self._label(up)
        loops = []
        for loop in self.loops:
            entries = []
            for k, (c, i) in enumerate(loop):
                before = loop[k - 1][1]
                if before not in new and i not in new:
                    entries.append((None, c, i))
                    continue
                node = self.node[c]
                if self.t[c] < self.z - 1e-12:
                    node = self._node(self._where(c), self.z)
                    self._border(before, i, self.node[c], node)
                entries.append((node, None, new.get(i, i)))
            for k, (_, i) in enumerate(loop):
                if i in new:
                    self._border(new[i], i, entries[k][0], entries[(k + 1) % len(loop)][0])
            loops.append(entries)
        self.loops = [self._corners(e) for e in loops]

    def close(self):
        """Cover what is left with a flat face."""
        if self.loops:
            self.lids.append((self.z, self._lid()))
            self.loops = []

    def _lid(self):
        out = []
        for loop in self.loops:
            ids = []
            for k, (c, i) in enumerate(loop):
                node = self.node[c]
                if self.t[c] < self.z - 1e-12:
                    node = self._node(self._where(c), self.z)
                    self._border(loop[k - 1][1], i, self.node[c], node)
                ids.append(node)
            for k, (_, i) in enumerate(loop):
                a, b = ids[k], ids[(k + 1) % len(loop)]
                if a != b:
                    self.half[i].append((b, a))
                    out.append((a, b))
        return out


def _inside(q, poly) -> bool:
    x, y = poly[:, 0], poly[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    c = (y > q[1]) != (y2 > q[1])
    if not c.any():
        return False
    return bool(np.count_nonzero(q[0] < (x2[c] - x[c]) * (q[1] - y[c]) / (y2[c] - y[c]) + x[c]) % 2)


def _rings(half, flat):
    """Closed loops of node numbers from directed borders. `flat` maps a node to 2D, to choose at crossings."""
    pool = {}
    for a, b in half:
        if (b, a) in pool:
            pool[(b, a)] -= 1
            if not pool[(b, a)]:
                del pool[(b, a)]
        else:
            pool[(a, b)] = pool.get((a, b), 0) + 1
    out = {}
    for (a, b), k in pool.items():
        out.setdefault(a, []).extend([b] * k)
    rings = []
    while out:
        first = a = next(iter(out))
        ring, back = [], None
        while True:
            if a not in out:
                raise _Broken("a face does not close")
            choice = out[a]
            if len(choice) > 1 and back is not None:
                p = np.array(flat(a))

                def swing(q, p=p, h=back):
                    e = np.array(flat(q)) - p
                    t = (h - math.atan2(e[1], e[0])) % (2 * math.pi)
                    return t if t > 1e-9 else 2 * math.pi

                b = min(choice, key=swing)
            else:
                b = choice[0]
            choice.remove(b)
            if not choice:
                del out[a]
            ring.append(a)
            e = np.array(flat(a)) - np.array(flat(b))
            back = math.atan2(e[1], e[0])
            a = b
            if a == first:
                break
        # A node met twice pinches the ring in two.
        done, stack, seen = [], [], {}
        for q in ring:
            if q in seen:
                k = seen[q]
                done.append(stack[k:])
                for r in stack[k + 1 :]:
                    seen.pop(r, None)
                stack = stack[: k + 1]
            else:
                seen[q] = len(stack)
                stack.append(q)
        rings += [r for r in [*done, stack] if len(r) > 2]
    return rings


# ---------------------------------------------------------------- faces and roofs


@dataclass
class Face:
    """One flat piece. `rings` are 3D outlines (the first counter-clockwise seen from outside, then holes);
    `uv` the same in metres along the eaves and up the slope, where xyz = o + u * ux + v * vx."""

    role: str  # slope, lower, flat, wall, ...: key of the material table
    edge: int  # footprint edge it rises from; -1 when none
    stage: int
    rings: list
    uv: list
    o: np.ndarray
    ux: np.ndarray
    vx: np.ndarray

    @property
    def normal(self) -> np.ndarray:
        return np.cross(self.ux, self.vx)


@dataclass
class Line:
    """Where two faces meet. kind: ridge, hip, valley, break (steep to shallow), fold (within one
    curved slope), rake (slope against wall) or eaves."""

    kind: str
    a: np.ndarray
    b: np.ndarray
    edges: tuple[int, int]
    normals: tuple
    angle: float  # degrees between the two faces; near 0 they are practically one plane


@dataclass
class Roof(Geo):
    """The roof as geometry, plus its faces for placing things on it."""

    faces: list[Face] = field(default_factory=list, repr=False)
    outline: list = field(default_factory=list, repr=False)  # caller's corners per ring, as given
    lines: list[Line] = field(default_factory=list, repr=False)
    eaves: float = 0.0
    alias: dict = field(default_factory=dict, repr=False)  # edge -> (side carrying it, offset along it)

    @property
    def top(self) -> float:
        """Height of the highest point of the roof surface."""
        return max(float(r[:, 2].max()) for f in self.faces for r in f.rings)

    def span(self, edge: int, z: float, wall: bool = False) -> list[tuple[float, float]]:
        """Where the slope above `edge` exists at height z: stretches in metres along the edge."""
        return [(a, b) for _, a, b in self._cut(edge, z, wall)]

    def _cut(self, edge, z, wall=False):
        out = []
        side, shift = self.alias.get(edge, (edge, 0.0))
        roles = ("wall",) if wall else ("slope", "lower")
        for f in self.faces:
            if f.edge != side or f.role not in roles or f.vx[2] < 1e-9:
                continue
            v = (z - f.o[2]) / f.vx[2]
            xs = []
            for r in f.uv:
                a, b = r, np.roll(r, -1, 0)
                k = (a[:, 1] > v) != (b[:, 1] > v)
                a, b = a[k], b[k]
                xs += (a[:, 0] + (v - a[:, 1]) / (b[:, 1] - a[:, 1]) * (b[:, 0] - a[:, 0])).tolist()
            xs.sort()
            out += [
                (f, xs[i] - shift, xs[i + 1] - shift)
                for i in range(0, len(xs) - 1, 2)
                if xs[i + 1] - xs[i] > 1e-6
            ]
        return out

    def frame(self, edge: int, along: float, z: float, tilt: bool = False, wall: bool = False) -> np.ndarray:
        """A 4 x 4 matrix that puts something drawn as (right, up, out) onto the slope above `edge`.

        `along` metres from the start of the footprint edge, `z` absolute height. The origin lies on the slope.
        Upright by default (dormers: up is vertical, out horizontal); `tilt` lies in the slope (skylights).
        `wall` looks at the vertical face of a gable or party edge instead.
        """
        cuts = self._cut(edge, z + 1e-7, wall) or self._cut(edge, z - 1e-7, wall)
        for f, a, b in cuts:
            if a - 1e-6 <= along <= b + 1e-6:
                m = np.eye(4)
                v = (z - f.o[2]) / f.vx[2]
                out = np.cross(f.ux, [0.0, 0, 1])
                up, w = (f.vx, f.normal) if tilt else (np.array([0.0, 0, 1]), out)
                m[:3, 0], m[:3, 1], m[:3, 2] = f.ux, up, w
                m[:3, 3] = f.o + f.ux * (along + self.alias.get(edge, (edge, 0.0))[1]) + f.vx * v
                return m
        if cuts:
            where = ", ".join(f"{a:.2f} to {b:.2f}" for _, a, b in cuts)
            raise AgentMapError(
                f"at z {z:.2f} the slope of edge {edge} runs from {where} m, not at {along:.2f}"
            )
        side = self.alias.get(edge, (edge, 0.0))[0]
        zs = [r[:, 2] for f in self.faces if f.edge == side and (f.role == "wall") == wall for r in f.rings]
        if not zs:
            have = sorted({f.edge for f in self.faces if f.edge >= 0 and (f.role == "wall") == wall})
            what = "wall" if wall else "slope"
            raise AgentMapError(f"edge {edge} has no {what}; edges that have one: {have}")
        z0, z1 = min(q.min() for q in zs), max(q.max() for q in zs)
        raise AgentMapError(f"edge {edge} is a slope between z {z0:.2f} and {z1:.2f}, not at {z:.2f}")

    def _triangles(self) -> np.ndarray:
        """Every triangle of the roof itself, for casting rays."""
        if "_tri" not in self.__dict__:
            meshes = [_mesh(f) for f in self.faces if f.role != "soffit"]
            self.__dict__["_tri"] = np.concatenate([v[t] for v, t, _ in meshes])
        return self.__dict__["_tri"]

    def depth(self, edge: int, along: float, z: float, top: float) -> float:
        """How far back a dormer with its sill at `z` and its head at `top` runs before the roof covers it."""
        m = self.frame(edge, along, z)
        start = m[:3, 3] + (0, 0, top - z)
        t = _ray(self._triangles(), start, -m[:3, 2])
        if not len(t):
            raise AgentMapError(
                f"behind edge {edge} at {along:.2f} m no roof is as high as {top:.2f}; the roof ends at {self.top:.2f}"
            )
        return float(t.min())

    def height_at(self, x: float, y: float) -> float:
        """Height of the roof surface above a point of the plan."""
        t = _ray(self._triangles(), np.array([x, y, self.top + 1]), np.array([0.0, 0, -1]))
        if not len(t):
            raise AgentMapError(f"({x:.2f}, {y:.2f}) is not under this roof")
        return self.top + 1 - float(t.min())


def _ray(tri, o, d) -> np.ndarray:
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    h = np.cross(d, e2)
    det = (e1 * h).sum(1)
    k = np.abs(det) > 1e-12
    e1, e2, h, det, s = e1[k], e2[k], h[k], det[k], o - tri[k, 0]
    u = (s * h).sum(1) / det
    q = np.cross(s, e1)
    v = q @ d / det
    t = (e2 * q).sum(1) / det
    return t[(u > -1e-7) & (v > -1e-7) & (u + v < 1 + 1e-7) & (t > 1e-9)]


def _triangulate(rings) -> np.ndarray:
    """Triangles over 2D rings that use every corner, also those in the middle of a straight side."""
    import mapbox_earcut

    if len(rings) == 1 and len(rings[0]) == 3:
        return np.array([[0, 1, 2]])
    pts = np.vstack(rings)
    ends = np.cumsum([len(r) for r in rings])
    f = mapbox_earcut.triangulate_float64(pts, ends.astype(np.uint32)).reshape(-1, 3).astype(np.int64)
    a, b, c = pts[f[:, 0]], pts[f[:, 1]], pts[f[:, 2]]
    turn = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    f[turn < 0] = f[turn < 0][:, ::-1]
    lost = set(range(len(pts))) - set(f.reshape(-1).tolist())
    if not lost:
        return f
    f = [tuple(t) for t in f.tolist()]
    for q in lost:
        best = None
        for k, t in enumerate(f):
            for i in range(3):
                p0, p1 = pts[t[i]], pts[t[(i + 1) % 3]]
                e = p1 - p0
                long = float(e @ e)
                s = float((pts[q] - p0) @ e) / long if long > 1e-18 else -1
                if 0 < s < 1:
                    away = float(np.linalg.norm(p0 + e * s - pts[q]))
                    if best is None or away < best[0]:
                        best = (away, k, i)
        if best is None or best[0] > 1e-4:
            continue
        _, k, i = best
        t = f[k]
        a, b, c = t[i], t[(i + 1) % 3], t[(i + 2) % 3]
        f[k] = (a, q, c)
        f.append((q, b, c))
    return np.array(f)


def _mesh(f: Face):
    return np.vstack(f.rings), _triangulate(f.uv), np.vstack(f.uv)


def _face(role, edge, rings, o, ux, vx, stage=0) -> Face:
    """A face from its 3D rings and texture axes."""
    rings = [np.asarray(r, float) for r in rings]
    uv = [np.column_stack([(r - o) @ ux, (r - o) @ vx]) for r in rings]
    return Face(
        role, edge, stage, rings, uv, np.asarray(o, float), np.asarray(ux, float), np.asarray(vx, float)
    )


def _base(faces) -> list:
    """Outlines of the underside: every border that belongs to one face only, seen from below."""
    nodes, half, xyz = {}, [], []
    for f in faces:
        for r in f.rings:
            ids = []
            for q, key in zip(r, np.round(r * 1e5).astype(np.int64).tolist(), strict=True):
                if tuple(key) not in nodes:
                    nodes[tuple(key)] = len(xyz)
                    xyz.append(q)
                ids.append(nodes[tuple(key)])
            half += [(b, a) for a, b in zip(ids, ids[1:] + ids[:1], strict=True) if a != b]
    xyz = np.array(xyz)
    return [xyz[r] for r in _rings(half, lambda i: xyz[i][:2] * (-1, 1))]


def _underside(faces, role="soffit") -> list[Face]:
    from shapely import Point, Polygon

    rings = _base(faces)
    if not rings:
        return []
    ux, vx = np.array([-1.0, 0, 0]), np.array([0, 1.0, 0])
    outer = [r for r in rings if area(r[:, :2]) < 0]
    out = [[r] for r in outer]
    for h in (r for r in rings if area(r[:, :2]) > 0):
        spot = Point(Polygon(h[:, :2]).representative_point())
        home = [g for g in out if Polygon(g[0][:, :2]).contains(spot)] or out
        min(home, key=lambda g: abs(area(g[0][:, :2]))).append(h)
    return [_face(role, -1, g, np.array([0, 0, g[0][0, 2]]), ux, vx) for g in out]


def _assemble(plan, faces, eaves, materials, *, names=None, extra=(), closed=False, own_edges=True) -> Roof:
    """Faces in plan coordinates to a finished roof at the caller's place."""
    table = {**MATERIALS, **(materials or {})}
    unknown = set(table) - set(MATERIALS)
    if unknown:
        raise AgentMapError(f"unknown material role {sorted(unknown)}; roles are {', '.join(MATERIALS)}")
    if closed:
        faces = [*faces, *_underside(faces)]
    move = np.array([*plan.shift, 0.0])
    left = {}
    k = 0
    for r in plan.given:
        # The left end of each side seen from outside: where `along` starts.
        flip = (area(r) < 0) != (r is not plan.given[0])
        for i in range(len(r)):
            left[k] = r[(i + 1) % len(r)] if flip else r[i]
            k += 1
    for f in faces:
        f.rings = [r + move for r in f.rings]
        f.o = f.o + move
        if own_edges and f.edge >= 0:
            u = float((np.array([*left[f.edge], 0.0]) - f.o) @ f.ux) if f.role != "flat" else 0.0
            f.o = f.o + f.ux * u
            f.uv = [r - (u, 0) for r in f.uv]
    names = names or {}
    geos = []
    for f in faces:
        v, t, uv = _mesh(f)
        name = names.get(f.edge) if f.role in ("slope", "lower") else None
        geos.append(Geo.of(name or table[f.role], v, t, uv))
    g = Geo.join([*geos, *(e.move(*move) for e in extra)])
    ways = {}
    for f in faces:
        if f.edge >= 0:
            ways.setdefault(f.edge, f.ux[:2])
    alias = {}
    for e, side in plan.alias.items():
        if own_edges and side in ways:
            alias[e] = (side, float((left[e] - left[side]) @ ways[side]))
    return Roof(g.parts, faces, plan.given, _lines(faces), eaves, alias)


def _lines(faces) -> list[Line]:
    seen, out = {}, []
    for k, f in enumerate(faces):
        for r in f.rings if f.role != "soffit" else ():
            key = [tuple(q) for q in np.round(r * 1e5).astype(np.int64).tolist()]
            for i in range(len(r)):
                a, b = key[i], key[(i + 1) % len(r)]
                j = seen.pop((b, a), None)
                if j is None:
                    seen[(a, b)] = (k, r[i], r[(i + 1) % len(r)])
                    continue
                # The shared border runs p to q with face g on its left.
                g, p, q = faces[j[0]], j[1], j[2]
                long = np.linalg.norm(q - p)
                if long < 1e-4 or g.role == f.role == "wall":
                    continue
                level = abs(q[2] - p[2]) < 1e-3 * long + 1e-4
                n1, n2 = g.normal, f.normal
                turn = float(np.cross(n1, n2) @ (q - p)) / long
                angle = math.degrees(math.atan2(abs(turn), float(n1 @ n2)))
                if "wall" in (g.role, f.role):
                    kind = "rake"
                elif turn < 0:
                    kind = "valley"
                elif not level:
                    kind = "hip"
                elif g.edge == f.edge >= 0 and g.role == f.role:
                    kind = "fold"
                elif "flat" in (g.role, f.role) or n1[:2] @ n2[:2] > 0:
                    kind = "break"
                else:
                    kind = "ridge"
                out.append(Line(kind, p, q, (g.edge, f.edge), (n1, n2), angle))
    for k, a, b in seen.values():
        f = faces[k]
        if (
            abs(a[2] - b[2]) < 1e-6
            and f.role in ("slope", "lower", "wall")
            and f.rings[0][:, 2].min() > a[2] - 1e-6
        ):
            out.append(Line("eaves", a, b, (f.edge, f.edge), (f.normal, f.normal), 0.0))
    return out


# ---------------------------------------------------------------- reading the footprint


@dataclass
class _Plan:
    rings: list  # outer counter-clockwise, holes clockwise: the inside is always on the left
    edges: list  # per ring, the caller's edge number of each side
    given: list  # caller's rings
    shift: np.ndarray
    alias: dict = field(default_factory=dict)  # caller's edge -> the side that carries it

    @property
    def polygon(self):
        from shapely import Polygon

        return Polygon(self.rings[0], self.rings[1:])


def _plan(footprint, holes=(), tidy: float = 0.005, specs=None) -> _Plan:
    from shapely import LineString, MultiPolygon, Polygon
    from shapely.geometry.polygon import orient
    from shapely.ops import unary_union

    given = []
    for r in [footprint, *holes]:
        r = np.asarray(r, float)
        if r.ndim != 2 or r.shape[1] < 2 or not np.isfinite(r).all():
            raise AgentMapError("a footprint is a list of (x, y) corners in metres")
        r = r[:, :2]
        if len(r) > 1 and np.allclose(r[0], r[-1], atol=1e-9, rtol=0):
            r = r[:-1]
        if len(r) < 3:
            raise AgentMapError("a footprint needs at least three corners")
        given.append(r)
    shift = given[0].mean(0)
    local = [r - shift for r in given]
    poly = Polygon(local[0], local[1:])
    if not poly.is_valid:
        want = abs(area(local[0])) - sum(abs(area(h)) for h in local[1:])
        poly = Polygon(local[0]).buffer(0)
        if len(local) > 1:
            poly = poly.difference(unary_union([Polygon(h).buffer(0) for h in local[1:]]))
        if isinstance(poly, MultiPolygon):
            big = max(poly.geoms, key=lambda g: g.area)
            if big.area < 0.98 * poly.area:
                raise AgentMapError(
                    f"this footprint falls apart into {len(poly.geoms)} pieces; roof each piece separately"
                )
            poly = big
        if not poly.area or abs(poly.area - want) > 0.05 * abs(want):
            raise AgentMapError("this footprint crosses itself; give its corners in order around the outline")
    if poly.area < 0.01:
        raise AgentMapError("this footprint has no area")
    # Sides after cleaning are matched to the caller's sides by position and direction.
    a = np.vstack(local)
    b = np.vstack([np.roll(r, -1, 0) for r in local])
    e = b - a
    long = np.maximum(np.linalg.norm(e, axis=1), 1e-12)
    e = e / long[:, None]
    poly = orient(poly)
    # A corner stays when the caller wants something different on each side of it.
    keep = np.zeros((0, 2))
    if specs:
        first = np.cumsum([0] + [len(r) for r in local])
        before = np.concatenate([np.roll(np.arange(first[k], first[k + 1]), 1) for k in range(len(local))])
        keep = a[[specs[i] != specs[before[i]] for i in range(len(a))]]
    rings, edges = [], []
    for ring in [poly.exterior, *poly.interiors]:
        r = _tidy(np.array(ring.coords)[:-1], tidy, keep)
        if len(r) < 3:
            continue
        d = np.roll(r, -1, 0) - r
        mid = r + d / 2
        d = d / np.linalg.norm(d, axis=1, keepdims=True)
        rel = mid[:, None] - a
        t = np.clip((rel * e).sum(2), 0, long)
        away = np.linalg.norm(rel - e * t[..., None], axis=2)
        edges.append(np.argmin(away + 0.5 * (1 - np.abs(d @ e.T)), 1).tolist())
        rings.append(r)
    if not rings or not LineString(rings[0]).length:
        raise AgentMapError("this footprint has no area")
    lo, dirs, ids = np.vstack(rings), np.vstack([np.roll(r, -1, 0) - r for r in rings]), sum(edges, [])
    length = np.linalg.norm(dirs, axis=1)
    dirs = dirs / length[:, None]
    alias = {}
    for k in range(len(a)):
        rel = (a[k] + b[k]) / 2 - lo
        t = np.clip((rel * dirs).sum(1), 0, length)
        away = np.linalg.norm(rel - dirs * t[:, None], axis=1) + 0.5 * (1 - np.abs(dirs @ e[k]))
        alias[k] = k if k in ids else ids[int(np.argmin(away))]
    return _Plan(rings, edges, given, shift, alias)


def _tidy(r, tol, keep):
    """Drop repeated corners, corners on a straight side, and spikes."""
    r = [q for i, q in enumerate(r) if np.linalg.norm(q - r[i - 1]) > 1e-6]
    k, calm = 0, 0
    while len(r) > 3 and calm < len(r):
        a, b, c = r[k % len(r) - 1], r[k % len(r)], r[(k + 1) % len(r)]
        ac = c - a
        long = np.linalg.norm(ac)
        off = abs(ac[0] * (b - a)[1] - ac[1] * (b - a)[0]) / max(long, 1e-12)
        u, w = b - a, c - b
        sharp = u @ w < -0.99999 * np.linalg.norm(u) * np.linalg.norm(w)
        held = len(keep) and np.abs(keep - b).max(1).min() < 1e-6
        if sharp or long < 1e-6 or (not held and (off < tol or min(u @ u, w @ w) < tol * tol)):
            r.pop(k % len(r))
            calm = 0
        else:
            k += 1
            calm += 1
        if r and k >= len(r):
            k = 0
    return np.array(r)


# ---------------------------------------------------------------- slopes from profiles


def _run(pitch: float) -> float:
    """Horizontal run per metre of rise."""
    if not 0 < pitch <= 90:
        raise AgentMapError(f"a pitch lies between 0 and 90 degrees (90 is a vertical wall), not {pitch}")
    return 0.0 if pitch > 89.99 else 1 / math.tan(math.radians(pitch))


def _solve(plan: _Plan, z0, stages, last, top=None, ridge=None):
    """Raise the outline. `stages` is a list of (height where it ends, {edge: run}), `last` the runs above.

    Returns the faces and the runs of the last stage. With `ridge` the last stage is stretched to end exactly there. With `top` it is cut flat."""
    rng = np.random.default_rng(7)
    for nudge in (0, 0, 1e-5, 1e-4, 5e-4, 2e-3):
        rings = [r + rng.normal(0, nudge, r.shape) if nudge else r for r in plan.rings]
        try:
            return _attempt(plan, rings, z0, stages, last, top, ridge)
        except _Open as e:
            raise AgentMapError(
                f"edges {e.args[0]} are vertical and close off a part that no slope reaches; "
                "give one of them a pitch, or cut the roof flat with top="
            ) from None
        except (_Broken, KeyError, IndexError):
            continue
    raise AgentMapError(
        "the slopes over this footprint could not be resolved; simplify it a little (tidy=0.05) and try again"
    )


def _attempt(plan, rings, z0, stages, last, top, ridge):
    runs = [*stages, (math.inf if top is None else top, last)]
    labels = []
    for ring, ids in zip(rings, plan.edges, strict=True):
        d = np.roll(ring, -1, 0) - ring
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        w = runs[0][1]
        labels.append([_Label(e, ring[i], d[i], w[e], z0, 0.0, 0) for i, e in enumerate(ids)])
    front = _Front(rings, labels, z0)
    start = len(front.nodes)
    knee = z0
    for k, (end, speed) in enumerate(runs):
        final = k == len(runs) - 1
        if k and front.loops:
            front.bend(speed.__getitem__, k, always=final and ridge is not None)
        knee = front.z if final else knee
        if end > front.z:
            front.rise(end)
    front.close()
    xyz = np.array(front.nodes)
    xyz[:start, :2] = np.vstack(plan.rings)
    stretch = 1.0
    if ridge is not None:
        high = xyz[:, 2].max()
        if high <= knee + 1e-9:
            if len(runs) > 1 and high < knee - 1e-6:
                raise AgentMapError(
                    f"the slopes already meet at z {high:.2f}, below the height where they bend"
                )
            raise _Broken("flat")
        stretch = (ridge - knee) / (high - knee)
        front.lids = [(z if z < knee else knee + (z - knee) * stretch, b) for z, b in front.lids]
        up = xyz[:, 2] > knee
        xyz[up, 2] = knee + (xyz[up, 2] - knee) * stretch
        for lab in front.labels:
            if lab.z >= knee - 1e-12:
                lab.w /= stretch
    faces = []
    for lab, half in zip(front.labels, front.half, strict=True):
        if not half:
            continue
        ux = np.array([*lab.d, 0.0])
        slant = math.hypot(1, lab.w)
        vx = np.array([*(lab.n * lab.w), 1.0]) / slant
        o = np.array([*lab.o, lab.z]) - vx * lab.v
        faces += _polygons(half, xyz, "wall" if lab.w == 0 else "slope", lab, o, ux, vx)
    for z, lid in front.lids:
        long = max(
            (r[(i + 1) % len(r)] - r[i] for r in plan.rings for i in range(len(r))), key=np.linalg.norm
        )
        ux = np.array([*long, 0.0]) / np.linalg.norm(long)
        vx = np.cross([0, 0, 1.0], ux)
        cap = _Label(-1, None, None, 0, 0, 0, len(runs))
        faces += _polygons(lid, xyz, "flat", cap, np.array([0, 0, z]), ux, vx)
    covered = sum(area(r[:, :2]) for f in faces if f.role != "wall" for r in f.rings)
    want = plan.polygon.area
    if abs(covered - want) > 1e-3 + 1e-5 * want:
        raise _Broken("the faces do not cover the footprint")
    return faces, {e: w / stretch for e, w in last.items()}


def _polygons(half, xyz, role, lab, o, ux, vx) -> list[Face]:
    flat = (xyz - o) @ np.column_stack([ux, vx])
    rings = _rings(half, lambda i: flat[i])
    outer, inner = [], []
    for r in rings:
        a = area(flat[r])
        if abs(a) > 1e-9:
            (outer if a > 0 else inner).append(r)
    if inner and not outer:
        raise _Broken("a face is inside out")
    groups = [[r] for r in outer]
    for h in inner:
        home = [g for g in groups if _inside(flat[h].mean(0), flat[g[0]])] or groups[:1]
        home[0].append(h)
    out = []
    for g in groups:
        f = Face(role, lab.edge, lab.stage, [xyz[r] for r in g], [flat[r] for r in g], o, ux, vx)
        t = _triangulate(f.uv)
        p = np.vstack(f.uv)[t]
        e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        filled = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum() / 2
        if abs(filled - sum(area(r) for r in f.uv)) > 1e-4 + 1e-5 * filled:
            raise _Broken("a face crosses itself")
        out.append(f)
    return out


# ---------------------------------------------------------------- kinds of roof


def _specs(edges, count, allowed):
    """One dict per edge of the footprint. `edges` maps a number to "wall", a pitch, or a dict."""
    out = [{} for _ in range(count)]
    for k, v in (edges or {}).items():
        if not isinstance(k, (int, np.integer)) or not 0 <= k < count:
            raise AgentMapError(f"this footprint has edges 0 to {count - 1} (holes included), not {k!r}")
        if isinstance(v, str):
            if v not in ("wall", "gable", "party"):
                raise AgentMapError(f'edge {k}: a word can only be "wall" (vertical), not {v!r}')
            v = {"wall": True}
        elif isinstance(v, (int, float)):
            v = {"pitch": float(v)}
        bad = set(v) - {"wall", *allowed}
        if bad:
            raise AgentMapError(f"edge {k}: unknown {sorted(bad)}; possible: wall, {', '.join(allowed)}")
        if any(not math.isfinite(v[q]) for q in ("pitch", "eaves", "lower", "setback", "curve") if q in v):
            raise AgentMapError(f"edge {k}: every number must be finite")
        out[k] = {q: x for q, x in v.items() if q != "wall" or x}
    return out


def _count(footprint, holes):
    n = 0
    for r in [footprint, *holes]:
        r = np.asarray(r, float)
        n += len(r) - (len(r) > 1 and bool(np.allclose(r[0], r[-1], atol=1e-9, rtol=0)))
    return n


def _raised(specs, eaves):
    """Heights at which edges with eaves of their own start to slope."""
    own = {i: float(s["eaves"]) for i, s in enumerate(specs) if "eaves" in s}
    low = [i for i, z in own.items() if z < eaves - 1e-9]
    if low:
        raise AgentMapError(f"edges {low} have eaves below {eaves}; `eaves` is the lowest of all")
    return own


def _above(z, low, what):
    if z is not None and z <= low + 1e-9:
        raise AgentMapError(f"{what} at {z} must be above {low:.2f}")


def _overhung(plan, runs, out, main):
    """The plan with its sloping edges pushed out and down, so that the slopes still pass through the walls."""
    from shapely import Polygon

    drop = out / main
    rings, edges = [], []
    for ring, ids in zip(plan.rings, plan.edges, strict=True):
        d = np.roll(ring, -1, 0) - ring
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        labs = [_Label(e, ring[i], d[i], runs[e], 0, 0, 0) for i, e in enumerate(ids)]
        r, es = [], []
        for i, e in enumerate(ids):
            v = _meet(labs[i - 1], labs[i])
            if v is None:
                r.append(ring[i] - labs[i - 1].n * labs[i - 1].w * drop)
                es.append(-1)
                r.append(ring[i] - labs[i].n * labs[i].w * drop)
            else:
                r.append(ring[i] - v * drop)
            es.append(e)
        rings.append(np.array(r))
        edges.append(es)
    if not Polygon(rings[0], rings[1:]).is_valid:
        raise AgentMapError(f"an overhang of {out} m makes the eaves run into each other; use a smaller one")
    return _Plan(rings, edges, plan.given, plan.shift, plan.alias), drop


def _ends(plan, faces) -> list[int]:
    """Which edges close a wing: their hip would end in a point between two nearly opposite sides."""
    found = []
    for ring, ids in zip(plan.rings, plan.edges, strict=True):
        d = np.roll(ring, -1, 0) - ring
        long = np.linalg.norm(d, axis=1)
        d /= long[:, None]
        k = len(ids)
        for i, e in enumerate(ids):
            if d[i - 1] @ d[(i + 1) % k] > -0.5 or d[i - 1][0] * d[i][1] - d[i - 1][1] * d[i][0] < 0:
                continue
            uv = np.vstack([r for f in faces if f.edge == e for r in f.uv])
            high = uv[uv[:, 1] > 0.9 * uv[:, 1].max()]
            if np.ptp(high[:, 0]) < 0.2 * long[i]:
                found.append((round(float(long[i]), 1), e, {ids[i - 1], ids[(i + 1) % k]}))
    chosen = []
    for _, e, beside in sorted(found, key=lambda f: (f[0], f[1])):
        if not beside & set(chosen):
            chosen.append(e)
    return chosen


def _sloped(
    footprint, holes, eaves, ridge, pitch, top, edges, overhang, fascia, verge, tidy, closed, materials,
    ends="none", clip=0.0,
) -> Roof:  # fmt: skip
    specs = _specs(edges, _count(footprint, holes), ("pitch", "eaves", "material"))
    plan = _plan(footprint, holes, tidy, specs)
    _above(ridge, eaves, "the ridge")
    _above(top, eaves, "the flat top")
    main = _run(35.0 if pitch is None else pitch)
    if not main:
        raise AgentMapError("the main pitch must be below 90 degrees")
    if ridge is not None and pitch is not None:
        raise AgentMapError(
            "give either a ridge height or a pitch; the other follows. To cut a roof flat use top="
        )
    if overhang < 0 or verge < 0:
        raise AgentMapError("overhang and verge cannot be negative")
    runs = {
        i: 0.0 if s.get("wall") else _run(s["pitch"]) if "pitch" in s else main for i, s in enumerate(specs)
    }
    runs[-1] = 0.0
    used = {e for ids in plan.edges for e in ids}
    if ends == "auto" and not any(s.get("wall") for s in specs):
        for e in _ends(plan, _solve(plan, eaves, [], runs)[0]):
            if not specs[e]:
                runs[e] = 0.0
        if not any(runs[e] == 0 for e in used):
            raise AgentMapError('no edge here closes a wing; name the gables yourself: edges={3: "wall"}')
    raised = _raised(specs, eaves)

    def stages(runs):
        marks = sorted({z for z in raised.values() if z > eaves + 1e-9})
        return [
            (z, {e: 0.0 if raised.get(e, eaves) >= z - 1e-9 else w for e, w in runs.items()}) for z in marks
        ]

    faces, runs = _solve(plan, eaves, stages(runs), runs, top, ridge)
    if clip:
        high = max(float(r[:, 2].max()) for f in faces for r in f.rings)
        knee = high - clip * (high - eaves)
        walls = [e for e in used if runs[e] == 0 and not specs[e].get("wall")] or [
            e for e in used if runs[e] == 0
        ]
        slope = next(w for w in runs.values() if w)
        above = {e: _run(specs[e]["pitch"]) if "pitch" in specs[e] else slope for e in walls}
        low = [*stages(runs), (knee, runs)]
        if any(z > knee for z, _ in low):
            raise AgentMapError("raised eaves lie above the height where the half-hip starts")
        faces, _ = _solve(plan, eaves, low, {**runs, **above}, top)
    wide, z0, extra = plan, eaves, []
    if overhang:
        if raised or clip:
            raise AgentMapError("an overhang goes with eaves of one height and without half-hips")
        wide, drop = _overhung(plan, runs, overhang, max(runs.values()))
        z0 = eaves - drop
        faces, _ = _solve(wide, z0, [], runs, top)
    if verge:
        extra += [_verge(faces, f, verge, fascia, (materials or {}).get("slope", MATERIALS["slope"]))
                  for f in faces if f.role == "wall" and f.edge >= 0]  # fmt: skip
    if overhang:
        # A boxed eaves: fascia board and soffit below the outer edge of the slopes.
        faces = [*faces, *_skirt(wide, z0, fascia)]
        closed = True
    names = {i: s["material"] for i, s in enumerate(specs) if "material" in s}
    return _assemble(wide, faces, eaves, materials, names=names, extra=extra, closed=closed)


def _skirt(plan, z, height) -> list[Face]:
    out = []
    for ring in plan.rings:
        for i, a in enumerate(ring):
            b = ring[(i + 1) % len(ring)]
            d = np.array([*(b - a), 0.0])
            d /= np.linalg.norm(d)
            r = [[*a, z - height], [*b, z - height], [*b, z], [*a, z]]
            out.append(
                _face("soffit", -1, [np.array(r)], np.array([*a, z - height]), d, np.array([0, 0, 1.0]))
            )
    return out


def _verge(faces, wall, out, thick, material) -> Geo:
    """The slope carried past a gable: a strip of roof along its rakes."""
    r = wall.rings[0]
    n = wall.normal * out
    low = r[:, 2].min()
    geos = []
    for p, q in zip(r, np.roll(r, -1, 0), strict=True):
        flat = math.hypot(*(q - p)[:2])
        if flat < 1e-6 or max(p[2], q[2]) < low + 1e-6:
            continue
        # Walking the outline counter-clockwise from outside, the rakes run from right to left.
        d = np.array([0, 0, thick])
        c = np.array([p, q, q - d, p - d])
        v = np.vstack([c, c + n])
        quads = [(4, 0, 1, 5), (7, 6, 2, 3), (4, 5, 6, 7), (0, 3, 2, 1), (4, 7, 3, 0), (5, 1, 2, 6)]
        f = [t for a, b, e, g in quads for t in ((a, b, e), (a, e, g))]
        slant = np.linalg.norm(q - p) / max(abs(q[2] - p[2]), 1e-9) if abs(q[2] - p[2]) > 1e-6 else 0
        vs = [(p[2] - low) * slant, (q[2] - low) * slant] if slant else [0.0, flat]
        g = Geo.of(material, v, f)
        uv = g.parts[material].uv
        uv[:6] = np.array([[out, vs[0]], [0, vs[0]], [0, vs[1]], [out, vs[0]], [0, vs[1]], [out, vs[1]]])
        geos.append(g)
    return Geo.join(geos)


def hip_roof(
    footprint, *, holes=(), eaves=0.0, ridge=None, pitch=None, top=None, edges=None, overhang=0.0, fascia=0.15,
    tidy=0.005, closed=False, materials=None,
) -> Roof:  # fmt: skip
    """Every edge slopes (35 degrees unless `pitch` or `ridge` says otherwise), except those made a "wall"."""
    return _sloped(
        footprint, holes, eaves, ridge, pitch, top, edges, overhang, fascia, 0.0, tidy, closed, materials
    )


def gable_roof(
    footprint, *, holes=(), eaves=0.0, ridge=None, pitch=None, top=None, edges=None, overhang=0.0, fascia=0.15,
    verge=0.0, tidy=0.005, closed=False, materials=None,
) -> Roof:  # fmt: skip
    """Slopes between vertical ends. The ends of the wings are found by themselves unless `edges` names walls.
    `verge` carries the roof past the gables."""
    return _sloped(
        footprint,
        holes,
        eaves,
        ridge,
        pitch,
        top,
        edges,
        overhang,
        fascia,
        verge,
        tidy,
        closed,
        materials,
        "auto",
    )


def half_hip_roof(
    footprint, *, holes=(), eaves=0.0, ridge=None, pitch=None, clip=0.4, edges=None, tidy=0.005, closed=False,
    materials=None,
) -> Roof:  # fmt: skip
    """A gable whose upper part, the share `clip` of its height, leans back as a small hip."""
    if not 0 < clip < 1:
        raise AgentMapError(f"clip is a share between 0 and 1 of the gable's height, not {clip}")
    return _sloped(
        footprint,
        holes,
        eaves,
        ridge,
        pitch,
        None,
        edges,
        0.0,
        0.0,
        0.0,
        tidy,
        closed,
        materials,
        "auto",
        clip,
    )


def mansard_roof(
    footprint, *, holes=(), eaves=0.0, break_z=None, ridge=None, lower=75.0, setback=None, pitch=None, curve=0.0,
    top=None, edges=None, segments=8, tidy=0.005, closed=False, materials=None,
) -> Roof:  # fmt: skip
    """A steep lower slope (brisis) up to `break_z`, then a shallow one (terrasson) up to `ridge`.

    The steep part follows from `lower` degrees or from `setback`, the metres it leans back by the break.
    `curve` bends it: 1 a quarter ellipse bulging outwards as in Paris, -1 the same hollow, 0 straight.
    The upper part has 20 degrees unless `pitch` or `ridge` says otherwise; `top` cuts it flat.
    `edges`: "wall" for party walls, or a dict with any of lower, setback, curve, pitch, eaves, material.
    """
    allowed = ("lower", "setback", "curve", "pitch", "eaves", "material")
    specs = _specs(edges, _count(footprint, holes), allowed)
    plan = _plan(footprint, holes, tidy, specs)
    knee = eaves + 2.8 if break_z is None else break_z
    _above(knee, eaves, "the break")
    _above(ridge, knee, "the ridge")
    _above(top, knee, "the flat top")
    if ridge is not None and pitch is not None:
        raise AgentMapError("give either a ridge height or the upper pitch; the other follows")
    raised = _raised(specs, eaves)
    late = [i for i, z in raised.items() if z >= knee]
    if late:
        raise AgentMapError(f"edges {late} have eaves at or above the break at {knee}")
    bent = curve or any(s.get("curve") for s in specs)
    turns = np.sin(np.linspace(0, math.pi / 2, segments + 1)) if bent else np.array([0.0, 1.0])
    marks = {round(eaves + (knee - eaves) * float(t), 9) for t in turns[1:-1]} | {knee}
    marks = sorted(marks | {z for z in raised.values() if z > eaves + 1e-9})
    marks = [z for i, z in enumerate(marks) if z == knee or marks[i + 1] - z > 1e-4]

    def inwards(s, e, z):
        """How far the lower slope of an edge has moved in at height z."""
        base = raised.get(e, eaves)
        if s.get("wall") or z <= base:
            return 0.0
        back = s.get("setback")
        if back is None:
            own = "lower" in s or setback is None
            back = (knee - base) * _run(s.get("lower", lower)) if own else setback
        if back < 0:
            raise AgentMapError("a setback cannot be negative")
        c = float(s.get("curve", curve))
        if not -1 <= c <= 1:
            raise AgentMapError(f"curve lies between -1 (hollow) and 1 (bulging), not {c}")
        t = min((z - base) / (knee - base), 1.0)
        arc = 1 - math.sqrt(1 - t * t) if c >= 0 else math.sqrt(1 - (1 - t) ** 2)
        return back * ((1 - abs(c)) * t + abs(c) * arc)

    stages, z = [], eaves
    for m in marks:
        speed = {e: (inwards(s, e, m) - inwards(s, e, z)) / (m - z) for e, s in enumerate(specs)}
        stages.append((m, {**speed, -1: 0.0}))
        z = m
    flat = _run(20.0 if pitch is None else pitch)
    last = {
        e: 0.0 if s.get("wall") else _run(s["pitch"]) if "pitch" in s else flat for e, s in enumerate(specs)
    }
    faces, _ = _solve(plan, eaves, stages, {**last, -1: 0.0}, top, ridge)
    for f in faces:
        if f.role == "slope" and f.stage < len(stages):
            f.role = "lower"
    names = {i: s["material"] for i, s in enumerate(specs) if "material" in s}
    return _assemble(plan, faces, eaves, materials, names=names, closed=closed)


def _polys(g) -> list:
    from shapely.geometry.polygon import orient

    return [orient(p) for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon" and p.area > 1e-6]


def _band(outer, inner, z, stages, top) -> list[Face]:
    """A solid ring between two outlines, its edges shaped by `stages` of (height, run)."""
    faces = []
    for p in _polys(outer.difference(inner)):
        rings = [np.array(r.coords)[:-1] for r in [p.exterior, *p.interiors]]
        rings = [_tidy(r, 0.001, np.zeros((0, 2))) for r in rings]
        rings = [r for r in rings if len(r) > 2]
        ids, k = [], 0
        for r in rings:
            ids.append(list(range(k, k + len(r))))
            k += len(r)
        plan = _Plan(rings, ids, [], np.zeros(2))
        every = range(-1, k)
        runs = [(h, dict.fromkeys(every, w)) for h, w in stages]
        made, _ = _solve(plan, z, runs, dict.fromkeys(every, stages[-1][1]), top)
        for f in made:
            f.edge = -1
        faces += made
    return faces


def flat_roof(
    footprint, *, holes=(), eaves=0.0, parapet=1.0, thickness=0.3, coping=0.06, lip=0.04, rounding=0.0,
    tidy=0.005, closed=False, materials=None,
) -> Roof:  # fmt: skip
    """A deck at `eaves` behind a parapet rising `parapet` metres above it (0: none).

    `coping` is the thickness of the cover stones, which reach `lip` beyond the parapet on both sides.
    `rounding` softens the parapet's shoulders with that radius, as lime and coral plaster has it, and takes
    the place of the coping. A Gulf roof: parapet=1.2, thickness=0.45, rounding=0.15.
    """
    plan = _plan(footprint, holes, tidy)
    outline = plan.polygon
    if parapet < 0:
        raise AgentMapError("a parapet cannot be lower than the deck")
    up, side = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    long = max((r[(i + 1) % len(r)] - r[i] for r in plan.rings for i in range(len(r))), key=np.linalg.norm)
    up[:2] = long / np.linalg.norm(long)
    side = np.cross([0, 0, 1.0], up)

    def deck(p):
        rings = [np.array(r.coords)[:-1] for r in [p.exterior, *p.interiors]]
        flat = [np.column_stack([r, np.full(len(r), float(eaves))]) for r in rings]
        return _face("flat", -1, flat, np.array([0, 0, float(eaves)]), up, side)

    if not parapet:
        return _assemble(plan, [deck(outline)], eaves, materials, closed=closed)
    inner = outline.buffer(-thickness, join_style="mitre", mitre_limit=3)
    decks = _polys(inner)
    if thickness <= 0 or not decks:
        raise AgentMapError(f"a parapet {thickness} m thick leaves no deck on this footprint")
    if not 0 <= rounding <= min(thickness / 2, parapet):
        raise AgentMapError(f"rounding can be 0 to {min(thickness / 2, parapet):.2f} here, not {rounding}")
    crown = eaves + parapet - (coping if not rounding else 0)
    if crown <= eaves:
        raise AgentMapError("the coping is thicker than the parapet is high")
    stages = [(crown - rounding, 0.0)] if rounding < parapet else []
    if rounding:
        t = np.radians(np.linspace(0, 88, 7))
        x, z = rounding * (1 - np.cos(t)) * 0.98, rounding * np.sin(t) / math.sin(t[-1])
        stages += [
            (crown - rounding + z[i + 1], (x[i + 1] - x[i]) / (z[i + 1] - z[i])) for i in range(len(t) - 1)
        ]
        stages[-1] = (crown, stages[-1][1])
    else:
        stages = [(crown, 0.0)]
    # The deck sits inside the ring; the underside of the ring is closed by the building below.
    faces = [deck(p) for p in decks]
    band = _band(outline, inner, eaves, stages, crown)
    for f in band:
        f.role = "wall"
    faces += band
    extra = []
    if coping and not rounding:
        name = (materials or {}).get("coping", MATERIALS["coping"])
        cover = outline.buffer(lip, join_style="mitre", mitre_limit=3)
        cover = cover.difference(outline.buffer(-thickness - lip, join_style="mitre", mitre_limit=3))
        for p in _polys(cover):
            rings = [np.array(r.coords)[:-1] for r in [p.exterior, *p.interiors]]
            extra.append(extrude(rings[0], crown, crown + coping, name, rings[1:]))
    roof = _assemble(plan, faces, eaves, materials, extra=extra)
    if closed:
        name = (materials or {}).get("soffit", MATERIALS["soffit"])
        ring = [np.array(r.coords)[:-1] + plan.shift for r in [outline.exterior, *outline.interiors]]
        roof.parts = Geo.join([Geo(roof.parts), face(ring[0], name, ring[1:], eaves, down=True)]).parts
    return roof


# ---------------------------------------------------------------- heights that depend on one direction


def _heading(v) -> np.ndarray:
    a = math.radians(v)
    return np.array([math.sin(a), math.cos(a)])


def _axes(plan):
    """Long and short direction of the footprint."""
    box_ = plan.polygon.minimum_rotated_rectangle
    c = np.array(box_.exterior.coords)[:-1]
    e = [c[1] - c[0], c[2] - c[1]]
    e.sort(key=lambda q: -np.linalg.norm(q))
    long, short = (q / np.linalg.norm(q) for q in e)
    return long, short


def _field(plan, z0, s_dir, pieces, edge_of, riser="glazing") -> list[Face]:
    """Faces over the footprint whose height depends only on the distance s along `s_dir`.

    `pieces` are (s0, z0, s1, z1), in order; heights may jump between them. Walls close the sides."""
    from shapely import Polygon
    from shapely import box as area_box

    t_dir = np.array([-s_dir[1], s_dir[0]])
    m = np.column_stack([s_dir, t_dir])
    joints = [p[0] for p in pieces[1:]]
    rings, owners = [], []
    for ring, ids in zip(plan.rings, plan.edges, strict=True):
        r = ring @ m
        for s in joints:
            r[np.abs(r[:, 0] - s) < 1e-6, 0] = s
        pts, own = [], []
        for i, e in enumerate(ids):
            a, b = r[i], r[(i + 1) % len(r)]
            cuts = sorted((s - a[0]) / (b[0] - a[0]) for s in joints if (a[0] - s) * (b[0] - s) < 0)
            chain = [a] + [a + (b - a) * k for k in cuts]
            for q in chain[1:]:
                q[0] = min(joints, key=lambda s, q=q: abs(s - q[0]))
            pts += chain
            own += [(e, i)] * len(chain)
        rings.append(np.array(pts))
        owners.append(own)
    poly = Polygon(rings[0], rings[1:])
    lo, hi = poly.bounds[1] - 1, poly.bounds[3] + 1

    def height(k, s):
        a, za, b, zb = pieces[k]
        return za + (zb - za) * (s - a) / (b - a)

    def world(q, z):
        return np.column_stack([np.asarray(q) @ m.T, z])

    cells = []
    for k, (a, _, b, _) in enumerate(pieces):
        first, last = k == 0, k == len(pieces) - 1
        cut = poly.intersection(
            area_box(poly.bounds[0] - 1 if first else a, lo, poly.bounds[2] + 1 if last else b, hi)
        )
        cells += [(k, [np.array(r.coords)[:-1] for r in [p.exterior, *p.interiors]]) for p in _polys(cut)]
    faces, marks = [], {}
    corners = np.vstack([r for _, rs in cells for r in rs] + rings)
    for s in joints:
        t = np.sort(corners[np.abs(corners[:, 0] - s) < 1e-7, 1])
        marks[s] = t[np.concatenate([[True], np.diff(t) > 1e-7])] if len(t) else t

    def noded(r):
        out = []
        for i, a in enumerate(r):
            b = r[(i + 1) % len(r)]
            out.append(a)
            if abs(a[0] - b[0]) < 1e-7:
                for s in joints:
                    if abs(a[0] - s) < 1e-7:
                        t = [q for q in marks[s] if min(a[1], b[1]) + 1e-7 < q < max(a[1], b[1]) - 1e-7]
                        out += [np.array([s, q]) for q in (t if b[1] > a[1] else t[::-1])]
        return np.array(out)

    base = {}
    left = corners[:, 1].min(), corners[:, 1].max()
    for k, rs in cells:
        rs = [noded(r) for r in rs]
        a, za, b, zb = pieces[k]
        rising = zb >= za
        slant = math.hypot(b - a, zb - za)
        up = 1 if rising else -1
        vx = np.array([*(s_dir * up * (b - a) / slant), abs(zb - za) / slant])
        ux = np.array([*(-t_dir * up), 0.0])
        low = za if rising else zb
        start = np.array([a if rising else b, left[1] if rising else left[0]])
        o = np.array([*(start @ m.T), low])
        # Along a curved roof the slope length runs on from piece to piece.
        o = o - vx * base.setdefault(k, sum(math.hypot(q[2] - q[0], q[3] - q[1]) for j, q in enumerate(pieces)
                                            if (q[3] >= q[1]) == rising and (j < k if rising else j > k)
                                            and riser == "wall"))  # fmt: skip
        f = _face("slope", edge_of(k), [world(r, height(k, r[:, 0])) for r in rs], o, ux, vx, k)
        faces.append(f)
    # Vertical faces where the height jumps.
    for k, s in enumerate(joints):
        za, zb = height(k, s), height(k + 1, s)
        if abs(za - zb) < 1e-9:
            continue
        t = marks[s]
        for t0, t1 in zip(t[:-1], t[1:], strict=True):
            from shapely import Point

            if not poly.contains(Point(s, (t0 + t1) / 2)):
                continue
            z = [min(za, zb)] * 2 + [max(za, zb)] * 2
            a, b = (t0, t1) if za > zb else (t1, t0)
            q = world([[s, a], [s, b], [s, b], [s, a]], z)
            d = (q[1] - q[0]) / np.linalg.norm(q[1] - q[0])
            faces.append(_face(riser, edge_of(k), [q], q[0], d, np.array([0, 0, 1.0]), k))
    # Walls under the edges.
    for r, own in zip(rings, owners, strict=True):
        n = len(r)
        i = 0
        while i < n:
            j = i
            while j + 1 < n and own[j + 1] == own[i]:
                j += 1
            chain = [r[q % n] for q in range(i, j + 2)]
            d = chain[-1] - chain[0]
            d = d / np.linalg.norm(d)
            tops = []
            for a, b in zip(chain[:-1], chain[1:], strict=True):
                s = (a[0] + b[0]) / 2 - d[1] * 1e-6
                k = int(np.searchsorted(joints, s, side="right"))
                tops += [(a, height(k, a[0])), (b, height(k, b[0]))]
            o, d3 = world([chain[0]], [z0])[0], np.array([*(m @ d), 0.0])
            part = []
            for q, z in tops:
                part.append((q, z))
                if z < z0 + 1e-7 and len(part) > 1:
                    _wall_piece(faces, part, z0, own[i][0], o, d3, world)
                    part = [(q, z0)]
            _wall_piece(faces, part, z0, own[i][0], o, d3, world)
            i = j + 1
    return faces


def _wall_piece(faces, part, z0, edge, o, d, world):
    pts = [(part[0][0], z0), (part[-1][0], z0)] + part[::-1]
    keep = []
    for q, z in pts:
        if not keep or max(abs(q - keep[-1][0]).max(), abs(z - keep[-1][1])) > 1e-7:
            keep.append((q, z))
    if len(keep) > 1 and max(abs(keep[0][0] - keep[-1][0]).max(), abs(keep[0][1] - keep[-1][1])) < 1e-7:
        keep.pop()
    if len(keep) > 2:
        f = _face(
            "wall", edge, [world([q for q, _ in keep], [z for _, z in keep])], o, d, np.array([0, 0, 1.0])
        )
        if abs(area(f.uv[0])) > 1e-9:
            faces.append(f)


def _facing_edge(plan, way) -> int:
    """The footprint edge that looks most towards `way`, long edges first."""
    best = None
    for ring, ids in zip(plan.rings[:1], plan.edges[:1], strict=True):
        d = np.roll(ring, -1, 0) - ring
        score = d[:, 1] * way[0] - d[:, 0] * way[1]
        best = ids[int(np.argmax(score))]
    return best


def _outwards(plan, edge):
    """Direction an edge looks to, away from the roof."""
    side = plan.alias.get(edge)
    for ring, ids in zip(plan.rings, plan.edges, strict=True):
        if side in ids:
            i = ids.index(side)
            d = ring[(i + 1) % len(ring)] - ring[i]
            return np.array([d[1], -d[0]]) / np.linalg.norm(d)
    raise AgentMapError(f"this footprint has edges 0 to {max(plan.alias)}, not {edge}")


def shed_roof(
    footprint, *, holes=(), eaves=0.0, ridge=None, pitch=None, low=None, facing=None, tidy=0.005, closed=False,
    materials=None,
) -> Roof:  # fmt: skip
    """One plane, 10 degrees unless `pitch` or `ridge` says otherwise. Water runs to edge `low`, or towards the
    heading `facing`; by default to the longest edge. Below the plane, walls rise from `eaves`."""
    plan = _plan(footprint, holes, tidy)
    if facing is not None:
        down = _heading(facing)
    else:
        ring = plan.rings[0]
        long = int(np.argmax(np.linalg.norm(np.roll(ring, -1, 0) - ring, axis=1)))
        down = _outwards(plan, plan.edges[0][long] if low is None else low)
    s = np.vstack(plan.rings) @ -down
    s0, s1 = float(s.min()), float(s.max())
    _above(ridge, eaves, "the ridge")
    if ridge is not None and pitch is not None:
        raise AgentMapError("give either a ridge height or a pitch; the other follows")
    run = _run(10.0 if pitch is None else pitch)
    if not run:
        raise AgentMapError("the pitch of a shed roof must be below 90 degrees")
    high = eaves + (s1 - s0) / run if ridge is None else ridge
    e = _facing_edge(plan, down)
    faces = _field(plan, eaves, -down, [(s0, eaves, s1, high)], lambda k: e)
    return _assemble(plan, faces, eaves, materials, closed=closed)


def sawtooth_roof(
    footprint, *, holes=(), eaves=0.0, ridge=None, pitch=None, bay=6.0, facing=0.0, tidy=0.005, closed=False,
    materials=None,
) -> Roof:  # fmt: skip
    """Factory north lights: slopes of 30 degrees (or up to `ridge`) between upright glazing that looks to the
    heading `facing`. The span is divided into equal teeth close to `bay` metres; tooth i is edge i of `frame`."""
    plan = _plan(footprint, holes, tidy)
    way = _heading(facing)
    s = np.vstack(plan.rings) @ way
    s0, s1 = float(s.min()), float(s.max())
    if bay <= 0:
        raise AgentMapError("a bay needs a positive width")
    n = max(1, round((s1 - s0) / bay))
    step = (s1 - s0) / n
    _above(ridge, eaves, "the ridge")
    if ridge is not None and pitch is not None:
        raise AgentMapError("give either a ridge height or a pitch; the other follows")
    run = _run(30.0 if pitch is None else pitch)
    if not run:
        raise AgentMapError("the pitch of the slopes must be below 90 degrees")
    high = eaves + step / run if ridge is None else ridge
    pieces = [(s0 + i * step, eaves, s0 + (i + 1) * step, high) for i in range(n)]
    faces = _field(plan, eaves, way, pieces, lambda k: k)
    return _assemble(plan, faces, eaves, materials, closed=closed, own_edges=False)


def vault_roof(
    footprint, *, holes=(), eaves=0.0, ridge=None, axis=None, segments=24, tidy=0.005, closed=False,
    materials=None,
) -> Roof:  # fmt: skip
    """A barrel vault along the footprint's length (or the heading `axis`): half round, or flatter with `ridge`."""
    plan = _plan(footprint, holes, tidy)
    along = _axes(plan)[0] if axis is None else _heading(axis)
    way = np.array([along[1], -along[0]])
    s = np.vstack(plan.rings) @ way
    s0, s1 = float(s.min()), float(s.max())
    half = (s1 - s0) / 2
    _above(ridge, eaves, "the ridge")
    rise = half if ridge is None else ridge - eaves
    if rise > half + 1e-9:
        raise AgentMapError(
            f"a round vault over {2 * half:.2f} m rises at most {half:.2f} m, to z {eaves + half:.2f}"
        )
    if segments < 2:
        raise AgentMapError("a vault needs at least 2 segments")
    r = (half * half + rise * rise) / (2 * rise)
    a = math.asin(min(1.0, half / r))
    t = np.linspace(-a, a, segments + segments % 2 + 1)
    x, z = (s0 + s1) / 2 + r * np.sin(t), eaves + r * np.cos(t) - (r - rise)
    x[0], x[-1], z[0], z[-1] = s0, s1, eaves, eaves
    pieces = [(x[i], z[i], x[i + 1], z[i + 1]) for i in range(len(x) - 1)]
    e = _facing_edge(plan, -way), _facing_edge(plan, way)
    faces = _field(plan, eaves, way, pieces, lambda k: e[2 * k >= len(pieces)], "wall")
    return _assemble(plan, faces, eaves, materials, closed=closed)


# ---------------------------------------------------------------- to a point


def _centre(plan, centre=None):
    """A point that sees every edge from the inside."""
    from shapely import Polygon

    if len(plan.rings) > 1:
        raise AgentMapError("a roof rising to one point cannot have a courtyard; use hip or mansard")
    ring = plan.rings[0]
    d = np.roll(ring, -1, 0) - ring

    def sees(c):
        rel = c - ring
        return bool(((d[:, 0] * rel[:, 1] - d[:, 1] * rel[:, 0]) / np.linalg.norm(d, axis=1)).min() > 1e-3)

    if centre is not None:
        c = np.asarray(centre, float)[:2] - plan.shift
        if not sees(c):
            raise AgentMapError(
                f"from {tuple(map(float, centre))} not every edge of the footprint can be seen"
            )
        return c
    c = np.array(plan.polygon.centroid.coords[0])
    if sees(c):
        return c
    core, far = plan.polygon, 1e4
    for p, e in zip(ring, d / np.linalg.norm(d, axis=1, keepdims=True), strict=True):
        n = np.array([-e[1], e[0]])
        core = core.intersection(
            Polygon([p - e * far, p + e * far, p + e * far + n * far, p - e * far + n * far])
        )
        if core.is_empty:
            break
    if core.is_empty or core.area < 1e-3 or not sees(np.array(core.centroid.coords[0])):
        raise AgentMapError(
            "no single point sees every edge of this footprint; use hip, or dome with a radius"
        )
    return np.array(core.centroid.coords[0])


def _loft(plan, centre, profile) -> list[Face]:
    """The outline scaled towards a centre: `profile` is a list of (scale, z), the last scale may be 0."""
    ring = plan.rings[0]
    d = np.roll(ring, -1, 0) - ring
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    levels = [np.column_stack([centre + (ring - centre) * k, np.full(len(ring), z)]) for k, z in profile]
    faces = []
    for i, e in enumerate(plan.edges[0]):
        j, ux, v = (i + 1) % len(ring), np.array([*d[i], 0.0]), 0.0
        for s, (lo, hi) in enumerate(zip(levels[:-1], levels[1:], strict=True)):
            r = [lo[i], lo[j], hi[j], hi[i]] if profile[s + 1][0] > 1e-9 else [lo[i], lo[j], hi[i]]
            up = hi[i] - lo[i]
            up = up - ux * (up @ ux)
            slant = np.linalg.norm(up)
            vx = up / slant
            o = lo[i] - vx * v
            o = o + ux * ((np.array([*ring[i], 0.0]) - o) @ ux)
            faces.append(_face("slope", e, [np.array(r)], o, ux, vx, s))
            v += slant
    if profile[-1][0] > 1e-9:
        top = levels[-1]
        faces.append(
            _face(
                "flat", -1, [top], np.array([0, 0, top[0, 2]]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
            )
        )
    return faces


def pyramid_roof(
    footprint, *, holes=(), eaves=0.0, ridge=None, pitch=None, curve=0.0, centre=None, segments=10, tidy=0.005,
    closed=False, materials=None,
) -> Roof:  # fmt: skip
    """Every edge rises to one point: pyramids, spires, and cones over round towers.

    `curve` bends the slopes: -1 deeply hollow (tents, witch's hats), 1 bulging. `pitch` counts at the edge
    nearest to the centre and is 45 unless `ridge` is given."""
    plan = _plan(footprint, holes, tidy)
    c = _centre(plan, centre)
    _above(ridge, eaves, "the top")
    if ridge is not None and pitch is not None:
        raise AgentMapError("give either the height of the top or a pitch; the other follows")
    if not -1 < curve <= 1:
        raise AgentMapError(f"curve lies between -1 (hollow) and 1 (bulging), not {curve}")
    if ridge is None:
        run = _run(45.0 if pitch is None else pitch)
        if not run:
            raise AgentMapError("the pitch of a pyramid must be below 90 degrees")
        ridge = eaves + _nearest(plan, c) / run
    t = np.linspace(0, 1, segments + 1) if curve else np.array([0.0, 1.0])
    b = np.sqrt(1 - (1 - t) ** 2) if curve > 0 else 1 - np.sqrt(1 - t * t)
    z = eaves + (ridge - eaves) * ((1 - abs(curve)) * t + abs(curve) * b)
    faces = _loft(plan, c, list(zip(1 - t, z, strict=True)))
    return _assemble(plan, faces, eaves, materials, closed=closed)


def tent_roof(footprint, *, curve=-0.5, **options) -> Roof:
    """A pyramid with hanging, hollow slopes, as cloth or a witch's hat has."""
    return pyramid_roof(footprint, curve=curve, **options)


def _nearest(plan, c) -> float:
    ring = plan.rings[0]
    d = np.roll(ring, -1, 0) - ring
    rel = c - ring
    return float(((d[:, 0] * rel[:, 1] - d[:, 1] * rel[:, 0]) / np.linalg.norm(d, axis=1)).min())


DOMES = ("round", "pointed", "onion", "saucer")


def dome_profile(shape="round", radius=1.0, height=None, segments=16) -> np.ndarray:
    """(radius, height) points of a dome from its springing to its tip.

    round: half a ball or half an ellipsoid; pointed: two arcs meeting in a tip; saucer: a shallow cap;
    onion: swelling beyond the springing, then drawn into a tip."""
    r = radius
    if shape == "round":
        h = r if height is None else height
        t = np.linspace(0, math.pi / 2, segments + 1)
        p = np.column_stack([r * np.cos(t), h * np.sin(t)])
    elif shape == "saucer":
        h = 0.35 * r if height is None else height
        if h >= r:
            raise AgentMapError(
                f"a saucer dome of radius {r:.2f} is lower than its radius; use round or pointed"
            )
        big = (r * r + h * h) / (2 * h)
        t = np.linspace(math.asin(r / big), 0, segments + 1)
        p = np.column_stack([big * np.sin(t), big * np.cos(t) - (big - h)])
    elif shape == "pointed":
        h = 1.35 * r if height is None else height
        if h <= r:
            raise AgentMapError(
                f"a pointed dome of radius {r:.2f} is higher than its radius; use round or saucer"
            )
        big = (r * r + h * h) / (2 * r)
        t = np.linspace(0, math.atan2(h, big - r), segments + 1)
        p = np.column_stack([r - big + big * np.cos(t), big * np.sin(t)])
    elif shape == "onion":
        h = 1.9 * r if height is None else height
        n = max(4, segments // 2)
        t = np.linspace(0, 1, n + 1)[:, None]

        def bezier(a, b, c, d):
            return (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t**2 * c + t**3 * d

        q = [np.array(k) * (r, h) for k in ((1, 0), (1.18, 0.08), (1.3, 0.2), (1.24, 0.34))]
        s = [np.array(k) * (r, h) for k in ((1.24, 0.34), (1.14, 0.61), (0.16, 0.68), (0, 1))]
        p = np.vstack([bezier(*q), bezier(*s)[1:]])
    else:
        raise AgentMapError(f"unknown dome {shape!r}; available: {', '.join(DOMES)}")
    if h <= 0 or r <= 0:
        raise AgentMapError("a dome needs a positive radius and height")
    p[-1, 0] = 0.0
    return p


def dome(
    radius, height=None, shape="round", *, drum=0.0, ribs=0, finial=0.0, sides=48, material="roof",
    drum_material="wall", rib_material=None,
) -> Geo:  # fmt: skip
    """A dome standing on z = 0 around the z axis, on a cylindrical `drum` of that height. `ribs` raised along
    the shell; `finial` metres of spike with balls on top."""
    p = dome_profile(shape, radius, height, 20) + (0, drum)
    out = [lathe(p, material, sides)]
    if drum:
        out.append(lathe([(radius, 0), (radius, drum)], drum_material, sides))
        out.append(lathe([(radius, drum - 0.08 * radius), (radius * 1.05, drum - 0.05 * radius),
                          (radius * 1.05, drum), (radius, drum)], drum_material, sides))  # fmt: skip
    if ribs:
        out += _ribs(p, ribs, radius, rib_material or material)
    if finial:
        out.append(_finial(finial, "metal").move(z=float(p[-1, 1])))
    return Geo.join(out)


def _ribs(p, count, radius, material):
    w = max(0.03, 0.025 * radius)
    keep = p[:, 0] > 1.5 * w
    q = np.vstack([p[keep], p[~keep][:1]])
    geos = []
    for i in range(count):
        a = 2 * math.pi * i / count
        path = np.column_stack([q[:, 0] * math.cos(a), q[:, 0] * math.sin(a), q[:, 1]])
        geos.append(tube(path, w, material, 6))
    return geos


def _finial(h, material) -> Geo:
    ball = [(0.02, 0.0)]
    for z, r in ((0.18, 0.1), (0.42, 0.075), (0.62, 0.05)):
        a = np.linspace(-1.3, 1.3, 7)
        ball += [(r * math.cos(k), z + r * math.sin(k)) for k in a]
    pts = np.array([*ball, (0.012, 0.75), (0.0, 1.0)]) * h
    return lathe(pts, material, 12)


def dome_roof(
    footprint, *, holes=(), eaves=0.0, ridge=None, shape="round", radius=None, drum=0.0, ribs=0, finial=0.0,
    centre=None, segments=16, parapet=0.0, tidy=0.005, closed=False, materials=None,
) -> Roof:  # fmt: skip
    """A dome. Over a round or many-sided footprint the shell rises from the outline itself. Over any other
    footprint, or when `radius` is given, a round dome stands on a flat roof. `ridge` is the height of the tip."""
    plan = _plan(footprint, holes, tidy)
    poly = plan.polygon
    roundness = 4 * math.pi * poly.area / poly.length**2
    _above(ridge, eaves + drum, "the tip")
    table = {**MATERIALS, **(materials or {})}
    if radius is None and roundness > 0.9 and len(plan.rings) == 1:
        if drum:
            raise AgentMapError("over a round footprint the wall below is the drum; raise eaves instead")
        c = _centre(plan, centre)
        r = math.sqrt(poly.area / math.pi)
        p = dome_profile(shape, r, None if ridge is None else ridge - eaves, segments)
        faces = _loft(plan, c, [(x / r, eaves + z) for x, z in p])
        extra = [g.move(*c, eaves) for g in _ribs(p, ribs, r, table["slope"])] if ribs else []
        if finial:
            extra.append(_finial(finial, "metal").move(*c, eaves + float(p[-1, 1])))
        return _assemble(plan, faces, eaves, materials, extra=extra, closed=closed)
    roof = flat_roof(
        footprint, holes=holes, eaves=eaves, parapet=parapet, tidy=tidy, closed=closed, materials=materials
    )
    from shapely import Point, maximum_inscribed_circle

    ring = maximum_inscribed_circle(poly)
    if centre is None:
        c, most = np.array(ring.coords[0]), ring.length
        c = (
            c
            if radius is None or radius > poly.exterior.distance(poly.centroid)
            else np.array(poly.centroid.coords[0])
        )
        if not poly.contains(Point(c)):
            c = np.array(ring.coords[0])
    else:
        c = np.asarray(centre, float)[:2] - plan.shift
    most = poly.boundary.distance(Point(c)) if poly.contains(Point(c)) else 0.0
    r = 0.8 * most if radius is None else radius
    if r > most + 1e-6 or r <= 0:
        raise AgentMapError(
            f"around that centre a dome can have a radius of at most {most:.2f} m, not {r:.2f}"
        )
    h = None if ridge is None else ridge - eaves - drum
    g = dome(
        r, h, shape, drum=drum, ribs=ribs, finial=finial, material=table["slope"], drum_material=table["wall"]
    )
    roof.parts = Geo.join([Geo(roof.parts), g.move(*(c + plan.shift), eaves)]).parts
    return roof


KINDS = {
    "flat": flat_roof,
    "hip": hip_roof,
    "gable": gable_roof,
    "half_hip": half_hip_roof,
    "mansard": mansard_roof,
    "shed": shed_roof,
    "sawtooth": sawtooth_roof,
    "vault": vault_roof,
    "pyramid": pyramid_roof,
    "cone": pyramid_roof,
    "tent": tent_roof,
    "dome": dome_roof,
}


def roof(footprint, kind: str = "hip", *, holes=(), **options) -> Roof:
    """A roof over a footprint of (x, y) corners in metres, with courtyards as `holes`.

    kind: flat, hip, gable, half_hip, mansard, shed, sawtooth, vault, pyramid, cone, tent, dome.
    Shared options: `eaves` and `ridge` (absolute heights), `pitch` (degrees) instead of `ridge`, `materials`
    (role to name, see MATERIALS), `closed` (add the underside), `tidy` (corners off a straight line by less
    than this are dropped). hip, gable and mansard take `edges`: what differs per footprint edge, for example
    {2: "wall", 3: 60}. The function of each kind (`mansard_roof`, ...) documents the rest.
    """
    make = KINDS.get(kind)
    if make is None:
        raise AgentMapError(f"unknown roof {kind!r}; available: {', '.join(KINDS)}")
    known = [k for k in inspect.signature(make).parameters if k not in ("footprint", "options")]
    if kind == "tent":
        known += [k for k in inspect.signature(pyramid_roof).parameters if k not in ("footprint", *known)]
    bad = [k for k in options if k not in known]
    if bad:
        raise AgentMapError(f"a {kind} roof has no option {', '.join(bad)}; it takes: {', '.join(known)}")
    for k in ("eaves", "ridge", "pitch", "break_z", "top"):
        if options.get(k) is not None and not math.isfinite(options[k]):
            raise AgentMapError(f"{k} must be a finite number")
    return make(footprint, holes=holes, **options)


# ---------------------------------------------------------------- what stands on a roof


def _upright(a, b, z=0.0) -> np.ndarray:
    """Matrix for something drawn as (right, up, out) on the vertical plane through a and b. The outside is to
    the right of the way from a to b, as on a counter-clockwise footprint."""
    a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
    d = (b - a) / np.linalg.norm(b - a)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2] = [d[0], d[1], 0], [0, 0, 1], [d[1], -d[0], 0]
    m[:3, 3] = [a[0], a[1], z]
    return m


def _swept(path, profile, material, closed=False) -> Geo:
    """A closed profile (right of the way, up) run along a flat path, with end caps."""
    prof = ccw(profile)
    out = [sweep(path, np.vstack([prof, prof[:1]]), material, closed, caps=False)]
    if not closed:
        p = np.asarray(path, float)
        m = mitres(p, False)
        flat = face(prof, material).parts[material]
        for i, turn in ((0, False), (-1, True)):
            v = np.column_stack([p[i] + m[i] * prof[:, :1], prof[:, 1]])
            g = Geo.of(material, v, flat.f, flat.uv)
            out.append(g.flipped() if turn else g)
    return Geo.join(out)


DORMERS = ("pediment", "segmental", "round", "flat", "shed", "eyebrow")


def dormer(
    width=1.3, height=1.9, kind="pediment", *, depth=None, pitch=75.0, front=None, rise=None, jamb=0.16,
    sill=0.12, bars=2, material="stone", roof="zinc", cheeks=None, frame="window_frame", glass="glass",
) -> Geo:  # fmt: skip
    """A dormer window drawn as (right, up, out), its sill in the middle at the origin, on the slope.

    `width` and `height` are the outer size of the front below its head. kind: pediment (triangle), segmental
    (`rise` high arc), round (half circle), flat, shed (roof climbing backwards), eyebrow (a wave in the roof
    without cheeks). `front` is how far the face stands before the slope at the sill; by default just enough to
    keep the glass clear of it. The body runs `depth`
    metres back; when None it follows from `pitch`, the slope it sits on. `Roof.depth` measures it exactly,
    and `add_dormer` does all of that by itself.
    """
    if kind not in DORMERS:
        raise AgentMapError(f"unknown dormer {kind!r}; available: {', '.join(DORMERS)}")
    if width < 0.4 or height < 0.4:
        raise AgentMapError("a dormer front is at least 0.4 m wide and high")
    if not 5 <= pitch <= 90:
        raise AgentMapError(f"dormers stand on slopes of 5 to 90 degrees, not {pitch}")
    a, tan = width / 2, math.tan(math.radians(min(pitch, 89)))
    cheeks = cheeks or roof
    usual = {"pediment": 0.24 * width, "segmental": 0.17 * width, "round": a, "flat": 0.0, "shed": 0.0}
    up = usual.get(kind, height) if rise is None else rise
    if kind == "eyebrow":
        return _eyebrow(
            width, height, depth or height / tan + 0.1, front or 0.16, tan, material, roof, frame, glass, bars
        )
    if kind == "pediment":
        head = np.array([[a, height], [0, height + up], [-a, height]])
    elif up:
        kind_ = "round" if up >= a else "segmental"
        head = opening(width, height + up, kind_, None if kind_ == "round" else up)[2:]
        head = head[np.argsort(-head[:, 0], kind="stable")]
        head = head[head[:, 1] >= height - 1e-9]
    else:
        head = np.array([[a, height], [-a, height]])
    depth = (height + up) / tan + 0.05 if depth is None else depth
    # The glass has to clear the slope behind it, so the front stands out as far as the sill asks for.
    front = max(0.04, 0.17 - sill / tan) if front is None else front
    foot = min(front * tan + 0.04, 0.3)
    jamb = min(jamb, width * 0.22)
    body = np.vstack([[-a, -foot], [a, -foot], head])
    # The opening follows an arched head; under a pediment it stays straight.
    wide = width - 2 * jamb
    if kind in ("segmental", "round"):
        tall = height + up - jamb - sill
        hole = opening(wide, tall, kind_, None if kind_ == "round" else up * wide / width, y=sill)
    else:
        hole = opening(wide, height - sill - 0.1, "segmental", 0.05 * wide, y=sill)
    out = [face(body, material, [hole], front)]
    out.append(ribbon(ccw(hole), front - 0.12, front, material, inward=True))
    out.append(_casement(hole, sill, front - 0.12, frame, glass, bars))
    # Raised surround, sill and cornice give the front its shadows.
    turn = np.roll(ccw(hole), -1, 0)  # starts at the sill's right end and runs over the head to its left end
    out.append(_swept(turn, [(-0.001, front - 0.01), (0.07, front - 0.01), (0.07, front + 0.03), (-0.001, front + 0.03)], material))  # fmt: skip
    ledge = [
        (front - 0.02, sill - 0.09),
        (front + 0.09, sill - 0.09),
        (front + 0.09, sill - 0.02),
        (front - 0.02, sill),
    ]
    out.append(_beam(ledge, -wide / 2 - 0.09, wide / 2 + 0.09, material))
    lip = 0.07
    crown = [(0.0, front - 0.02), (0.0, front + 0.05), (0.035, front + lip), (0.075, front + lip + 0.03), (0.075, front - 0.02)]  # fmt: skip
    if kind == "shed":
        fall = min(math.tan(math.radians(12)), tan * 0.6)
        depth = height / (tan - fall) + 0.05 if tan > fall else depth
        t = 0.05
        side = [(front + 0.12, height - 0.12 * fall), (-depth, height + depth * fall)]
        side = np.array([side[0], (side[0][0], side[0][1] + t), (side[1][0], side[1][1] + t), side[1]])
        out.append(_beam(side, -a - 0.08, a + 0.08, roof, slope=True))
        flank = [(front, -foot), (front, height), (-depth, height + depth * fall)]
    else:
        # The covering: a thin sheet over the head, overhanging the front a little.
        run = np.vstack([head[:1] + (0.09, 0), head[1:-1], head[-1:] - (0.09, 0)])
        if kind == "pediment":
            tilt = up / a
            run[0, 1] -= 0.09 * tilt
            run[-1, 1] -= 0.09 * tilt
            out.append(_beam([(front - 0.02, height - 0.1), (front + 0.05, height - 0.1), (front + 0.08, height - 0.03), (front + 0.08, height), (front - 0.02, height)], -a - 0.05, a + 0.05, material))  # fmt: skip
        out.append(_swept(run, crown, material))
        m = mitres(run, False)
        lower, upper = run + m * 0.074, run + m * 0.11
        sheet = extrude(np.vstack([lower[::-1], upper]), -depth, front + lip + 0.06, roof)
        for part in sheet.parts.values():
            part.uv = part.uv[:, ::-1] * (-1, 1)
        out.append(sheet)
        # Close the wedge between body and sheet at the back, so nothing shows from behind.
        out.append(
            extrude(np.vstack([head, lower[::-1]]), -depth, front - 0.02, cheeks, bottom=False, top=False)
        )
        flank = [(front, -foot), (front, height), (-depth, height)]
    heel = min(foot / tan - 0.03, front)
    flank.append((heel, -foot))
    if front - heel > 0.01:
        floor = np.array([[-a, -foot, heel], [a, -foot, heel], [a, -foot, front], [-a, -foot, front]])
        out.append(Geo.of(material, floor, [(0, 1, 2), (0, 2, 3)]))
    for x, flip in ((-a, False), (a, True)):
        v = np.array([[x, q[1], q[0]] for q in flank])
        f = [(1, 2, 3), (1, 3, 0)] if not flip else [(1, 3, 2), (1, 0, 3)]
        out.append(Geo.of(cheeks, v, f, [(-q[0], q[1]) for q in flank]))
    return Geo.join(out)


def _beam(section, x0, x1, material, slope=False) -> Geo:
    """A bar along x with a section given as (out, up) points."""
    s = ccw(section)
    # Extrude along z, then turn: section x becomes out, y stays up, length becomes right.
    g = extrude(s, 0, x1 - x0, material)
    m = np.array([[0, 0, -1.0, x1], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1]])
    g = g.transform(m)
    if slope:
        for part in g.parts.values():
            part.uv = part.uv[:, ::-1] * (-1, 1)
    return g


def _casement(hole, sill, z, frame, glass, bars) -> Geo:
    """Two leaves with glazing bars behind an opening."""
    lo, hi = hole.min(0), hole.max(0)
    from shapely import Polygon
    from shapely import box as area_box

    shape = Polygon(hole)
    inner = shape.buffer(-0.055, join_style="mitre")
    mid = (lo[0] + hi[0]) / 2
    panes = inner.difference(area_box(mid - 0.045, lo[1] - 1, mid + 0.045, hi[1] + 1))
    for k in range(1, bars + 1):
        y = lo[1] + (hi[1] - lo[1]) * k / (bars + 1)
        panes = panes.difference(area_box(lo[0] - 1, y - 0.014, hi[0] + 1, y + 0.014))
    holes = [np.array(p.exterior.coords)[:-1] for p in _polys(panes) if p.area > 0.002]
    return Geo.join([
        face(hole, frame, holes, z),
        *[ribbon(ccw(h), z - 0.03, z, frame, inward=True) for h in holes],
        face(hole, glass, (), z - 0.03),
    ])  # fmt: skip


def _eyebrow(width, height, depth, front, tan, material, roof, frame, glass, bars) -> Geo:
    a = width / 2
    x = np.linspace(a, -a, 41)
    y = height * (0.5 + 0.5 * np.cos(math.pi * x / a)) ** 0.85
    foot = min(front * tan + 0.04, 0.3)
    front = max(front, 0.05)
    wave = np.column_stack([x, y])
    body = np.vstack([[-a, -foot], [a, -foot], wave])
    # The window is a segment under the wave.
    keep = y > 0.42 * height
    top = wave[keep] * (0.8, 1) - (0, 0.17 * height)
    base = 0.12 * height
    hole = np.vstack([[top[-1, 0], base], [top[0, 0], base], top])
    out = [face(body, material, [hole], front), ribbon(ccw(hole), front - 0.1, front, material, inward=True)]
    out.append(_casement(hole, base, front - 0.1, frame, glass, 0))
    # The sheet follows the wave and sinks into the slope behind it. It reaches a little down past the front.
    m = mitres(wave, False)
    lower, upper = wave.copy(), wave + m * 0.05
    sheet = extrude(np.vstack([lower[::-1], upper]), -depth, front + 0.1, roof)
    for part in sheet.parts.values():
        part.uv = part.uv[:, ::-1] * (-1, 1)
    out.append(sheet)
    return Geo.join(out)


def add_dormer(
    roof: Roof, edge: int, along: float, z: float, width=1.3, height=1.9, kind="pediment", **options
) -> Geo:
    """A dormer on the slope above `edge`, `along` metres from its left end, with its sill at height `z`.
    Its body runs back exactly until the roof covers it. Other options as in `dormer`."""
    m = roof.frame(edge, along, z)
    tilt = roof.frame(edge, along, z, tilt=True)
    pitch = math.degrees(math.asin(min(1.0, float(tilt[2, 1]))))
    a = width / 2
    room = [s for s in roof.span(edge, z) if s[0] - 1e-6 <= along - a and along + a <= s[1] + 1e-6]
    if not room:
        free = ", ".join(f"{s[0]:.2f} to {s[1]:.2f}" for s in roof.span(edge, z))
        raise AgentMapError(
            f"a dormer {width} m wide does not fit at {along:.2f} on edge {edge}; the slope is {free}"
        )
    if "depth" not in options and kind != "shed":
        rise = options.get("rise")
        usual = {"pediment": 0.24 * width, "segmental": 0.17 * width, "round": a}.get(kind, 0.0)
        head = height + (usual if rise is None else rise) + 0.12
        options["depth"] = max(roof.depth(edge, along + s * a * 0.98, z, z + head) for s in (-1, 0, 1)) + 0.05
    return dormer(width, height, kind, pitch=max(5.0, pitch), **options).transform(m)


def chimney(
    length=2.4, thickness=0.45, height=2.0, *, pots=None, rows=1, sink=0.6, pot_height=0.45, seed=1,
    material="chimney", coping="coping", pot="terracotta",
) -> Geo:  # fmt: skip
    """A masonry stack along x, centred on the origin, `height` above z = 0 and going down `sink` into the roof.

    Paris: a thin wall across the whole building with a row of terracotta pots, one per flue. `pots` is the
    number per row; None sets one about every 0.38 m. The pots differ a little in size, by `seed`."""
    if min(length, thickness, height) <= 0:
        raise AgentMapError("a chimney needs a positive length, thickness and height")
    band = min(0.14, height / 6)
    out = [box((length, thickness, height + sink - band), material, (0, 0, -sink), skip="-z")]
    # A course below the cap, then the cap with a weathered top.
    for z, h, w in ((height - 3.2 * band, 0.4 * band, 0.03), (height - band, 0.6 * band, 0.05)):
        out.append(box((length + 2 * w, thickness + 2 * w, h), coping, (0, 0, z)))
    x, y, z = length / 2 + 0.05, thickness / 2 + 0.05, height - 0.4 * band
    k = min(0.05, y / 3)
    v = [(-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)]
    v += [(-x + k, -y + k, height), (x - k, -y + k, height), (x - k, y - k, height), (-x + k, y - k, height)]
    f = [
        (0, 1, 5),
        (0, 5, 4),
        (1, 2, 6),
        (1, 6, 5),
        (2, 3, 7),
        (2, 7, 6),
        (3, 0, 4),
        (3, 4, 7),
        (4, 5, 6),
        (4, 6, 7),
    ]
    out.append(Geo.of(coping, v, f))
    n = max(1, int((length - 0.12) / 0.38)) if pots is None else pots
    if n:
        r = min(0.13, (length - 0.06) / n / 2 - 0.02, (thickness / rows) / 2 - 0.02)
        if r < 0.04:
            raise AgentMapError(f"{n} pots in {rows} rows do not fit on {length} x {thickness} m")
        rng = np.random.default_rng(seed)
        kinds = [_pot(r, pot_height * s, t, pot) for s, t in ((1.0, 0.78), (0.8, 0.88), (1.25, 0.72))]
        for j in range(rows):
            for i in range(n):
                g = kinds[int(rng.choice(3, p=[0.6, 0.25, 0.15]))]
                at_ = (
                    ((i + 0.5) / n - 0.5) * (length - 0.06),
                    ((j + 0.5) / rows - 0.5) * thickness,
                    height - 0.01,
                )
                out.append(g.move(*at_))
    return Geo.join(out)


def _pot(r, h, taper, material) -> Geo:
    t = r * taper
    outer = [(r, 0), (r, 0.12 * h), (0.93 * r, 0.16 * h), (t, 0.86 * h), (1.12 * t, 0.89 * h), (1.12 * t, h)]
    return lathe([*outer, (0.82 * t, h), (0.78 * t, 0.55 * h), (0, 0.55 * h)], material, 12)


def seams(
    roof: Roof, spacing=0.6, height=0.035, width=0.02, *, roles=("slope", "lower", "flat"), edges=None,
    material="zinc_seam", margin=0.03,
) -> Geo:  # fmt: skip
    """The standing seams or batten rolls of a metal roof as real, thin geometry, straight up every slope.

    Paris zinc: sheets of 0.65 m give a seam about every 0.6 m; rolls over battens are nearer 0.045 x 0.05."""
    if spacing <= 2 * width:
        raise AgentMapError("the seams would touch; use a wider spacing")
    vs, uvs = [], []
    ways = {}
    for f in roof.faces:
        if f.role not in roles or (edges is not None and f.edge not in edges):
            continue
        uv = np.vstack(f.uv)
        # Pieces of one curved slope share their lines, so the seams run through.
        phase = ways.setdefault((f.edge, f.role == "flat"), 0.0)
        first = math.ceil((uv[:, 0].min() + 1e-6 - phase) / spacing)
        for u in np.arange(first, math.ceil((uv[:, 0].max() - 1e-6 - phase) / spacing)) * spacing + phase:
            cuts = []
            for r in f.uv:
                a, b = r, np.roll(r, -1, 0)
                k = (a[:, 0] > u) != (b[:, 0] > u)
                a, b = a[k], b[k]
                cuts += (a[:, 1] + (u - a[:, 0]) / (b[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])).tolist()
            cuts.sort()
            for v0, v1 in zip(cuts[::2], cuts[1::2], strict=False):
                gap = 0.0 if v1 - v0 < 0.6 and f.stage and f.role == "lower" else margin
                if v1 - v0 < 2 * gap + 0.02:
                    continue
                w = width / 2
                q = [
                    (u + x, v, z)
                    for v in (v0 + gap, v1 - gap)
                    for x, z in ((-w, 0), (w, 0), (w, height), (-w, height))
                ]
                q = np.array(q)
                vs.append(f.o + q[:, :1] * f.ux + q[:, 1:2] * f.vx + q[:, 2:] * f.normal)
                uvs.append(np.column_stack([q[:, 0] + q[:, 2], q[:, 1]]))
    if not vs:
        return Geo()
    quads = np.array([(1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0), (0, 1, 2, 3), (5, 4, 7, 6)])
    f = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    base = np.arange(len(vs))[:, None, None] * 8
    return Geo.of(material, np.concatenate(vs), (base + f).reshape(-1, 3), np.concatenate(uvs))


def ridge_caps(
    roof: Roof, kinds=("ridge", "hip"), width=0.28, *, round_=False, lift=0.02, material="ridge", least=8.0
):
    """Caps over the arrises: folded sheet following both slopes, or half-round tiles (`round_`).
    Arrises flatter than `least` degrees are left alone."""
    out = []
    for ln in roof.lines:
        long = ln.b - ln.a
        size = np.linalg.norm(long)
        if ln.kind not in kinds or ln.angle < least or size < 0.05:
            continue
        d = long / size
        n1, n2 = ln.normals
        s1, s2 = np.cross(n1, d), np.cross(n2, d)
        s1 = s1 if s1 @ n2 < 0 else -s1  # down each slope, away from the arris
        s2 = s2 if s2 @ n1 < 0 else -s2
        up = (n1 + n2) / np.linalg.norm(n1 + n2)
        if round_:
            r = width / 2
            side = np.cross(up, d)
            t = np.linspace(-0.15, math.pi + 0.15, 9)
            ring = [side * (r * math.cos(k)) + up * (r * math.sin(k) - 0.35 * r) for k in t]
        else:
            ring = [s1 * width / 2 - n1 * 0.01, s1 * width / 2 + n1 * lift, up * lift * 1.6, s2 * width / 2 + n2 * lift, s2 * width / 2 - n2 * 0.01]  # fmt: skip
        ring = np.array(ring)
        turn = sum(np.cross(ring[i] - ring[0], ring[i + 1] - ring[0]) @ d for i in range(1, len(ring) - 1))
        ring = ring if turn > 0 else ring[::-1]
        k = len(ring)
        v = np.vstack([ln.a + ring, ln.b + ring])
        f = [t for i in range(k) for t in ((i, (i + 1) % k, k + (i + 1) % k), (i, k + (i + 1) % k, k + i))]
        f += [(0, i + 1, i) for i in range(1, k - 1)] + [(k, k + i, k + i + 1) for i in range(1, k - 1)]
        across = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))])
        uv = np.vstack([np.column_stack([np.zeros(k), across]), np.column_stack([np.full(k, size), across])])
        out.append(Geo.of(material, v, f, uv))
    return Geo.join(out)


def eaves_paths(roof: Roof, edges=None) -> list[tuple[np.ndarray, bool]]:
    """The eaves as flat paths with the building on their left, joined around corners: (points n x 3, closed).
    For gutters, railings, cornices. Edges that are vertical walls are left out unless named."""
    lines = []
    for ln in roof.lines:
        if ln.kind != "eaves":
            continue
        wall = abs(ln.normals[0][2]) < 1e-9
        side = {roof.alias.get(e, (e, 0))[0] for e in edges} if edges is not None else None
        if (side is None and not wall) or (side is not None and ln.edges[0] in side):
            lines.append((ln.a, ln.b))
    key = {}
    for a, b in lines:
        key[tuple(np.round(a * 1e4).astype(np.int64).tolist())] = (a, b)
    ends = {tuple(np.round(b * 1e4).astype(np.int64).tolist()) for _, b in lines}
    out = []
    starts = [k for k in key if k not in ends] + list(key)
    for k in starts:
        path = []
        while k in key:
            a, b = key.pop(k)
            path.append(a)
            k = tuple(np.round(b * 1e4).astype(np.int64).tolist())
            last = b
        if path:
            closed = len(path) > 2 and np.allclose(last, path[0], atol=1e-3)
            out.append((np.array(path if closed else [*path, last]), closed))
    return out


def gutter(path, z=None, *, closed=False, kind="half_round", size=0.12, material="zinc") -> Geo:
    """A gutter along an eaves path with the building on its left. kind: half_round, or box (Paris cornices)."""
    p = np.asarray(path, float)
    z = float(p[:, 2].min()) if z is None else z
    t = 0.006
    if kind == "half_round":
        r = size / 2
        a = np.linspace(math.pi, 2 * math.pi, 9)
        outer = np.column_stack([r + r * np.cos(a), r * np.sin(a)])
        inner = np.column_stack([r + (r - t) * np.cos(a[::-1]), (r - t) * np.sin(a[::-1])])
        prof = np.vstack([outer, [[size + 0.012, 0.0], [size + 0.012, 0.012], [size - t, 0.012]], inner])
    elif kind == "box":
        prof = np.array([(0, -size), (size, -size), (size, 0.02), (size - 0.025, 0.02), (size - 0.025, -size + 0.02), (t, -size + 0.02), (t, 0), (0, 0)])  # fmt: skip
    else:
        raise AgentMapError(f"unknown gutter {kind!r}; available: half_round, box")
    return _swept(p[:, :2], prof + (0, z), material, closed)


def downpipe(top, foot_z, *, out=0.12, away=(1.0, 0.0), radius=0.045, spacing=2.0, material="zinc") -> Geo:
    """A pipe from the gutter at `top` (x, y, z) down to `foot_z`, stepping back `out` metres to the wall.
    `away` points from the wall outwards."""
    x, y, z = map(float, top)
    a = np.asarray(away, float)
    a = a / np.linalg.norm(a)
    bx, by = x - a[0] * out, y - a[1] * out
    if z - foot_z < 0.6:
        raise AgentMapError("a downpipe needs at least 0.6 m of height")
    path = [(x, y, z), (x, y, z - 0.12), (bx, by, z - 0.12 - max(out, 0.05)), (bx, by, foot_z + 0.12), (bx + a[0] * 0.1, by + a[1] * 0.1, foot_z + 0.02)]  # fmt: skip
    geos = [tube(path, radius, material, 10)]
    for h in np.arange(z - 0.8, foot_z + 0.3, -spacing):
        geos.append(lathe([(radius, 0), (radius * 1.25, 0.004), (radius * 1.25, 0.04), (radius, 0.044)], material, 10, (bx, by, h)))  # fmt: skip
    return Geo.join(geos)


def skylight(
    width=0.78, height=1.18, *, curb=0.09, border=0.07, material="window_frame", glass="glass"
) -> Geo:
    """A roof window drawn as (right, up the slope, out), centred on the origin; place it with `tilt=True`."""
    if min(width, height) <= 2 * border:
        raise AgentMapError("the frame leaves no glass; use a thinner border")
    outer, inner = rect(width, height, 0, -height / 2), rect(width - 2 * border, height - 2 * border, 0, border - height / 2)  # fmt: skip
    return Geo.join([
        extrude(outer, -0.02, curb, material, [inner], bottom=False),
        face(inner, glass, (), curb - 0.025),
    ])  # fmt: skip


def railing(path, height=1.0, *, closed=False, spacing=1.2, rails=3, radius=0.018, material="iron") -> Geo:
    """A plain guard rail along a path of (x, y, z) points: posts and horizontal bars."""
    p = np.asarray(path, float)
    if len(p) < 2:
        raise AgentMapError("a railing needs a path of at least two points")
    q = np.vstack([p, p[:1]]) if closed else p
    out = [tube(q + (0, 0, height * (k + 1) / rails), radius if k == rails - 1 else radius * 0.7, material) for k in range(rails)]  # fmt: skip
    posts = [q[-1]] if not closed else []
    for a, b in zip(q[:-1], q[1:], strict=True):
        n = max(1, math.ceil(np.linalg.norm(b - a) / spacing))
        posts += [a + (b - a) * i / n for i in range(n)]
    out += [tube([s, s + (0, 0, height)], radius, material) for s in posts]
    return Geo.join(out)


def party_wall(roof: Roof, edge: int, *, above=0.35, thickness=0.3, material="wall", coping="coping") -> Geo:
    """The wall between neighbours carried `above` the roof along a "wall" edge, stepping over its outline."""
    side, _ = roof.alias.get(edge, (edge, 0))
    walls = [f for f in roof.faces if f.edge == side and f.role == "wall"]
    if not walls:
        have = sorted({f.edge for f in roof.faces if f.role == "wall" and f.edge >= 0})
        raise AgentMapError(f"edge {edge} is not a wall here; walls: {have}")
    out = []
    for f in walls:
        r = f.uv[0]
        low = r[:, 1].min()
        if np.ptp(r[:, 1]) < 1e-3:
            continue
        i = int(np.lexsort((r[:, 0], r[:, 1] > low + 1e-6))[0])
        r = np.roll(r, -i, 0)  # starts at the lower left corner; the way back is the skyline
        k = int(np.argmax(np.where(r[:, 1] < low + 1e-6, r[:, 0], -np.inf)))
        sky = r[k:][::-1]
        sky = np.vstack([[r[0]], sky]) if np.linalg.norm(sky[0] - r[0]) > 1e-6 else sky
        keep = np.concatenate([[True], np.diff(sky[:, 0]) > 1e-6])
        sky = sky[keep] + (0, above)
        if len(sky) < 2:
            continue
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = f.ux, f.vx, f.normal, f.o
        body = np.vstack([[sky[0, 0], low], [sky[-1, 0], low], sky[::-1]])
        # A hair proud of the gable, so the two never fight for the same pixels.
        out.append(extrude(body, -thickness, 0.004, material).transform(m))
        cap = np.vstack([sky, sky[::-1] + (0, 0.05)])
        out.append(extrude(cap, -thickness - 0.03, 0.034, coping).transform(m))
    return Geo.join(out)


# ---------------------------------------------------------------- Gulf roofs

MERLONS = ("stepped", "pointed", "round", "square")


def merlon(kind="stepped", width=0.6, height=0.6) -> np.ndarray:
    """Outline of one crenel tooth, standing on y = 0."""
    if kind == "stepped":
        x = width / 2 * np.array([1, 0.66, 0.33])
        y = height * np.array([0.38, 0.7, 1.0])
        right = [(width / 2, 0)]
        for i in range(3):
            right += [(x[i], y[i])] + ([(x[i + 1], y[i])] if i < 2 else [])
        r = np.array(right)
        return np.vstack([r, r[::-1] * (-1, 1)])
    if kind == "pointed":
        return opening(width, height, "keel", 0.72 * height)
    if kind == "round":
        return opening(width, max(height, width / 2), "round")
    if kind == "square":
        return rect(width, height)
    raise AgentMapError(f"unknown crenellation {kind!r}; available: {', '.join(MERLONS)}")


def crenellations(
    path, z, kind="stepped", *, width=0.6, gap=0.25, height=0.6, thickness=0.25, inset=0.0, closed=True,
    material="wall",
) -> Geo:  # fmt: skip
    """Teeth along a flat path with the building on its left (a counter-clockwise footprint), at height `z`.
    The gap is adjusted per side so that the teeth end evenly at the corners. `inset` moves them inwards."""
    if min(width, height, thickness) <= 0 or gap < 0:
        raise AgentMapError("teeth need a positive width, height and thickness, and a gap of at least 0")
    p = np.asarray(path, float)[:, :2]
    p = ccw(p) if closed else p
    tooth = extrude(merlon(kind, width, height), -thickness - inset, -inset, material, bottom=True)
    out = []
    ends = np.roll(p, -1, 0) if closed else p[1:]
    for a, b in zip(p if closed else p[:-1], ends, strict=True):
        long = float(np.linalg.norm(b - a))
        n = int((long - 2 * inset + gap) / (width + gap))
        if n < 1:
            continue
        m = _upright(a, b, z)
        step = (long - 2 * inset - width) / (n - 1) if n > 1 else 0
        for i in range(n):
            u = inset + width / 2 + i * step if n > 1 else long / 2
            out.append(tooth.move(x=u).transform(m))
    return Geo.join(out)


def spout(length=0.7, width=0.16, height=0.13, *, fall=8.0, back=0.35, kind="timber", material=None) -> Geo:
    """A rain spout (mirzam) drawn as (right, up, out): an open channel leaving the wall at the origin and
    falling `fall` degrees. kind: timber (thin boards, cut square) or gypsum (thick, with a rounded underside)."""
    if kind == "timber":
        t, material = 0.022, material or "timber"
        a, h = width / 2, height
        ring = [(-a, 0), (a, 0), (a, h), (a - t, h), (a - t, t), (-a + t, t), (-a + t, h), (-a, h)]
    elif kind == "gypsum":
        t, material = 0.045, material or "gypsum"
        a, h = width / 2, height
        s = np.linspace(math.pi, 2 * math.pi, 9)
        low = [(a * math.cos(k), 0.6 * h + 0.6 * h * math.sin(k)) for k in s]
        top = [((a - t) * math.cos(k), 0.6 * h + (0.6 * h - t) * math.sin(k)) for k in s[::-1]]
        ring = [(-a, h), *low, (a, h), (a - t, h), *top, (-a + t, h)]
    else:
        raise AgentMapError(f"unknown spout {kind!r}; available: timber, gypsum")
    g = extrude(ring, -back, length, material)
    if kind == "timber":  # a tapered lip, as carved from one board
        for part in g.parts.values():
            end = (part.v[:, 2] > length - 1e-6) & (part.v[:, 1] > h * 0.6)
            part.v[end, 2] -= 0.1
    a = math.radians(fall)
    m = np.eye(4)
    m[1:3, 1:3] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    return g.transform(m)


def spouts(path, z, spacing=2.5, *, closed=True, edges=None, **options) -> Geo:
    """Rain spouts along the sides of a footprint at height `z`, about every `spacing` metres. `edges` limits
    them to some sides of the path. Other options as in `spout`."""
    if spacing <= 0:
        raise AgentMapError("the spacing must be positive")
    p = np.asarray(path, float)[:, :2]
    sides = list(zip(p, np.roll(p, -1, 0), strict=True))[: None if closed else -1]
    flip = closed and area(p) < 0
    g, out = spout(**options), []
    for i, (a, b) in enumerate(sides):
        if edges is not None and i not in edges:
            continue
        a, b = (b, a) if flip else (a, b)
        long = float(np.linalg.norm(b - a))
        n = max(1, round(long / spacing)) if long > 0.8 else 0
        m = _upright(a, b, z) if n else None
        out += [g.move(x=long * (k + 0.5) / n).transform(m) for k in range(n)]
    return Geo.join(out)


def _pierced(a, b, z0, z1, holes, niches, wall, material, inner_a, inner_b) -> Geo:
    """A wall standing on a to b with openings right through and shallow blind niches, both given in (u, v)."""
    m = _upright(a, b)
    long = float(np.linalg.norm(b - a))
    deep = 0.07
    sheet = [np.array([[0, z0], [long, z0], [long, z1], [0, z1]])]
    out = [face(sheet[0], material, [*holes, *niches])]
    out += [ribbon(ccw(h), -wall, 0, material, inward=True) for h in holes]
    out += [ribbon(ccw(h), -deep, 0, material, inward=True) for h in niches]
    out += [face(h, material, (), -deep) for h in niches]
    d = m[:2, 0]
    u0, u1 = float((inner_a - a) @ d), float((inner_b - a) @ d)
    out.append(face([[u0, z0], [u1, z0], [u1, z1], [u0, z1]], material, holes, -wall, down=True))
    return Geo.join(out).transform(m)


def wind_tower(
    size=(3.5, 3.5), height=9.0, *, shape="square", open_height=4.2, openings=3, wall=0.28, crown=0.7, arch="round",
    panels=True, vanes=True, poles=2, pole_out=0.6, merlons=None, material="plaster", timber="timber",
) -> Geo:  # fmt: skip
    """A Gulf wind tower (barjeel) standing on z = 0, its centre at the origin, sides along x and y.

    A shaft open to all four sides over its upper `open_height` metres, `openings` tall arches per side, blind
    arched `panels` below them, X-shaped `vanes` inside that catch the wind from any side, `poles` rows of
    timber ends left standing out for scaffolding, and a banded crown of `crown` metres, plain or with
    `merlons` (see `merlon`). shape "round": a cylinder of diameter size[0] with `openings` slots all round,
    after the one of Majlis al Midfa in Sharjah.

    Defaults follow the towers of old Dubai: about 3.5 m square, two or three vents a side, 12 m above the
    ground and never beyond 15. Pole length, wall and pier sizes are typical guesses, not surveyed.
    """
    sx, sy = (size, size) if np.isscalar(size) else size
    if shape not in ("square", "round"):
        raise AgentMapError(f"unknown tower shape {shape!r}; available: square, round")
    if min(sx, sy) < 4 * wall or height < open_height + crown + 0.5 or open_height < 0.8:
        raise AgentMapError(
            f"a tower needs sides over {4 * wall:.2f} m and a height over open_height + crown + 0.5 "
            f"= {open_height + crown + 0.5:.2f} m"
        )
    if openings < 1 or (shape == "round" and openings < 3):
        raise AgentMapError("a tower needs at least one opening per side, or three around a round one")
    z1, top = height - crown, height
    sill = z1 - open_height
    if shape == "square":
        plan = rect(sx, sy, 0, -sy / 2)
        piers = [None] * 4
    else:
        # Each opening sits in a flat bay; two narrower facets make the pier between bays.
        share = np.array([0.46, 0.27, 0.27]) * 2 * math.pi / openings
        a = np.concatenate([[0], np.cumsum(np.tile(share, openings))])[:-1] - share[0] / 2 - math.pi / 2
        plan = np.column_stack([np.cos(a), np.sin(a)]) * sx / 2
        piers = [i % 3 != 0 for i in range(len(plan))]
    inside = plan + mitres(plan, True) * -wall
    n = len(plan)
    out, posts = [], []
    for i in range(n):
        a, b = plan[i], plan[(i + 1) % n]
        long = float(np.linalg.norm(b - a))
        holes, niches = [], []
        if not piers[i]:
            if shape == "square":
                corner, pier = max(wall + 0.08, 0.1 * long), 0.075 * long
                w = (long - 2 * corner - (openings - 1) * pier) / openings
                xs = [corner + w / 2 + k * (w + pier) for k in range(openings)]
                posts += [
                    (i, x) for x in [corner / 2, *[q + (w + pier) / 2 for q in xs[:-1]], long - corner / 2]
                ]
            else:
                w, xs = 0.84 * long, [long / 2]
            if w < 0.12:
                raise AgentMapError(
                    f"{openings} openings are too many for {long:.2f} m; each would be {w:.2f} m wide"
                )
            holes = [opening(w, open_height, arch, x=x, y=sill) for x in xs]
            below = min(0.45 * open_height, sill - 0.6)
            if panels and below > 2 * w * 0.6 and below > 0.5:
                niches = [opening(w, below, arch, x=x, y=sill - below - 0.22) for x in xs]
        elif i % 3 == 1:
            posts.append((i, long))
        out.append(_pierced(a, b, 0.0, z1, holes, niches, wall, material, inside[i], inside[(i + 1) % n]))
    # The crown: a slab over the shaft with swelling bands, the way plaster is laid over split palm trunks.
    out.append(extrude(plan, z1, top, material, bottom=False))
    out.append(face(inside, material, (), z1, down=True))
    for z, h, w in ((sill - 0.16, 0.12, 0.05), (z1 + 0.05, 0.12, 0.06), (top - 0.16, 0.16, 0.09)):
        t = np.linspace(-math.pi / 2, math.pi / 2, 7)
        band = np.column_stack([w * np.cos(t), z + h / 2 + h / 2 * np.sin(t)])
        out.append(_swept(plan, np.vstack([band, [[-0.02, z + h], [-0.02, z]]]), material, True))
    if merlons:
        k = 0.42 if shape == "square" else 0.3
        out.append(crenellations(plan if shape == "square" else _circle(sx / 2, openings), top - 0.01, merlons,
                                 width=k, gap=0.16, height=0.42, thickness=0.18, material=material))  # fmt: skip
    if vanes:
        t = 0.05
        low = max(0.0, sill - 2.0)
        if shape == "square":
            arms = [inside[k] for k in range(4)]
        else:
            r = float(np.linalg.norm(inside, axis=1).min())
            arms = [r * np.array([math.cos(k), math.sin(k)]) for k in np.radians([45, 135, 225, 315])]
        arms = [q * (1 - 0.01) for q in arms]
        ring = []
        for k, q in enumerate(arms):
            d = q / np.linalg.norm(q)
            e = arms[(k + 1) % 4] / np.linalg.norm(arms[(k + 1) % 4])
            side = np.array([-d[1], d[0]]) * t
            ring += [q - side, q + side]
            c = float(d @ e)
            ring.append((d + e) * t / math.sqrt(max(1 - c * c, 1e-6)))
        out.append(extrude(ring, low, z1, material, bottom=True, top=False))
    if poles:
        levels = np.linspace(sill - 0.3, z1 - 0.1, poles) if poles > 1 else [z1 - 0.1]
        for i, x in posts:
            m = _upright(plan[i], plan[(i + 1) % n])
            d, o, base = m[:3, 0], m[:3, 2], m[:3, 3]
            if shape == "round":
                q = base + d * x
                o = q / np.linalg.norm(q)
            for z in levels:
                q = base + d * x + (0, 0, z)
                out.append(tube([q - o * wall * 0.6, q + o * pole_out], 0.045, timber, 7))
    return Geo.join(out)


def _circle(r, openings):
    n = max(12, 2 * openings)
    a = 2 * math.pi * np.arange(n) / n
    return r * np.column_stack([np.cos(a), np.sin(a)])
