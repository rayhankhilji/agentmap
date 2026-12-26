"""A picture of the model from any camera, in seconds, without a graphics card.

Rays are cast through the true projection of every pixel, so panoramas and distorted lenses match exactly.
Shading is plain physics: sun with shadows, sky light with occlusion, one mirror bounce for glass and metal.
It is made for comparing with photos. For beauty shots use Blender or an engine.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from agentmap.core import AgentMapError

from .camera import Pose
from .geo import finish
from .glb import linear
from .scene import Model


@dataclass
class Light:
    """Sun direction (heading, height above the horizon in degrees), and linear strengths of sun and sky."""

    sun_heading: float = 200.0
    sun_height: float = 45.0
    sun: tuple[float, float, float] = (2.6, 2.4, 2.1)
    sky: tuple[float, float, float] = (0.55, 0.65, 0.85)
    ground: tuple[float, float, float] = (0.28, 0.26, 0.23)
    overcast: bool = False  # a clouded sky is three times brighter overhead than at the horizon
    mirrored: tuple[float, float, float] | None = None  # the sky that glass shows; None: the same as `sky`

    @property
    def direction(self) -> np.ndarray:
        h, p = math.radians(self.sun_heading), math.radians(self.sun_height)
        return np.array([math.sin(h) * math.cos(p), math.cos(h) * math.cos(p), math.sin(p)])


OVERCAST = Light(
    sun=(0, 0, 0), sky=(1.0, 1.0, 1.02), ground=(0.4, 0.38, 0.35), overcast=True, mirrored=(0.8, 1.05, 1.4)
)


@dataclass
class Picture:
    """What each pixel shows. `depth` is distance along the ray, infinite for sky; `part` indexes `names`."""

    color: np.ndarray  # h x w x 3, sRGB bytes
    depth: np.ndarray
    normal: np.ndarray
    part: np.ndarray  # -1 for sky
    material: np.ndarray  # -1 for sky
    names: list[str] = field(default_factory=list)
    materials: list[str] = field(default_factory=list)

    @property
    def mask(self) -> np.ndarray:
        return self.part >= 0


def srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def _smaller(image: np.ndarray) -> list[np.ndarray]:
    """The picture and halves of it, down to a few pixels, so that far walls do not flicker."""
    out = [image]
    while min(out[-1].shape[:2]) >= 8:
        a = out[-1]
        a = a[: a.shape[0] // 2 * 2, : a.shape[1] // 2 * 2]
        out.append((a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]) / 4)
    return out


class Scene:
    """A model prepared for ray casting. Build it once and render it from as many cameras as needed."""

    def __init__(self, model: Model):
        import embreex.rtcore_scene as rtcs
        from embreex.mesh_construction import TriangleMesh
        from PIL import Image

        self.names, self.material_names = [], sorted(model.materials)
        index = {k: i for i, k in enumerate(self.material_names)}
        cache: dict = {}
        pos, nor, uvs, faces, mats, parts, base = [], [], [], [], [], [], 0
        for node, m, _ in model.root.walk():
            if not node.geo:
                continue
            self.names.append(node.name)
            for k, part in node.geo.parts.items():
                key = (id(node.geo), k)
                if key not in cache:
                    cache[key] = finish(part)
                p, n, uv, f = cache[key]
                if not len(f):
                    continue
                r = np.linalg.inv(m[:3, :3]).T
                pos.append(p @ m[:3, :3].T + m[:3, 3])
                nor.append(n @ r.T)
                uvs.append(uv / np.asarray(model.materials[k].size))
                faces.append((f[:, ::-1] if np.linalg.det(m[:3, :3]) < 0 else f) + base)
                mats.append(np.full(len(f), index[k]))
                parts.append(np.full(len(f), len(self.names) - 1))
                base += len(p)
        self.v = np.concatenate(pos).astype(np.float32)
        self.n = np.concatenate(nor).astype(np.float32)
        self.uv = np.concatenate(uvs)
        self.f = np.concatenate(faces)
        self.mat, self.part = np.concatenate(mats), np.concatenate(parts)
        tri = self.v[self.f]
        g = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        self.gn = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-20)
        self._scene = rtcs.EmbreeScene()
        self._mesh = TriangleMesh(self._scene, tri)
        ms = [model.materials[k] for k in self.material_names]
        self.color = np.array([linear(m.color) for m in ms])
        self.reflect = np.array([m.reflect for m in ms])
        self.rough = np.array([m.roughness for m in ms])
        self.metal = np.array([m.metallic for m in ms])
        self.glow = np.array([linear(m.emission) for m in ms])
        self.unlit = np.array([m.unlit for m in ms])
        self.tex = []
        for m in ms:
            t = m.texture
            if t is not None and not isinstance(t, np.ndarray):
                t = np.asarray(Image.open(t).convert("RGB"))
            to_linear = np.array(linear(np.arange(256) / 255), np.float32)
            self.tex.append(None if t is None else _smaller(to_linear[t[..., :3]]))
        # Metres that one pixel of each texture covers, from the triangles, as files do not state it.
        self.texel = np.ones(len(ms))
        area = np.linalg.norm(g, axis=1)
        t = self.uv[self.f]
        e, h = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        spread = np.abs(e[:, 0] * h[:, 1] - e[:, 1] * h[:, 0])
        for i, tex in enumerate(self.tex):
            on = self.mat == i
            if tex and spread[on].sum() > 0:
                pixels = spread[on].sum() * tex[0].shape[0] * tex[0].shape[1]
                self.texel[i] = math.sqrt(area[on].sum() / pixels)
        # What each material gives back on average, for light that bounces.
        self.mean = np.array(
            [
                c if t is None else t[0].reshape(-1, 3).mean(0)
                for c, t in zip(self.color, self.tex, strict=True)
            ]
        )
        self._pixel = 0.0
        self.span = float(np.linalg.norm(self.v.max(0) - self.v.min(0)))

    def centre(self, name: str) -> np.ndarray:
        """The middle of the first part whose name is, or starts with, `name`."""
        for test in (str.__eq__, str.startswith):
            for i, n in enumerate(self.names):
                if test(n, name) and (self.part == i).any():
                    v = self.v[self.f[self.part == i]].reshape(-1, 3)
                    return (v.min(0) + v.max(0)) / 2
        raise AgentMapError(f"no part named {name!r}")

    def cast(self, origin: np.ndarray, direction: np.ndarray, far: float = 1e5) -> dict:
        d = direction.astype(np.float32)
        o = np.broadcast_to(origin, d.shape).astype(np.float32).copy()
        hit = self._scene.run(o, d, output=True, dists=np.full(len(d), far, np.float32))
        return {"tri": hit["primID"], "t": hit["tfar"], "u": hit["u"], "v": hit["v"]}

    def blocked(self, origin, direction, far) -> np.ndarray:
        d = direction.astype(np.float32)
        return (
            self._scene.run(
                origin.astype(np.float32), d, query="OCCLUDED", dists=np.full(len(d), far, np.float32)
            )
            != -1
        )

    def _normals(self, hit: dict, sel: np.ndarray, d: np.ndarray):
        t = hit["tri"][sel]
        b1, b2 = hit["u"][sel][:, None], hit["v"][sel][:, None]
        b0 = 1 - b1 - b2
        f = self.f[t]
        n = self.n[f[:, 0]] * b0 + self.n[f[:, 1]] * b1 + self.n[f[:, 2]] * b2
        g = self.gn[t]
        back = (g * d).sum(1) > 0
        g = np.where(back[:, None], -g, g)
        n = np.where(((n * g).sum(1) < 0)[:, None], -n, n)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        return n, g, t, f, (b0, b1, b2)

    def _surface(self, hit: dict, sel: np.ndarray, d: np.ndarray):
        n, g, t, f, (b0, b1, b2) = self._normals(hit, sel, d)
        mat = self.mat[t]
        c = self.color[mat].copy()
        uv = self.uv[f[:, 0]] * b0 + self.uv[f[:, 1]] * b1 + self.uv[f[:, 2]] * b2
        for i, tex in enumerate(self.tex):
            s = mat == i
            if tex is not None and s.any():
                wide = hit["t"][sel][s] * self._pixel / self.texel[i]
                level = np.clip(np.round(np.log2(np.maximum(wide, 1))), 0, len(tex) - 1).astype(int)
                k = np.flatnonzero(s)
                for q in np.unique(level):
                    here, (h, w) = k[level == q], tex[q].shape[:2]
                    c[here] = tex[q][(-uv[here, 1] * h).astype(int) % h, (uv[here, 0] * w).astype(int) % w]
        return n, g, mat, c, t

    def render(
        self,
        pose: Pose,
        light: Light | None = None,
        *,
        samples: int = 1,
        smooth: int = 0,
        sky_rays: int = 12,
        background: np.ndarray | None = None,
        mirror: bool = True,
        seed: int = 0,
        shape_only: bool = False,
    ) -> Picture:
        """Render from a camera. `background` is a picture of the same size shown where no part is hit, and is
        what glass reflects when absent from the model. `samples` shoots every pixel several times. `smooth`
        does so only where parts, materials or directions meet: thin railings then fade with distance as they do
        in a photo, at a fraction of the cost.
        `shape_only` leaves the colour black, for when depth, direction, part and material are all that is needed."""
        light = light or Light()
        if shape_only:
            return self._shape(pose)
        self._pixel = 1 / pose.focal  # width of a pixel at one metre, which picks the size of texture to read
        h, w = pose.height, pose.width
        rng = np.random.default_rng(seed)
        total = np.zeros((h * w, 3))
        first = None
        base = np.stack(np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5), -1).reshape(-1, 2)
        for s in range(samples):
            jitter = np.zeros(2) if s == 0 else (np.array([(s * 0.7549) % 1, (s * 0.5698) % 1]) - 0.5)
            d = pose.rays(base + jitter)
            col, hit, info, amb = self._shade(
                np.asarray(pose.position), d, light, sky_rays, rng, mirror, (h, w)
            )
            if background is not None:
                miss = hit["tri"] < 0
                col[miss] = np.array(linear(np.arange(256) / 255))[background.reshape(-1, 3)[miss]]
            total += np.clip(col, 0, 1.5)
            if first is None:
                first = (hit, info, amb)
        hit, info, amb = first
        ok = hit["tri"] >= 0
        part, mat = np.full(h * w, -1), np.full(h * w, -1)
        part[ok], mat[ok] = self.part[hit["tri"][ok]], self.mat[hit["tri"][ok]]
        depth = np.where(ok, hit["t"], np.inf)
        total /= samples
        if smooth:
            where = np.flatnonzero(self._edges(part, mat, depth, info, h, w))
            more = np.zeros((len(where), 3))
            for s in range(1, smooth + 1):
                jitter = np.array([(s * 0.7549) % 1, (s * 0.5698) % 1]) - 0.5
                d = pose.rays(base[where] + jitter)
                col, hit, *_ = self._shade(
                    np.asarray(pose.position), d, light, sky_rays, rng, mirror, None, amb[where]
                )
                if background is not None:
                    miss = hit["tri"] < 0
                    col[miss] = np.array(linear(np.arange(256) / 255))[background.reshape(-1, 3)[where[miss]]]
                more += np.clip(col, 0, 1.5)
            total[where] = (total[where] + more) / (smooth + 1)
        img = (srgb(total) * 255 + 0.5).astype(np.uint8).reshape(h, w, 3)
        return Picture(
            img,
            depth.reshape(h, w),
            info.reshape(h, w, 3),
            part.reshape(h, w),
            mat.reshape(h, w),
            self.names,
            self.material_names,
        )

    def _mirrored(self, d: np.ndarray, light: Light) -> np.ndarray:
        """What a window shows where the model has nothing: the sky, and up to 12 to 20 degrees the houses opposite."""
        if light.mirrored is None:
            return self._sky(d, light)
        t = np.clip((d[:, 2:] - 0.2) / 0.14, 0, 1)
        return np.array(light.ground) * 0.6 * (1 - t) + np.array(light.mirrored) * t

    def _shape(self, pose: Pose) -> Picture:
        h, w = pose.height, pose.width
        d = pose.rays(np.stack(np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5), -1).reshape(-1, 2))
        hit = self.cast(np.asarray(pose.position), d)
        ok = np.flatnonzero(hit["tri"] >= 0)
        t, depth, normal = hit["tri"][ok], np.full(h * w, np.inf), np.zeros((h * w, 3))
        part, mat = np.full(h * w, -1), np.full(h * w, -1)
        part[ok], mat[ok], depth[ok] = self.part[t], self.mat[t], hit["t"][ok]
        if len(ok):
            normal[ok] = self._normals(hit, ok, d[ok])[0]
        shape = (h, w)
        return Picture(np.zeros((h, w, 3), np.uint8), depth.reshape(shape), normal.reshape(h, w, 3), part.reshape(shape),
                       mat.reshape(shape), self.names, self.material_names)  # fmt: skip

    @staticmethod
    def _edges(part, mat, depth, normal, h, w) -> np.ndarray:
        """Pixels beside a change of part, material, depth or direction."""
        part, mat, depth = (x.reshape(h, w) for x in (part, mat, np.minimum(depth, 1e6)))
        normal, out = normal.reshape(h, w, 3), np.zeros((h, w), bool)
        for a, b in ((np.s_[:, 1:], np.s_[:, :-1]), (np.s_[1:], np.s_[:-1])):
            step = (part[a] != part[b]) | (mat[a] != mat[b]) | ((normal[a] * normal[b]).sum(-1) < 0.9)
            step |= np.abs(depth[a] - depth[b]) > 0.02 * np.minimum(depth[a], depth[b])
            out[a] |= step
            out[b] |= step
        return out.ravel()

    def _sky(self, d: np.ndarray, light: Light) -> np.ndarray:
        up = np.clip(d[:, 2:], -1, 1)
        sky, ground = np.array(light.sky), np.array(light.ground)
        if light.overcast:
            return np.where(up > 0, sky * (1 + 2 * np.clip(up, 0, 1)) * (3 / 7), ground)
        horizon = sky * 0.6 + sky.mean() * 0.55
        c = np.where(up > 0, horizon + (sky - horizon) * np.sqrt(np.clip(up, 0, 1)), ground)
        return c

    def _shade(self, origin, d, light, sky_rays, rng, mirror, shape, ambient=None):
        hit = self.cast(origin, d)
        col = self._sky(d, light)
        normal = np.zeros_like(d)
        sel = np.flatnonzero(hit["tri"] >= 0)
        if not len(sel):
            return col, hit, normal, np.zeros_like(d)
        dd = d[sel]
        n, g, mat, base, _ = self._surface(hit, sel, dd)
        o = np.broadcast_to(origin, d.shape)[sel]
        p = o + dd * hit["t"][sel][:, None] + g * 2e-3
        normal[sel] = n
        amb = self._ambient(p, n, light, sky_rays, rng, (shape, sel)) if ambient is None else ambient[sel]
        if ambient is not None:  # rays that passed the edge of the model on the first try
            none = ~amb.any(1)
            amb[none] = np.mean(light.sky) * 0.7
        out = self._diffuse(p, n, base * (1 - self.metal[mat])[:, None], light, amb) + self.glow[mat]
        out[self.unlit[mat]] = base[self.unlit[mat]]
        if mirror:
            cos = np.clip(-(n * dd).sum(1), 0, 1)
            bare = self.reflect[mat][:, None]
            f0 = bare + (base - bare) * self.metal[mat][:, None]
            fres = f0 + (1 - f0) * ((1 - cos) ** 5)[:, None]
            gloss = np.clip(1 - self.rough[mat] / 0.5, 0, 1)
            m = np.flatnonzero(gloss > 0.02)
            if len(m):
                r = dd[m] - 2 * (dd[m] * n[m]).sum(1)[:, None] * n[m]
                rh = self.cast_from(p[m], r)
                c2 = self._mirrored(r, light)
                s2 = np.flatnonzero(rh["tri"] >= 0)
                if len(s2):
                    n2, g2, mat2, b2, _ = self._surface(rh, s2, r[s2])
                    p2 = p[m][s2] + r[s2] * rh["t"][s2][:, None] + g2 * 2e-3
                    c2[s2] = self._diffuse(p2, n2, b2, light, self._gather(p2, n2, light, 1, rng))
                out[m] += fres[m] * gloss[m][:, None] * c2
        col[sel] = out
        full = np.zeros_like(col)
        full[sel] = amb
        return col, hit, normal, full

    def cast_from(self, origins, d):
        hit = self._scene.run(
            origins.astype(np.float32),
            d.astype(np.float32),
            output=True,
            dists=np.full(len(d), 1e5, np.float32),
        )
        return {"tri": hit["primID"], "t": hit["tfar"], "u": hit["u"], "v": hit["v"]}

    def _diffuse(self, p, n, base, light, ambient):
        out = np.zeros_like(base)
        s = light.direction
        cos = n @ s
        lit = np.flatnonzero(cos > 0)
        if len(lit) and any(light.sun):
            free = ~self.blocked(p[lit], np.broadcast_to(s, (len(lit), 3)), 1e4)
            k = lit[free]
            out[k] += np.array(light.sun) * cos[k][:, None] / math.pi
        return base * (out + ambient)

    def _ambient(self, p, n, light, rays, rng, grid):
        """Sky light with occlusion. For a picture it is worked out on every third pixel and spread to
        neighbours on the same surface; pixels without such a neighbour get their own."""
        if rays <= 0:
            return np.full_like(p, np.mean(light.sky) * 0.7)
        (h, w), sel = grid
        row, col = sel // w, sel % w
        where = np.full(h * w, -1)
        where[sel] = np.arange(len(sel))
        own = np.flatnonzero((row % 3 == 0) & (col % 3 == 0))
        value = np.zeros_like(p)
        value[own] = self._gather(p[own], n[own], light, rays, rng)
        total, weight = np.zeros_like(p), np.zeros(len(p))
        size = np.linalg.norm(p - p.mean(0), axis=1).max() / max(h, w)
        for dy in (-3, 0, 3, 6):
            for dx in (-3, 0, 3, 6):
                r, c = row // 3 * 3 + dy, col // 3 * 3 + dx
                ok = (r >= 0) & (r < h) & (c >= 0) & (c < w)
                j = np.where(ok, where[np.clip(r, 0, h - 1) * w + np.clip(c, 0, w - 1)], -1)
                k = np.flatnonzero(j >= 0)
                j = j[k]
                off = np.abs(((p[j] - p[k]) * n[k]).sum(1))
                same = ((n[j] * n[k]).sum(1) > 0.96) & (off < 0.02 + 0.5 * size)
                k, j = k[same], j[same]
                g = np.exp(-((r[k] - row[k]) ** 2 + (c[k] - col[k]) ** 2) / 14.0)
                total[k] += value[j] * g[:, None]
                weight[k] += g
        done = weight > 0.05
        total[done] /= weight[done][:, None]
        rest = np.flatnonzero(~done)
        if len(rest):
            total[rest] = self._gather(p[rest], n[rest], light, max(2, rays // 2), rng)
        return total

    def _gather(self, p, n, light, rays, rng):
        # Cosine-weighted directions, the same few for every point, turned by a random angle.
        a = np.where(np.abs(n[:, 2:3]) < 0.9, [[0.0, 0, 1]], [[1.0, 0, 0]])
        t = np.cross(a, n)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        b = np.cross(n, t)
        spin = rng.random(len(p))
        env = np.zeros_like(p)
        for i in range(rays):
            r = math.sqrt((i + 0.5) / rays)
            phi = 2 * math.pi * (i * 0.618034 + spin)
            q = t * (r * np.cos(phi))[:, None] + b * (r * np.sin(phi))[:, None] + n * math.sqrt(1 - r * r)
            hit = self._scene.run(
                p.astype(np.float32), q.astype(np.float32), dists=np.full(len(p), 60.0, np.float32)
            )
            free = hit < 0
            env[free] += self._sky(q[free], light)
            # Light that comes off a neighbouring surface has its colour, so stone under a cornice turns warm.
            env[~free] += self.mean[self.mat[hit[~free]]] * np.array(light.sky) * 0.3
        return env / rays
