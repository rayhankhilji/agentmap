"""Model against photo, through the same camera.

`compare` renders the model from the camera of a picture and answers three questions: what does it look like next
to the photo, where do its lines miss the photo's lines (in centimetres, per kind of part), and how do its colours
differ (per material). `fit_camera` uses the same line matches to refine the camera instead of the model.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from agentmap.core import AgentMapError, Projection

from .camera import Pose, Shot, rotation
from .evidence import Piece, lacking, pieces, rows, too_high
from .glb import linear
from .plane import Plane, ruled
from .render import OVERCAST, Light, Picture, Scene
from .scene import Model, family


@dataclass(frozen=True)
class Board:
    """A wall seen from a real camera position, flattened to true scale. It behaves like a camera, so the photo
    and the render get the same relief shift and stay comparable to the centimetre."""

    plane: Plane
    u: tuple[float, float]
    v: tuple[float, float]
    ppm: float
    position: tuple[float, float, float]

    @property
    def width(self) -> int:
        return max(1, round((self.u[1] - self.u[0]) * self.ppm))

    @property
    def height(self) -> int:
        return max(1, round((self.v[1] - self.v[0]) * self.ppm))

    @property
    def focal(self) -> float:
        return self.ppm * abs(float(self.plane.to_plane(self.position)[2]))

    def rays(self, pixels=None) -> np.ndarray:
        if pixels is None:
            px = np.stack(np.meshgrid(np.arange(self.width) + 0.5, np.arange(self.height) + 0.5), -1)
        else:
            px = np.asarray(pixels, float)
        uv = np.stack([self.u[0] + px[..., 0] / self.ppm, self.v[1] - px[..., 1] / self.ppm], -1)
        d = self.plane.to_world(uv.reshape(-1, 2)) - self.position
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return d.reshape(*px.shape[:-1], 3)

    def project(self, points) -> tuple[np.ndarray, np.ndarray]:
        c = self.plane.to_plane(self.position)
        d = self.plane.to_plane(np.atleast_2d(np.asarray(points, float))) - c
        t = -c[2] / np.where(np.abs(d[:, 2]) < 1e-9, 1e-9, d[:, 2])
        uv = c[:2] + d[:, :2] * t[:, None]
        px = np.column_stack([(uv[:, 0] - self.u[0]) * self.ppm, (self.v[1] - uv[:, 1]) * self.ppm])
        return px, np.where(t > 0, np.linalg.norm(d, axis=1), -1.0)


@dataclass
class Lines:
    """Model edges and where the photo has its own nearest edge. Offsets are along `normal`, in pixels."""

    pixel: np.ndarray  # n x 2
    normal: np.ndarray  # n x 2, unit
    offset: np.ndarray  # NaN where the photo shows no edge within reach
    part: np.ndarray
    metres: np.ndarray  # size of one pixel at that point


def model_edges(pic: Picture) -> tuple[np.ndarray, np.ndarray]:
    """Edge strength (above 1 is a clear edge) and unit normal per pixel, from shape and material rather than from light."""
    import cv2

    seen = pic.mask
    depth = np.where(seen, pic.depth, np.nan)
    near = np.nan_to_num(np.log(depth), nan=float(np.nanmax(np.log(depth))) + 0.5 if seen.any() else 0)
    channels = [near * 12] + [np.where(seen, pic.normal[..., k], 0) for k in range(3)]
    channels.append((pic.material + 1) * 0.6180339 % 1)
    jx = jy = jxy = 0
    for c in channels:
        c = cv2.GaussianBlur(c.astype(np.float32), (0, 0), 0.8)
        gx, gy = cv2.Scharr(c, cv2.CV_32F, 1, 0) / 32, cv2.Scharr(c, cv2.CV_32F, 0, 1) / 32
        jx, jy, jxy = jx + gx * gx, jy + gy * gy, jxy + gx * gy
    jx, jy, jxy = (cv2.GaussianBlur(j, (0, 0), 1.0) for j in (jx, jy, jxy))
    root = np.sqrt((jx - jy) ** 2 + 4 * jxy**2)
    angle = 0.5 * np.arctan2(2 * jxy, jx - jy)
    # Corners have no single direction and are left out.
    strength = np.sqrt(np.maximum(jx + jy, 0)) * np.where(jx + jy > 1e-9, root / (jx + jy + 1e-9), 0)
    return strength / 0.15, np.stack([np.cos(angle), np.sin(angle)], -1)


def match_lines(
    photo: np.ndarray, pic: Picture, focal: float, reach: float = 14, limit: int = 60000
) -> Lines:
    """For points on the model's edges, find the photo's strongest parallel edge within `reach` pixels."""
    import cv2

    strength, normal = model_edges(pic)
    h, w = strength.shape
    # Thin to the crest of each edge.
    nx, ny = normal[..., 0].astype(np.float32), normal[..., 1].astype(np.float32)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    s = strength.astype(np.float32)
    ahead = cv2.remap(s, gx + nx, gy + ny, cv2.INTER_LINEAR)
    behind = cv2.remap(s, gx - nx, gy - ny, cv2.INTER_LINEAR)
    m = int(reach) + 2
    crest = (s > 0.35) & (s > ahead) & (s >= behind)
    crest[:m] = crest[-m:] = crest[:, :m] = crest[:, -m:] = False
    ys, xs = np.nonzero(crest)
    if len(ys) > limit:
        pick = np.random.default_rng(0).choice(len(ys), limit, replace=False)
        ys, xs = ys[pick], xs[pick]
    if not len(ys):
        raise AgentMapError("the model shows no edges in this view; is the camera looking at it?")
    n = normal[ys, xs]
    # Where the crest really lies between pixels; every point below starts from there.
    f, c, b = ahead[ys, xs], s[ys, xs], behind[ys, xs]
    sub = np.clip(0.5 * (f - b) / np.maximum(2 * c - f - b, 1e-6), -0.5, 0.5)
    x0, y0 = xs + n[:, 0] * sub, ys + n[:, 1] * sub
    gray = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY)
    gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray).astype(np.float32) / 255
    gray = cv2.GaussianBlur(gray, (0, 0), 0.9)
    px, py = cv2.Scharr(gray, cv2.CV_32F, 1, 0) / 32, cv2.Scharr(gray, cv2.CV_32F, 0, 1) / 32
    steps = np.arange(-reach, reach + 0.25, 0.5)
    sx = (x0[:, None] + n[:, :1] * steps).astype(np.float32)
    sy = (y0[:, None] + n[:, 1:] * steps).astype(np.float32)

    def look(img):
        rows = [
            cv2.remap(img, sx[i : i + 30000], sy[i : i + 30000], cv2.INTER_LINEAR)
            for i in range(0, len(sx), 30000)
        ]
        return np.concatenate(rows)

    along = np.abs(look(px) * n[:, :1] + look(py) * n[:, 1:])
    across = np.abs(-look(px) * n[:, 1:] + look(py) * n[:, :1])
    score = np.maximum(along - 0.5 * across, 0) * np.exp(-0.5 * (steps / (0.6 * reach)) ** 2)
    best = np.argmax(score, 1)
    peak = score[np.arange(len(best)), best]
    inner = (best > 0) & (best < len(steps) - 1)
    ok = inner & (peak > 0.02) & (peak > 2.5 * np.median(along, 1))
    b = np.clip(best, 1, len(steps) - 2)
    k = np.arange(len(b))
    a0, a1, a2 = score[k, b - 1], score[k, b], score[k, b + 1]
    bend = a0 - 2 * a1 + a2
    fine = np.where(np.abs(bend) > 1e-9, 0.5 * (a0 - a2) / np.where(bend == 0, 1, bend), 0)
    offset = np.where(ok, steps[b] + 0.5 * np.clip(fine, -1, 1), np.nan)
    # An edge between two parts belongs to the nearer one.
    depth, part = pic.depth[ys, xs], pic.part[ys, xs]
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        d2, p2 = pic.depth[ys + dy, xs + dx], pic.part[ys + dy, xs + dx]
        part = np.where(d2 < depth - 0.01, p2, part)
        depth = np.minimum(depth, d2)
    return Lines(np.column_stack([x0 + 0.5, y0 + 0.5]), n, offset, part, np.minimum(depth, 1e4) / focal)


@dataclass
class Group:
    """How one kind of part sits compared with the photo: move it by (right, up) centimetres to agree."""

    name: str
    right_cm: float | None
    up_cm: float | None
    miss_cm: float  # median distance between model line and photo line as it is now
    matched: float  # share of its uncovered outline that has a photo edge nearby
    contradicted: float  # share that should show in the photo and does not
    points: int


@dataclass
class Comparison:
    photo: np.ndarray
    render: np.ndarray
    lines: Lines
    picture: Picture
    camera: Pose | Board
    groups: list[Group]
    colors: dict[str, dict]
    miss_px: float
    miss_cm: float
    matched: float  # of the whole outline: found in the photo,
    contradicted: float  # the model shows a clear line and the photo, at a place in plain view, has none,
    faint: float  # not found, but too weak in the model's own picture to be expected; or in glass,
    hidden: float  # and behind something else. The four add up to 1.
    covered: np.ndarray  # per point of `lines`
    weak: np.ndarray
    notes: list[str] = field(default_factory=list)
    pieces: list[Piece] = field(default_factory=list)
    lacking: np.ndarray | None = None  # pixels where the photo has clear lines and the model none
    lacking_m: float = 0.0  # their length in metres per square metre of the model's plain surface in view
    against: list[str] = field(default_factory=list)  # what in this photo speaks against the model

    @property
    def unsupported(self) -> float | None:
        """Share of the outline, by separate piece, that fits the photo as well elsewhere nearby as where it is."""
        total = sum(p.length for p in self.pieces)
        return sum(p.length for p in self.pieces if not p.supported) / total if total else None

    def overlay(self) -> np.ndarray:
        """The photo with the model's lines on it: green within 3 cm, amber within 8, red beyond, blue not found though it should be, pale blue too faint to tell, grey hidden. Red boxes: pieces that fit no better here than aside. Magenta: clear lines of the photo that the model lacks."""
        base = (self.photo.astype(float) * 0.55 + 90).clip(0, 255).astype(np.uint8)
        x, y = (self.lines.pixel - 0.5).astype(int).T
        cm = np.abs(self.lines.offset) * self.lines.metres * 100
        color = np.full((len(x), 3), (60, 90, 255), np.uint8)
        color[self.covered] = (150, 150, 150)
        color[self.weak] = (120, 190, 255)
        for limit, c in ((np.inf, (235, 30, 30)), (8, (250, 165, 0)), (3, (0, 170, 60))):
            color[cm <= limit] = c
        for dx, dy in ((0, 0), (1, 0), (0, 1)):
            base[np.clip(y + dy, 0, base.shape[0] - 1), np.clip(x + dx, 0, base.shape[1] - 1)] = color
        if self.lacking is not None:
            base[self.lacking] = (225, 0, 225)
        for p in self.pieces:
            if not p.supported:
                a, b, c, d = p.box
                for s in (np.s_[b : d + 1, [a, c]], np.s_[[b, d], a : c + 1]):
                    base[s] = (200, 0, 0)
        return base

    def blend(self) -> np.ndarray:
        """Vertical strips, alternately photo and model on the photo: lines that run on unbroken are right."""
        w = self.photo.shape[1]
        strip = (np.arange(w) // max(1, w // 12)) % 2 == 1
        out = self.photo.copy()
        on = self.picture.mask & strip
        out[on] = self.render[on]
        return out

    def sheet(self) -> np.ndarray:
        """One picture to look at: photo and model above, lines and strips below."""
        from PIL import Image, ImageDraw, ImageFont

        tiles = [("photo", self.photo), ("model", self.render), ("green < 3 cm, amber < 8, red more; red box: no better here than aside; magenta: only in the photo",
                 self.overlay()), ("strips: photo | model", self.blend())]  # fmt: skip
        if isinstance(self.camera, Board):
            b = self.camera
            step = 0.5 if b.u[1] - b.u[0] < 12 else 1.0
            tiles = [(k, ruled(t, b.u, b.v, step)) for k, t in tiles]
        h, w = tiles[0][1].shape[:2]
        stack = w > 2.2 * h
        cells = [(0, i) for i in range(4)] if stack else [(0, 0), (1, 0), (0, 1), (1, 1)]
        nx, ny = max(c[0] for c in cells) + 1, max(c[1] for c in cells) + 1
        out = Image.new("RGB", (nx * w + (nx - 1) * 6, ny * (h + 22)), (255, 255, 255))
        pen, font = ImageDraw.Draw(out), ImageFont.load_default(15)
        for (i, j), (label, img) in zip(cells, tiles, strict=True):
            x, y = i * (w + 6), j * (h + 22)
            pen.text((x + 4, y + 2), label, fill=(0, 0, 0), font=font)
            out.paste(Image.fromarray(img), (x, y + 22))
        return np.asarray(out)

    def report(self) -> dict:
        """The numbers, ready for JSON."""
        return {
            "median_miss_cm": round(self.miss_cm, 1),
            "median_miss_px": round(self.miss_px, 2),
            "outline_matched": round(self.matched, 2),
            "outline_contradicted": round(self.contradicted, 2),
            "outline_faint": round(self.faint, 2),
            "outline_hidden": round(self.hidden, 2),
            "parts": [
                {k: round(v, 2) if isinstance(v, float) else v for k, v in vars(g).items()}
                for g in self.groups
            ],
            "colors": self.colors,
            "notes": self.notes,
        }


def _solve(n: np.ndarray, o: np.ndarray) -> np.ndarray | None:
    """The shift (x, y in pixels) that best explains offsets measured along normals. None when one-sided."""
    if len(o) < 25:
        return None
    w = np.ones(len(o))
    d = np.zeros(2)
    if (n**2).mean(0).min() < 0.1:
        return None  # nearly all lines run one way: along them nothing can be said
    for _ in range(12):
        a = (n * w[:, None]).T @ n
        if np.linalg.eigvalsh(a)[0] < 0.04 * w.sum():
            return None
        d = np.linalg.solve(a, (n * w[:, None]).T @ o)
        w = 1 / (1 + ((o - n @ d) / 1.5) ** 2)
    # Scattered offsets also have a best shift. It counts only when moving by it brings most lines closer, and when it
    # is no longer than the offsets it was made from.
    size, miss = np.hypot(*d), np.median(np.abs(o))
    real = size < 2 * miss and np.median(np.abs(o - n @ d)) < 0.75 * miss
    return d if real or size < 1.5 else None


def _peak(x: np.ndarray, width: float) -> float:
    """The most common value: whatever else stands in the picture does not pull it, as it would a mean."""
    from scipy.ndimage import gaussian_filter1d

    bins = np.arange(-6, 6, width / 4)
    h = gaussian_filter1d(np.histogram(x, bins)[0].astype(float), 4)
    return float(bins[int(np.argmax(h))] + width / 8)


def _appearance(pic: Picture, photo: np.ndarray, scene: Scene) -> tuple[np.ndarray, np.ndarray]:
    """What the light does to the model's colours (one gain per channel), and where something else is in front.

    Each material that fills a fair part of the view shows its usual colour in the photo; where the photo has quite
    another one over a wide area, a tree, a vehicle or a person covers the model. Glass can show anything and is
    not asked. A model whose surface is wrong over a wide area looks the same as a covered one.
    """
    import cv2

    table = np.array(linear(np.arange(256) / 255))
    seen = cv2.GaussianBlur(photo, (0, 0), 1.2)
    ratio = np.log(np.maximum(table[seen], 2e-3) / np.maximum(table[pic.color], 2e-3))
    count = np.bincount(pic.material[pic.mask], minlength=len(pic.materials)).astype(float)
    dull = np.where(scene.rough > 0.3, 1.0, 0.01)
    main = int(np.argmax(count * dull))

    def usual(s):
        level = _peak(ratio[s][:, 1], 0.25)
        near = np.abs(ratio[s][:, 1] - level) < 0.35
        return np.median(ratio[s][near], 0)

    base = usual(pic.material == main)
    asked, odd = np.zeros(pic.mask.shape, np.float32), np.zeros(pic.mask.shape, np.float32)
    for i, n in enumerate(count):
        if n < 0.03 * count.sum() or dull[i] < 1:
            continue
        s = pic.material == i
        off = ratio[s] - (base if i == main else usual(s))
        tint = np.hypot(off[:, 0] - off[:, 1], off[:, 2] - off[:, 1])
        asked[s] = 1
        odd[s] = (np.abs(off[:, 1]) > 0.9) | (tint > 0.4)
    # Judged over an area larger than any ornament, so that shadows below a cornice do not count.
    size = 0.012 * photo.shape[1]
    share = cv2.GaussianBlur(odd, (0, 0), size) / np.maximum(cv2.GaussianBlur(asked, (0, 0), size), 1e-3)
    return np.exp(base), (share > 0.5) & (cv2.GaussianBlur(asked, (0, 0), size) > 0.05)


def _should_show(pic: Picture, photo: np.ndarray, gain: np.ndarray, lines: Lines, scene: Scene) -> np.ndarray:
    """Which lines would stand out in this photo if it showed the model: the contrast across each in the model's own
    picture, brought to the photo's exposure, against how restless the photo is there. Glass mirrors its
    surroundings, so what it borders on cannot be foretold."""
    import cv2

    from .render import srgb

    table = np.array(linear(np.arange(256) / 255))
    toned = (srgb(table[pic.color] * gain) * 255).astype(np.float32)

    def slope(img):
        g = cv2.GaussianBlur(cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2GRAY), (0, 0), 0.9)
        return cv2.Scharr(g, cv2.CV_32F, 1, 0) / 32, cv2.Scharr(g, cv2.CV_32F, 0, 1) / 32

    (ax, ay), (bx, by) = slope(toned), slope(photo)
    n, at = lines.normal, lines.pixel - 0.5
    steps = np.arange(-1.5, 1.6, 0.5)
    wide = np.arange(-8, 8.1, 1.0)

    def along(gx, gy, t):
        sx = (at[:, :1] + n[:, :1] * t).astype(np.float32)
        sy = (at[:, 1:] + n[:, 1:] * t).astype(np.float32)
        look = [np.concatenate([cv2.remap(g, sx[i : i + 30000], sy[i : i + 30000], cv2.INTER_LINEAR)
                                for i in range(0, len(sx), 30000)]) for g in (gx, gy)]  # fmt: skip
        return np.abs(look[0] * n[:, :1] + look[1] * n[:, 1:])

    expected = along(ax, ay, steps).max(1)
    around = np.median(along(bx, by, wide), 1)
    glass = cv2.dilate(
        np.isin(pic.material, np.flatnonzero(scene.rough < 0.2)).astype(np.uint8), np.ones((5, 5))
    )
    x, y = at.astype(int).T
    return (expected > np.maximum(6.0, 3 * around)) & (glass[y, x] == 0)


def compare(
    model: Model | Scene,
    shot: Shot,
    *,
    look_at=None,
    hfov: float = 70.0,
    wall: tuple[Plane, tuple[float, float], tuple[float, float]] | None = None,
    width: int = 1100,
    height: int | None = None,
    tall: float = 0.66,
    light: Light | None = None,
    reach_cm: float = 40.0,
    match_exposure: bool = True,
) -> Comparison:
    """Render the model through the camera of `shot` and measure how well they agree.

    By default the whole photo is used; a panorama needs `look_at` (a world point or a part's name) and `hfov`.
    `wall` = (plane, u range, v range) compares a flat true-scale elevation instead. `reach_cm` is how far a
    model line may be from its photo line and still be recognised. Things standing in front of the building
    in the photo (people, cars, trees) are told by their colour and counted as hidden outline. The exposure is set
    so that the material seen most agrees with the photo: its own brightness is therefore never tested.
    """
    scene = model if isinstance(model, Scene) else Scene(model)
    if isinstance(look_at, str):
        look_at = scene.centre(look_at)
    if wall:
        plane, u, v = wall
        cam: Pose | Board = Board(plane, u, v, width / (u[1] - u[0]), shot.pose.position)
    elif look_at is not None:
        cam = shot.pose.look(look_at, hfov, width, height or round(width * tall))
    elif shot.pose.projection == Projection.EQUIRECTANGULAR:
        raise AgentMapError("a panorama needs `look_at` or `wall`: comparing the whole sphere tells nothing")
    else:
        cam = shot.pose.scaled(width)
    photo = shot.seen_from(cam)
    pic = scene.render(cam, light or OVERCAST, smooth=5)
    if pic.mask.mean() < 0.01:
        raise AgentMapError("the model is not visible from this camera; check position, heading and frame")
    depth = float(np.median(pic.depth[pic.mask]))
    reach = float(np.clip(reach_cm / 100 * cam.focal / depth, 5, 40))
    lines = match_lines(photo, pic, cam.focal, reach)
    notes = []
    good = np.isfinite(lines.offset)
    cm = np.abs(lines.offset) * lines.metres * 100
    gain, covered_px = _appearance(pic, photo, scene)
    x, y = (lines.pixel - 0.5).astype(int).T
    covered = covered_px[y, x] & ~good
    weak = ~good & ~covered & ~_should_show(pic, photo, gain, lines, scene)
    groups = []
    kinds = np.array([family(n) for n in pic.names])
    names = np.where(lines.part >= 0, kinds[np.maximum(lines.part, 0)], "")
    for name in sorted(set(names) - {""}):
        s = (names == name) & ~covered
        g = s & good
        if s.sum() < 40 or not g.any():
            continue
        d = _solve(lines.normal[g], lines.offset[g])
        size = float(np.median(lines.metres[g])) * 100
        groups.append(Group(name, None if d is None else float(d[0]) * size, None if d is None else float(-d[1]) * size,
                            float(np.median(cm[g])), float(g.sum() / s.sum()), float((s & ~g & ~weak).sum() / s.sum()), int(s.sum())))  # fmt: skip
    groups.sort(key=lambda g: -g.miss_cm * np.sqrt(g.points))
    if not match_exposure:
        gain = np.ones(3)
    table = np.array(linear(np.arange(256) / 255))
    from .render import srgb

    toned = (srgb(table[pic.color] * gain) * 255 + 0.5).astype(np.uint8)
    toned[~pic.mask] = 225
    colors = {}
    for i, name in enumerate(pic.materials):
        s = pic.material == i
        if s.sum() < 200:
            continue
        a, b = np.median(table[photo[s]], 0), np.median(table[toned[s]], 0)
        colors[name] = {
            "photo_srgb": [int(round(x * 255)) for x in srgb(a)],
            "model_srgb": [int(round(x * 255)) for x in srgb(b)],
            "multiply_albedo_by": [round(float(x), 2) for x in a / np.maximum(b, 1e-4)],
            "share_of_view": round(float(s.mean()), 3),
        }
    if good.mean() < 0.35:
        notes.append(
            f"only {good.mean():.0%} of the model's outline has a photo edge nearby: camera or model may be far off"
        )
    parts = pieces(photo, pic, cam, lines, covered)
    glass = np.isin(pic.material, np.flatnonzero(scene.rough < 0.2))
    only, density, upper = lacking(photo, pic, cam, lines, covered, glass, float(scene.v[:, 2].min()))
    result = Comparison(photo, toned, lines, pic, cam, groups, colors,
                      float(np.median(np.abs(lines.offset[good]))) if good.any() else np.inf,
                      float(np.median(cm[good])) if good.any() else np.inf, float(good.mean()),
                      float((~good & ~covered & ~weak).mean()), float(weak.mean()), float(covered.mean()), covered, weak,
                      notes, parts, only, density)  # fmt: skip
    if (result.unsupported or 0) > UNSUPPORTED:
        bad = sum(not p.supported for p in parts)
        where = rows(parts)
        result.against.append(
            f"{bad} of {len(parts)} pieces of the model fit no better where they are than 0.4 to 1.6 m aside"
            + (f" ({where})" if where else "")
        )
    if density > LACKING:
        said = f"the photo has clear lines where the model is plain, {density:.1f} m per square metre (magenta in the sheet)"  # fmt: skip
        if min(density, upper) > 1.5 * LACKING:
            result.against.append(said)
        else:  # no objection, but no support either
            goods = density > 1.5 * LACKING
            notes.append(
                said + (", mostly on the ground floor, where goods and lettering do that" if goods else "")
            )
    above = too_high(photo, pic, cam)
    if above is not None and above > 0.6:
        result.against.append(
            f"the model's top edge is {above:.1f} m too high: the photo shows open sky there"
        )
    return result


# When the answer says so in words. Set on a Paris block and two houses (Lyon, Amsterdam), right and wrong on purpose. At
# the found camera right models had at most 0.21 and, but for one view full of shop windows, 0.92 m per square metre;
# an extra floor, a bay less or 8 % more height had 0.24 and more, a forgotten row of windows 0.77 to 1.31 m.
UNSUPPORTED, LACKING = 0.22, 1.0


def _edge_distance(photo: np.ndarray, turns: int, far: float) -> np.ndarray:
    """For each edge direction, the distance of every pixel to the nearest photo edge running that way."""
    import cv2

    gray = cv2.GaussianBlur(cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY), (0, 0), 1.2)
    gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    gx, gy = cv2.Sobel(gray, cv2.CV_16S, 1, 0), cv2.Sobel(gray, cv2.CV_16S, 0, 1)
    edges = cv2.Canny(gx, gy, 40, 100, L2gradient=True) > 0
    angle = np.degrees(np.arctan2(gy, gx)) % 180
    out = []
    for i in range(turns):
        off = np.abs((angle - i * 180 / turns + 90) % 180 - 90)
        near = edges & (off < 120 / turns)
        out.append(cv2.distanceTransform((~near).astype(np.uint8), cv2.DIST_L2, 3))
    return np.minimum(np.stack(out), far)


def _rotations(heading, pitch, roll) -> np.ndarray:
    """`rotation` for many cameras at once."""
    h, p, r = (np.radians(a) for a in (heading, pitch, roll))
    forward = np.stack([np.sin(h) * np.cos(p), np.cos(h) * np.cos(p), np.sin(p)], -1)
    right = np.stack([np.cos(h), -np.sin(h), np.zeros_like(h)], -1)
    down = np.cross(forward, right)
    c, s = np.cos(r)[:, None], np.sin(r)[:, None]
    return np.stack([c * right + s * down, c * down - s * right, forward], 1)


# When a found camera counts as found. Set on 17 street views of one Paris building, checked by eye, and the same
# views turned 20 or 25 degrees away on purpose. A start that far off can still pass on a very regular front.
CERTAIN_APART, CERTAIN_ABOVE, CERTAIN_RIVAL = 5.0, 2.5, 0.97


def _search(
    scene: Scene, shot: Shot, cam: Pose, sigma: np.ndarray, rounds: int = 7, tries: int = 450, times: int = 3
) -> tuple[np.ndarray, float, float, float, float | None, float]:
    """A rough camera: the correction (x, y, z, heading, pitch, roll) under which most of the model's outline
    lies near photo edges of the same direction. Tries many cameras at once and narrows down on the best.

    It does so several times, each on its own share of the outline. The second result is how far, in pixels, the
    answers place the model apart: a camera that is really determined by the picture comes out the same. The third
    is how many standard deviations the answer explains more than cameras drawn at random do. The
    fourth is how well the best quite different camera fits, as a share of this one, then how far off it
    stands; the last is the share of the outline this one explains."""
    turns = 8
    pic = scene.render(cam, shape_only=True)
    if pic.mask.mean() < 0.01:
        raise AgentMapError("the model is not visible from this camera; check position, heading and frame")
    strength, normal = model_edges(pic)
    # Outline and creases of the shape count, painted or shaded edges less.
    ys, xs = np.nonzero((strength > 0.6) & pic.mask)
    rng = np.random.default_rng(0)
    if len(ys) < 200:
        raise AgentMapError("too few edges of the model are in view to find the camera")
    tile = (ys // 24) * 10000 + xs // 24
    _, which, count = np.unique(tile, return_inverse=True, return_counts=True)
    p = 1 / np.sqrt(count[which])  # railings and shutters must not outvote the rest
    pick = rng.choice(len(ys), min(1500 * times, len(ys)), replace=False, p=p / p.sum())
    ys, xs, n = ys[pick], xs[pick], normal[ys[pick], xs[pick]]
    pts = cam.rays(np.column_stack([xs, ys]) + 0.5) * np.minimum(pic.depth[ys, xs], 1e4)[:, None]
    turn = np.round(np.degrees(np.arctan2(n[:, 1], n[:, 0])) % 180 / 180 * turns).astype(int) % turns
    far = 0.06 * cam.width
    field_ = _edge_distance(shot.seen_from(cam), turns, far)
    base, crop = shot.pose, cam.rotation.astype(np.float32)

    def land(c: np.ndarray, k) -> tuple[np.ndarray, np.ndarray]:
        """Where the points k would appear in the photo if the camera were corrected by c."""
        new = rotation(base.heading + c[3], base.pitch + c[4], base.roll + c[5])
        d = (pts[k] - c[:3]) @ (new.T @ base.rotation @ crop.T)
        return d[:, :2] / np.maximum(d[:, 2:], 1e-6) * cam.focal + (cam.width / 2, cam.height / 2), d[
            :, 2
        ] > 0

    near: dict[float, np.ndarray] = {}
    cell = turn * (cam.height * cam.width)
    old = base.rotation @ crop.T

    def score(x: np.ndarray, soft: float, k, hold: bool = True) -> np.ndarray:
        """How much of the outline is explained, for each of many corrections."""
        if soft not in near:
            near[soft] = np.append(np.exp(-0.5 * (field_ / soft) ** 2).astype(np.float32).ravel(), 0)
        table, start, p, out = near[soft], cell[k], pts[k].astype(np.float32), []
        for c in np.array_split(x, max(1, len(x) * len(p) // 300_000)):
            m = _rotations(base.heading + c[:, 3], base.pitch + c[:, 4], base.roll + c[:, 5])
            m = (np.swapaxes(m, 1, 2) @ old).astype(np.float32)
            d = p @ m - (c[:, None, :3].astype(np.float32) @ m)
            z = np.maximum(d[..., 2], 1e-6)
            u = d[..., 0] / z * cam.focal + cam.width / 2
            v = d[..., 1] / z * cam.focal + cam.height / 2
            ok = (d[..., 2] > 0) & (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
            u, v = np.where(ok, u, 0).astype(np.int64), np.where(ok, v, 0).astype(np.int64)
            out.append(table[np.where(ok, start + v * cam.width + u, -1)].mean(1))
        s = np.concatenate(out).astype(float)
        return s - 0.01 * ((x / sigma) ** 2).sum(1) if hold else s

    every = np.arange(len(pts))

    def climb(k, start: np.ndarray, tries: int, hold: bool = True) -> np.ndarray:
        mean, spread = np.zeros(6), start.copy()
        for i in range(rounds):
            # A wide search needs most of its tries at the start, on few points.
            x = mean + rng.normal(size=(tries if hold or i else 6 * tries, 6)) * spread
            x[0] = mean
            s = score(x, max(far * 0.35 * 0.65**i, 1.5), k[:: 1 if hold or i else 4], hold)
            top = np.argsort(-s)[: max(12, tries // 25)]
            mean, spread = x[top].mean(0), np.maximum(x[top].std(0) * 1.3, sigma * 0.004)
        return mean

    found = [climb(every[t::times], sigma, tries) for t in range(times)]
    best = found[int(np.argmax(score(np.array(found), 3.0, every)))]
    here = land(best, every)[0]

    def away(o) -> float:
        return float(np.median(np.linalg.norm(land(o, every)[0] - here, axis=1)))

    chance = score(rng.normal(size=(300, 6)) * sigma, 3.0, every)
    above = (score(best[None], 3.0, every)[0] - chance.mean()) / max(float(chance.std()), 1e-6)
    # Fronts repeat: one bay further along everything fits again. So look for other places on purpose, much wider.
    wide = sigma * (4, 4, 1.5, 7, 2, 1.5)
    others = [climb(every[t::6], wide, tries, hold=False) for t in range(4)]
    others = [o for o in others if away(o) > 8]
    fits = score(np.array([best, *others]), 3.0, every, False)
    rival, aside = 0.0, None
    if others:
        i = int(np.argmax(fits[1:]))
        rival, aside = float(fits[1 + i] / fits[0]), round(float(np.linalg.norm((others[i] - best)[:3])), 1)
    return best, max(away(o) for o in found), float(above), rival, aside, float(fits[0])


def search_only(scene: Scene, shot: Shot, turn: float, position_sigma: float, look: dict) -> float:
    """The share of the outline explained by the best camera near the recorded one turned by `turn` degrees."""
    pose = replace(shot.pose, heading=shot.pose.heading + turn)
    at, wide, tall = look.get("look_at"), look.get("hfov", 90.0), look.get("tall", 0.66)
    cam = pose.look(at, wide, 800, round(800 * tall)) if at is not None else pose.scaled(800)
    sigma = np.array([position_sigma] * 3 + [1.5] * 3)
    return _search(scene, Shot(pose, shot.path, shot.id, shot.pixels, shot._levels), cam, sigma, 6, 300, 1)[
        -1
    ]


def fit_camera(
    model: Model | Scene,
    shot: Shot,
    *,
    look_at=None,
    hfov: float = 90.0,
    width: int = 1000,
    tall: float = 0.66,
    rounds: int = 5,
    position_sigma: float = 0.5,
    angle_sigma: float | tuple[float, float, float] = 1.0,
    reach_cm: float = 60.0,
    search: bool = False,
) -> tuple[Shot, dict]:
    """Refine the camera so that the model's lines fall on the photo's. Returns the shot and what changed.

    `search` first looks for the camera within about two sigmas, for poses that are off by metres or degrees.

    The sigmas hold the camera near its start, so a wrong model cannot drag it away unnoticed: read `moved`.
    A model that is wrong in the same direction everywhere cannot be told from a wrong camera.
    """
    scene = model if isinstance(model, Scene) else Scene(model)
    if isinstance(look_at, str):
        look_at = scene.centre(look_at)
    start = shot.pose
    x0 = np.array([*start.position, start.heading, start.pitch, start.roll])
    sigma = np.array([position_sigma] * 3 + list(np.broadcast_to(angle_sigma, 3)), float)
    x, before, after, apart = x0.copy(), None, None, None
    if search:
        cam = start.look(look_at, hfov, 800, round(800 * tall)) if look_at is not None else start.scaled(800)
        found, apart, above, rival, aside, explained = _search(scene, shot, cam, sigma)
        x = x0 + found
        reach_cm = min(reach_cm, 40.0)

    def build(x):
        return replace(
            start, position=tuple(map(float, x[:3])), heading=float(x[3]), pitch=float(x[4]), roll=float(x[5])
        )

    def wrap(d):
        if start.projection == Projection.EQUIRECTANGULAR:
            d[:, 0] = (d[:, 0] + start.width / 2) % start.width - start.width / 2
        return d

    for i in range(rounds):
        pose = build(x)
        now = Shot(pose, shot.path, shot.id, shot.pixels, shot._levels)
        cam = (
            pose.look(look_at, hfov, width, round(width * tall))
            if look_at is not None
            else pose.scaled(width)
        )
        pic = scene.render(cam, shape_only=True)
        reach = float(np.clip(reach_cm / 100 * cam.focal / np.median(pic.depth[pic.mask]), 4, 40)) / (
            1 + i * 0.6
        )
        ln = match_lines(now.seen_from(cam), pic, cam.focal, max(reach, 4), 20000)
        good = np.isfinite(ln.offset)
        if good.sum() < 100:
            raise AgentMapError("too few matching lines to fit the camera")
        px, n, o = ln.pixel[good], ln.normal[good], ln.offset[good]
        cols, rows = px.astype(int).T
        pts = np.asarray(cam.position) + cam.rays(px) * np.minimum(pic.depth[rows, cols], 1e4)[:, None]
        keep = pic.mask[rows, cols]
        pts, px, n, o = pts[keep], px[keep], n[keep], o[keep]
        # The photo pixel each point should land on, in the original image.
        world = np.asarray(cam.position) + cam.rays(px + n * o[:, None])
        want, _ = pose.project(world)
        side, _ = pose.project(np.asarray(cam.position) + cam.rays(px + n * (o[:, None] + 1)))
        dirn = side - want
        dirn = wrap(dirn)
        scale = np.linalg.norm(dirn, axis=1)
        dirn /= scale[:, None]

        def miss(y, pts=pts, want=want, dirn=dirn, scale=scale):
            return (wrap(build(y).project(pts)[0] - want) * dirn).sum(1) / scale

        w = np.ones(len(pts))
        r0 = miss(x)
        if before is None:
            before = float(np.median(np.abs(r0)))
        y = x.copy()
        for _ in range(8):
            r = miss(y)
            jac = np.column_stack([(miss(y + e) - r) / 1e-3 for e in np.eye(6) * 1e-3])
            w = 1 / (1 + (r / 1.0) ** 2)
            # Neighbouring edge points repeat each other: count them as far fewer independent sightings.
            k = min(1.0, 400 / len(r))
            a = (jac * w[:, None]).T @ jac * k + np.diag(1 / sigma**2)
            b = -(jac * w[:, None]).T @ r * k - (y - x0) / sigma**2
            y = y + np.linalg.solve(a, b)
        x = y
        after = float(np.median(np.abs(miss(x))))
    moved = {
        k: round(float(v), 3)
        for k, v in zip(("x", "y", "z", "heading", "pitch", "roll"), x - x0, strict=True)
    }
    return Shot(build(x), shot.path, shot.id, shot.pixels, shot._levels), {
        "median_miss_px_before": round(before, 2),
        "median_miss_px_after": round(after, 2),
        "moved": moved,
        **(
            {}
            if apart is None
            else {
                "searches_apart_px": round(apart, 1),
                "above_chance": round(above, 1),
                "explained": round(explained, 3),
                "rival": round(rival, 2),
                "rival_aside_m": aside,
                "certain": bool(apart < CERTAIN_APART and above > CERTAIN_ABOVE and rival < CERTAIN_RIVAL),
            }
        ),
    }
