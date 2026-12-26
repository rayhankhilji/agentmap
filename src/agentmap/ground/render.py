"""Pictures of a scene for checking it by eye: a plan with heights, and a slanted view of the same blocks."""

from __future__ import annotations

import io
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from agentmap.core import Evidence, Workspace

from .model import Scene

PAPER, INK, SOFT = (252, 252, 251), (32, 32, 30), (110, 109, 104)
GROUND, ROAD, PATH, KERB = (240, 239, 235), (255, 255, 255), (229, 226, 218), (190, 187, 178)
WATER, GREEN, TREE = (200, 222, 238), (221, 232, 212), (104, 150, 92)
# One hue, light to dark: taller is darker.
RAMP = [(205, 226, 251), (134, 182, 239), (57, 135, 229), (28, 92, 171), (13, 54, 107)]
ASSUMED = (198, 196, 189)
SOLID = {Evidence.MEASURED, Evidence.OBSERVED}
GREENS = {"park", "garden", "grass", "forest", "wood", "scrub", "grassland", "recreation_ground", "meadow"}
OVER = 2  # drawn larger, then reduced, for smooth edges


def _colour(t: float) -> tuple[int, int, int]:
    t = min(max(t, 0.0), 1.0) * (len(RAMP) - 1)
    i = min(int(t), len(RAMP) - 2)
    return tuple(round(a + (b - a) * (t - i)) for a, b in zip(RAMP[i], RAMP[i + 1], strict=True))


def _paint(q, top: float) -> tuple[int, int, int]:
    """Grey for an assumed height: its shade would claim more than is known."""
    return ASSUMED if q.evidence == Evidence.ASSUMED else _colour(q.value / top)


def _font(size: float) -> ImageFont.FreeTypeFont:
    return ImageFont.load_default(size=size)


def _scale(scene: Scene) -> float:
    """The height at the dark end of the ramp: the 98th percentile, rounded up to 10 m."""
    h = [b.height.value for b in scene.buildings if b.height and b.height.evidence != Evidence.ASSUMED]
    h = h or [b.height.value for b in scene.buildings if b.height]
    return max(10.0, math.ceil(np.percentile(h, 98) / 10) * 10) if h else 10.0


def plan(scene: Scene, workspace: Workspace | None = None, pixels: int = 1600) -> str:
    """A north-up map as PNG: footprints shaded by height, hatched where the height is derived, grey where assumed.

    Labels are heights in metres, for assumed ones the 95 % range. Returns the path relative to the workspace.
    """
    ws = workspace or Workspace()
    size = scene.size_m[0]
    k = pixels * OVER / size
    side = pixels * OVER

    def at(p):
        return ((p[0] + size / 2) * k, (size / 2 - p[1]) * k)

    image = Image.new("RGB", (side, side), GROUND)
    draw = ImageDraw.Draw(image)

    stripes = np.add.outer(np.arange(side), np.arange(side)) % (6 * OVER) < 2 * OVER

    def fill(polygons, colour, outline=None, width=0, hatch=False):
        for poly in polygons:
            points = np.array([at(p) for p in poly.outer])
            x1, y1 = np.clip(np.floor(points.min(0)).astype(int), 0, side)
            x2, y2 = np.clip(np.ceil(points.max(0)).astype(int) + 1, 0, side)
            if x2 <= x1 or y2 <= y1:
                continue
            mask = Image.new("L", (int(x2 - x1), int(y2 - y1)))
            m = ImageDraw.Draw(mask)
            m.polygon([tuple(p) for p in points - (x1, y1)], fill=255)
            for hole in poly.holes:
                m.polygon([(at(p)[0] - x1, at(p)[1] - y1) for p in hole], fill=0)
            image.paste(colour, (int(x1), int(y1)), mask)
            if hatch:
                lines = Image.fromarray(np.asarray(mask) * stripes[y1:y2, x1:x2])
                image.paste(PAPER, (int(x1), int(y1)), lines)
            if outline:
                for ring in (poly.outer, *poly.holes):
                    draw.line([at(p) for p in (*ring, ring[0])], fill=outline, width=width)

    for a in scene.areas:
        if a.kind in GREENS:
            fill(a.polygons, GREEN)
    for a in scene.areas:
        if a.kind.startswith("water"):
            fill(a.polygons, WATER)
    for a in scene.areas:
        if a.kind == "carriageway":
            fill(a.polygons, ROAD)
    for r in sorted(scene.roads, key=lambda r: r.width.value if r.width else 0):
        if r.level < 0 or r.kind.startswith("rail"):
            continue
        measured = r.width and r.width.provenance.source == "paris-plan-de-voirie"
        if measured:  # already drawn as a surface
            continue
        foot = r.kind in ("footway", "path", "steps", "cycleway", "pedestrian")
        w = r.width.value if r.width else 1.5 if foot else 4.0
        draw.line(
            [at(p) for p in r.line], fill=PATH if foot else ROAD, width=max(1, round(w * k)), joint="curve"
        )
    for line in scene.lines:
        if line.kind == "kerb":
            draw.line([at(p) for p in line.line], fill=KERB, width=OVER)

    top = _scale(scene)
    for b in sorted(scene.buildings, key=lambda b: b.height.value if b.height else 0):
        if b.height is None:
            fill(b.polygons, PAPER, SOFT, OVER)
            continue
        colour = _paint(b.height, top)
        if b.height.evidence in SOLID:
            fill(b.polygons, colour, PAPER, OVER)
        else:
            fill(b.polygons, colour, SOFT, OVER, hatch=True)
    veil = image.copy()
    v = ImageDraw.Draw(veil)
    for t in scene.trees:
        r = (t.crown_diameter.value if t.crown_diameter else 4) / 2 * k
        x, y = at(t.position)
        v.ellipse([x - r, y - r, x + r, y + r], fill=TREE)
    image = Image.blend(image, veil, 0.55)
    draw = ImageDraw.Draw(image)

    image = image.resize((pixels, pixels), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    k /= OVER
    font = _font(13)
    taken: list[tuple] = []
    for b in sorted(scene.buildings, key=lambda b: -_area(b)):
        if b.height is None or _area(b) < 120 or b.part_of:
            continue
        x, y = _inner(b)
        x, y = (x + size / 2) * k, (size / 2 - y) * k
        text = f"{b.height.value:.0f}"
        if b.height.range95:
            text = "{:.0f}-{:.0f}".format(*b.height.range95)
        w = draw.textlength(text, font=font)
        spot = (x - w / 2 - 3, y - 9, x + w / 2 + 3, y + 9)
        if min(spot) < 2 or max(spot) > pixels - 2:
            continue
        if any(spot[0] < o[2] and spot[2] > o[0] and spot[1] < o[3] and spot[3] > o[1] for o in taken):
            continue
        taken.append(spot)
        dark = b.height.value / top > 0.42 and b.height.evidence in SOLID
        halo = _colour(b.height.value / top) if dark else PAPER
        draw.text(
            (x, y),
            text,
            font=font,
            fill=PAPER if dark else INK,
            anchor="mm",
            stroke_width=2,
            stroke_fill=halo,
        )

    return ws.write("ground", f"{scene.id}/plan.png", _png(_frame(scene, image, top, k)))


def _frame(scene: Scene, image: Image.Image, top: float, k: float) -> Image.Image:
    """Title, scale, legend and credits around a picture."""
    pixels, height = image.size
    out = Image.new("RGB", (pixels + 48, height + 190), PAPER)
    out.paste(image, (24, 64))
    d = ImageDraw.Draw(out)
    c = scene.center
    d.text((24, 18), f"{c.lat:.5f}, {c.lon:.5f}", font=_font(24), fill=INK)
    note = (
        f"{scene.size_m[0]:.0f} x {scene.size_m[1]:.0f} m    {len(scene.buildings)} buildings    north is up"
    )
    d.text((pixels + 24, 26), note, font=_font(16), fill=SOFT, anchor="ra")
    y = height + 82
    d.text((24, y), "Height above ground, m", font=_font(14), fill=SOFT)
    for i in range(240):
        d.line([(24 + i, y + 22), (24 + i, y + 36)], fill=_colour(i / 239))
    for i in range(5):
        d.text((24 + i * 60, y + 40), f"{top * i / 4:.0f}", font=_font(13), fill=SOFT, anchor="ma")
    x = 320
    for label, style in (
        ("recorded or measured", 0),
        ("derived from floors or records", 1),
        ("assumed, 95 % range", 3),
        ("unknown", 2),
    ):
        d.rectangle(
            [x, y + 21, x + 26, y + 37], fill={2: PAPER, 3: ASSUMED}.get(style, _colour(0.5)), outline=SOFT
        )
        if style in (1, 3):
            for j in range(0, 26, 6):
                d.line([(x + j, y + 36), (x + min(j + 14, 25), y + 22)], fill=PAPER, width=2)
        d.text((x + 34, y + 21), label, font=_font(14), fill=INK)
        x += 52 + d.textlength(label, font=_font(14))
    bar = 50 * k
    d.line([(pixels + 24 - bar, y + 30), (pixels + 24, y + 30)], fill=INK, width=3)
    d.text((pixels + 24, y + 6), "50 m", font=_font(14), fill=INK, anchor="ra")
    credit = "Data: " + "; ".join(
        dict.fromkeys(x.attribution.split(" provided")[0] for x in scene.licenses if x.attribution)
    )
    lines, small = [""], _font(12)
    for word in credit.split():
        if d.textlength(f"{lines[-1]} {word}", font=small) > pixels:
            lines.append("")
        lines[-1] = f"{lines[-1]} {word}".strip()
    for i, text in enumerate(lines[:3]):
        d.text((24, height + 138 + 15 * i), text, font=small, fill=SOFT)
    return out


def oblique(scene: Scene, workspace: Workspace | None = None, pixels: int = 1600, heading: float = 25) -> str:
    """The surface grid, or plain blocks where there is none, seen from above at a slant. True proportions."""
    ws = workspace or Workspace()
    size = scene.size_m[0]
    laser = scene.surface is not None and scene.surface.native_step <= 2
    step = 0.5 if size <= 600 else max(1.0, size / 1300)  # finer than a pixel is memory for nothing
    n = int(size / step)
    axis = -size / 2 + step * (np.arange(n) + 0.5)
    gx, gy = np.meshgrid(axis, axis)
    ground = _grid(scene, "terrain", ws, gx, gy)
    z = _grid(scene, "surface", ws, gx, gy) if laser else ground.copy()
    tint = np.zeros((n, n, 3), np.float32)
    tint[:] = GROUND
    top = _scale(scene)

    import shapely

    from .local import shape_of

    for b in scene.buildings:
        if b.height is None:
            continue
        x, y = np.array([p for q in b.polygons for p in q.outer]).T
        c = slice(max(0, int((x.min() + size / 2) / step)), max(0, int((x.max() + size / 2) / step) + 1))
        r = slice(max(0, int((y.min() + size / 2) / step)), max(0, int((y.max() + size / 2) / step) + 1))
        if not gx[r, c].size:
            continue
        shape = shape_of(b.polygons)
        shapely.prepare(shape)
        inside = shapely.contains_xy(shape, gx[r, c], gy[r, c])
        tint[r, c][inside] = _paint(b.height, top)
        if not laser:
            z[r, c][inside] = np.maximum(z[r, c][inside], (b.ground_z or 0) + b.height.value)
    if laser:
        from scipy.ndimage import distance_transform_edt

        # Outlines sit up to a metre or two off the walls; the rim takes the colour of its building.
        bare = (tint == GROUND).all(-1)
        far, near = distance_transform_edt(bare, return_indices=True)
        high = bare & (z - ground > 2.5)
        rim = high & (far * step < 2.5)
        tint[rim] = tint[near[0][rim], near[1][rim]]
        tint[high & ~rim] = TREE
    z = np.where(np.isfinite(z), z, np.nanmin(z))

    # Light from the north-west, plus darkening in hollows.
    dy, dx = np.gradient(z, step)
    norm = np.sqrt(1 + dx**2 + dy**2)
    light = (0.5 * dx - 0.5 * dy + 0.707) / norm
    shade = 0.55 + 0.45 * np.clip(light / 0.707, 0, 1.35)

    # Parallel projection from 45 degrees up, drawn as vertical columns from back to front.
    a = math.radians(heading)
    ca, sa = math.cos(a), math.sin(a)
    side = gx * ca - gy * sa
    away = gx * sa + gy * ca
    scale = pixels / (size * (abs(ca) + abs(sa)))
    lift = math.sin(math.radians(45))
    u = (side * scale + pixels / 2).ravel()
    v0 = -away * scale * lift
    v = (v0 - z * scale * lift).ravel()
    foot = (v0 - (np.nanmin(ground) - 1) * scale * lift).ravel()
    tall = int(foot.max() - v.min()) + 40
    v, foot = v - v.min() + 20, foot - v.min() + 20
    order = np.argsort(-away.ravel(), kind="stable")
    colours = np.clip(tint.reshape(-1, 3) * shade.reshape(-1, 1), 0, 255).astype(np.uint8)
    wall = np.clip(tint.reshape(-1, 3) * 0.62, 0, 255).astype(np.uint8)
    canvas = np.empty((tall, pixels, 3), np.uint8)
    canvas[:] = PAPER
    width = math.ceil(step * scale * 1.45)
    cap = max(1, math.ceil(step * scale * lift * 1.45))
    for i in order:
        x, y, f = int(u[i]), int(v[i]), int(foot[i])
        x2 = min(pixels, x + width)
        if x < 0 or x >= pixels:
            continue
        canvas[y + cap : f, x:x2] = wall[i]
        canvas[y : y + cap, x:x2] = colours[i]
    return ws.write("ground", f"{scene.id}/oblique.png", _png(Image.fromarray(canvas)))


def _grid(scene: Scene, which: str, ws: Workspace, gx, gy) -> np.ndarray:
    from scipy.ndimage import map_coordinates

    r = getattr(scene, which)
    if r is None:
        return np.zeros(gx.shape)
    z = np.load(ws.path(r.path))
    return map_coordinates(z, [(gy - r.y0) / r.step, (gx - r.x0) / r.step], order=1, mode="nearest").astype(
        float
    )


def _area(b) -> float:
    total = 0.0
    for p in b.polygons:
        x, y = np.array(p.outer).T
        total += abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2
    return total


def _inner(b) -> tuple[float, float]:
    from .local import shape_of

    p = shape_of(b.polygons).representative_point()
    return p.x, p.y


def _png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "PNG", optimize=True)
    return buffer.getvalue()
