"""A street as one 3D file: surveyed blocks, and before each wall the photograph that was taken of it.

Nothing is stretched to fit. A photograph hangs at the scale it was measured with, its pavement line on the ground,
cut along its own roof line or where
the wall ends. Where it and the laser disagree, the difference is stated in centimetres; beyond `APART`
the wall stays plain. So does every wall that nobody photographed: nothing is invented for it.
"""

from __future__ import annotations

import hashlib
import io
import math
import re
import time
from dataclasses import asdict, dataclass
from functools import lru_cache, partial

import numpy as np

from agentmap.core import AgentMapError, Evidence, Workspace, time_left

from .geo import Geo
from .pieces import why_plain
from .scene import Fact, Material, Model, Node

MARGIN = 0.04  # of a front's width, that its picture shows on either side
BELOW = 1.0  # metres of pavement in the picture, if the camera stood as high as assumed
OFF = 0.6  # metres a wall may lie off the plane of its photograph
AHEAD = 0.02  # metres that the photograph hangs before the wall
APART = 1.2  # metres between the roof edge in the photograph and in the laser before it is another house
FAR = 2.5  # the same where eaves seen from below explain it
DEEP = 4.0  # metres under the roof edge in which sky is looked for, beside a gable or over a lower part
COVERED = (
    0.2  # share of the ground floor behind hedges, trees or lorries: more, and it is no picture of the front
)
EAVES = 1.2  # metres that eaves may stand out from a wall; from a near camera they then seem much higher
SUSPECT = 0.25  # share of a street's photographs that may fail before none of them is trusted
SHORTEST = 40.0  # metres of street worth fetching more fronts for
COVERING = 0.35  # seconds per metre of street that looking for passers-by takes
FITTING = 0.35  # the part of it that comes before the first stretch of ground is drawn
PAVING = 0.8  # seconds per metre of street that its ground takes
PER_METRE, AFTERWARDS = 0.75, 65  # seconds that fronts take per metre of street, and what comes after them
PASSING = 3.0  # metres above the pavement in which passers-by are looked for with less certainty
STANDING = 5.0  # and up to which whole people and number plates are; faces are looked for everywhere
SPOILT = 0.3  # share of a photograph that may be covered before it is no picture of the front
BEYOND = 8.0  # metres of street past a piece whose panoramas help to lay it
STEEPEST = 2.0  # metres that a roof may rise in half a metre, a mansard included
BEHIND = (0.5, 1.0, 1.5, 2.5, 4.0)  # metres behind the wall where the laser surface is read
LAST = 50  # seconds that have to be left for roofs and the file when passers-by are looked for
LIGHT = "The photographs carry the light of their day and are marked unlit. What stood before a house is in its picture."

COVER = "Faces, heads and number plates that a program found in the photographs are covered. It misses some."


@dataclass
class Placed:
    """One front and what became of its photograph. Heights are above the pavement at the wall."""

    number: int
    side: str
    building: str | None
    width_m: float
    plain: str = ""  # why the wall stays plain; empty where the photograph hangs
    wall_m2: float = 0.0
    edge_photo_m: float | None = None  # roof edge in the photograph
    edge_laser_m: float | None = None  # laser surface half a metre behind the wall
    misfit_cm: int | None = None  # the first less the second
    eaves_m: float | None = (
        None  # how far eaves would stand out if they, and not a wrong scale, made the misfit
    )
    foot_cm: int | None = (
        None  # that the pavement line lay above where the photograph was supposed to have it
    )
    aside_cm: int = 0  # moved to the right so that it meets the pictures next to it
    seam_cm: int | None = None  # what is still doubled (+) or missing (-) at the worse of its measured seams
    foot_seen: bool = True  # False: hidden, taken from the other pictures of the drive
    scale_measured: bool | None = None
    covered: int = 0  # places in the photograph covered as faces, heads or number plates
    pictures: tuple[str, ...] = ()


def street(scene, fronts, ws: Workspace | None = None) -> tuple[Model, list[Placed]]:
    """`scene` from `agentmap.ground.survey`, `fronts` from `agentmap.street.fronts`, both of the same place."""
    from PIL import Image

    from agentmap.finds.blur import release
    from agentmap.ground import blocks

    ws = ws or Workspace()
    model = blocks.model(scene, ws)
    model.name = fronts.street or "street"
    model.root.extra["photographs"] = LIGHT
    built = next((n for n in model.root.children if n.name == "buildings"), None)
    houses = {n.extra["id"]: n for n in built.children} if built else {}
    outlines = {b.id: b for b in scene.buildings}
    views = {}
    for v in fronts.views:
        if m := re.match(r"(\d{3})-\d", v.path.rsplit("/", 1)[-1]):
            views.setdefault(int(m[1]), []).append(v)
    ground, laser = blocks._Ground(scene, ws), _Laser(scene, ws)
    files = {f.number: ws.path(f.preview) for f in fronts.fronts if f.preview}

    @lru_cache(2)  # opened when needed: all photographs of a long street together take half a gigabyte
    def photo_of(n: int, covered: bool = True) -> np.ndarray:
        with Image.open(files[n]) as im:
            photo = np.asarray(im.convert("RGB"))
        return _known(ws, photo)[0] if covered else photo

    feet = _feet(
        (f.number, photo_of(f.number, False), f.metres_per_pixel) for f in fronts.fronts if f.preview
    )

    hung, out, ready = Node("fronts", kind="fronts"), [], {}
    for f in fronts.fronts:
        p = Placed(f.number, f.side, f.building, f.width_m, scale_measured=f.scale_measured)
        out.append(p)
        house = houses.get(f.building)
        if house is None:
            p.plain = "its building is not in the survey"
        elif not f.preview:
            p.plain = why_plain(fronts.gaps, f.number)
        elif f.empty_parts:
            p.plain = "part of it was not photographed"
        elif f.doubt:
            p.plain = f.doubt
        elif (f.hidden or 0) > COVERED:
            p.plain = f"trees or vehicles hide {f.hidden:.0%} of its ground floor"
        if p.plain:
            if house is not None:
                house.extra["front"] = f"no photograph: {p.plain}"
            continue
        photo, (foot, p.foot_seen) = photo_of(f.number, False), feet[f.number]
        p.foot_cm = round(100 * (foot - BELOW))
        wall = _Wall(f, model.frame, ground)
        behind = laser.behind(wall)
        if behind is None and not f.scale_measured:
            p.plain = "neither a laser survey nor the pictures themselves confirm its scale"
            house.extra["front"] = f"photograph left out: {p.plain}"
            continue
        if behind is not None:
            p.edge_laser_m = round(float(behind[0]), 2)
        edge, line = _roofline(photo, f.metres_per_pixel, foot, p.edge_laser_m)
        p.edge_photo_m = round(edge, 2)
        if behind is not None:
            p.misfit_cm = round(100 * (p.edge_photo_m - p.edge_laser_m))
            p.eaves_m = _eaves(views.get(f.number, []), edge, p.edge_laser_m, foot)
            if abs(p.misfit_cm) > 100 * (FAR if p.eaves_m else APART):
                p.plain = (
                    f"the roof edge is at {edge:.1f} m in the photograph and at {behind[0]:.1f} m in the laser "
                    "survey, so it shows something else as well, or at a wrong size"
                )
                house.extra["front"] = f"photograph left out: {p.plain}"
                continue
        ready[f.number] = f, p, house, wall, behind, edge, line, foot
    checked = [p for p in out if p.misfit_cm is not None]
    wrong = sum(abs(p.misfit_cm) > 100 * FAR for p in checked)
    if len(checked) >= 8 and wrong > SUSPECT * len(checked):
        # Heights can agree by chance: a picture that lies some metres along the street shows half of the next house.
        for _, p, house, *_ in ready.values():
            p.plain = (
                f"{wrong} of the {len(checked)} photographs in this street show other heights than the laser survey, so "
                "all of them may lie some metres aside"
            )
            house.extra["front"] = f"photograph left out: {p.plain}"
        ready = {}
    try:
        for n, (f, p, *_, foot) in ready.items():
            photo = photo_of(n, False)
            done = _known(ws, photo)
            if done is None and time_left() < LAST:
                p.plain = "no time was left to look for passers-by in its photograph"
            else:
                done = done or _cover(ws, photo, f.metres_per_pixel, foot)
                p.covered = done[1]
                if (done[0] != photo).any(2).mean() > SPOILT:
                    p.plain = "most of it had to be covered, because something stands close before the camera"
            if p.plain:
                ready[n][2].extra["front"] = f"photograph left out: {p.plain}"
        ready = {n: x for n, x in ready.items() if not x[1].plain}
    except AgentMapError as e:  # a file made to be passed on carries no picture that was not looked through
        for _, p, house, *_ in ready.values():
            p.plain = f"passers-by in its photograph could not be looked for: {e}"
            house.extra["front"] = f"photograph left out: {p.plain}"
        ready = {}
    finally:
        release()  # half a gigabyte, which the rest of the work needs
    moved = _aside({n: (x[3], partial(photo_of, n), x[0].metres_per_pixel, x[7]) for n, x in ready.items()})
    for n, (f, p, house, wall, behind, edge, line, foot) in ready.items():
        photo = photo_of(n)
        shift, p.seam_cm = moved[n]
        p.aside_cm = round(100 * shift)
        wall.picture = wall.picture + wall.along * shift
        if behind is not None:
            _lean(house, outlines[f.building], wall, behind)
        # A roof edge above the roof behind it is a gable or parapet that stands free, unless eaves explain it.
        # Otherwise what rises above the wall is the roof with its dormers, further back than the wall, and not to be
        # drawn upright on it.
        free = behind is not None and p.eaves_m is None and edge - np.median(behind[1:3]) > 1.0
        geo = _panel(house, wall, photo, f.metres_per_pixel, foot, line, None if free else 0.4)
        if geo is None:
            p.plain = "no wall of the surveyed building lies where the photograph was taken of"
            house.extra["front"] = p.plain
            continue
        name = f"front_{f.number:03d}"
        used = views.get(f.number, [])
        for v in used:
            model.sources[v.id] = v.provenance
        p.pictures = tuple(v.id for v in used)
        size = photo.shape[1] * f.metres_per_pixel, photo.shape[0] * f.metres_per_pixel
        geo = geo.material(name)
        p.wall_m2 = round(sum(_area(q) for q in geo.parts.values()), 1)
        model.paint(Material(name, (1, 1, 1), 1.0, texture=photo, size=size, unlit=True, pictures=p.pictures))
        model.materials[name].pack()
        about = {k: v for k, v in asdict(p).items() if v not in (None, "", ()) and k != "pictures"}
        about |= {"captured": f.captured, "license": f.license, "doubt": f.doubt}
        about["share_alike"] = any(v.provenance.license.share_alike for v in used)
        about["credit"] = "; ".join(dict.fromkeys(v.provenance.license.attribution or "" for v in used))
        hung.add(
            Node(
                f"{name} [{f.building}]",
                geo,
                kind="front",
                collide=False,
                fact=Fact(
                    Evidence.MEASURED if f.scale_measured else Evidence.DERIVED,
                    p.pictures,
                    "photograph at its own scale"
                    + ("" if f.scale_measured else ", which rests on the camera's recorded position"),
                ),
                extra={k: v for k, v in about.items() if v is not None},
            )
        )
        house.extra["front"] = name
    model.root.add(hung)
    return model, out


def _cover(ws: Workspace, photo: np.ndarray, per_pixel: float, foot: float) -> tuple[np.ndarray, int]:
    """The photograph without the faces and number plates that a program finds, and how many places it covered."""
    from PIL import Image

    from agentmap.finds.blur import Below, blur

    row, people = (max(0, round(len(photo) - (foot + up) / per_pixel)) for up in (PASSING, STANDING))
    done = blur(
        Image.fromarray(photo), panorama=False, careful=True, below=Below(row=row, people_from=people)
    )
    out, count = np.asarray(done.picture), done.faces + done.plates
    where, packed = (out != photo).any(2), io.BytesIO()
    np.savez_compressed(packed, where=np.packbits(where), colours=out[where], count=count)
    ws.write("forge", _covers(photo), packed.getvalue())
    return out, count


def _known(ws: Workspace, photo: np.ndarray) -> tuple[np.ndarray, int] | None:
    """What `_cover` gave for this photograph in an earlier call."""
    try:
        with np.load(ws.path(f"files/forge/{_covers(photo)}")) as z:
            where = np.unpackbits(z["where"], count=photo.shape[0] * photo.shape[1]).astype(bool)
            out = photo.copy()
            out[where.reshape(photo.shape[:2])] = z["colours"]
            return out, int(z["count"])
    except (OSError, ValueError, KeyError):
        return None


def _covers(photo: np.ndarray) -> str:
    from agentmap.finds.blur import VERSION_CAREFUL

    seal = hashlib.sha256(f"{VERSION_CAREFUL} {PASSING} {STANDING} {photo.shape}".encode() + photo.tobytes())
    return f"covers/{seal.hexdigest()[:20]}.npz"


def credits(model: Model, placed: list[Placed]) -> str:
    """Which photograph is on which wall, whose it is and under what licence, as plain text."""
    lines = [f"{model.name}: photographs on the walls", LIGHT, COVER, ""]
    shared = False
    for p in placed:
        head = f"front {p.number}, {p.side}, {p.width_m} m wide, building {p.building}"
        if p.plain:
            lines.append(f"{head}: plain; {p.plain}")
            continue
        off = (
            "roof edge not checked" if p.misfit_cm is None else f"roof edge {p.misfit_cm:+d} cm to the laser"
        )
        if p.eaves_m and p.misfit_cm > 100:
            off += f" (eaves {p.eaves_m} m deep would explain it, or a scale that is too large)"
        off += f", moved {p.aside_cm:+d} cm aside" if p.aside_cm else ""
        lines.append(f"{head}: {off}" + ("" if p.scale_measured else ", scale not measured"))
        for k in p.pictures:
            s = model.sources[k]
            shared |= s.license.share_alike
            day = f"{s.captured_at:%Y-%m-%d}" if s.captured_at else "date unknown"
            lines.append(
                f"    {s.license.attribution or s.source}, {s.license.id}, {day}, {s.url or s.source_id}"
            )
    used = {k for p in placed for k in p.pictures}
    if ground := sorted(
        {k for m in model.materials.values() if m.name.startswith("paving") for k in m.pictures}
    ):
        lines += ["", "On the ground of the street:"]
        for s in (model.sources[k] for k in ground):
            shared |= s.license.share_alike
            day = f"{s.captured_at:%Y-%m-%d}" if s.captured_at else "date unknown"
            lines.append(
                f"    {s.license.attribution or s.source}, {s.license.id}, {day}, {s.url or s.source_id}"
            )
        used |= set(ground)
    if shared:
        lines.insert(
            3, "SHARE-ALIKE: some photographs ask that work made from them carries the same licence."
        )
    lines += ["", "Blocks, streets, terrain and trees:"]
    rest = (s for k, s in model.sources.items() if k not in used)
    lines += sorted({f"    {s.license.attribution or s.source}, {s.license.id}" for s in rest})
    return "\n".join(lines) + "\n"


class _Wall:
    """The plane that a front was photographed on, in the scene's metres."""

    def __init__(self, f, frame, ground):
        h = math.radians(f.facing)
        self.inward = np.array([math.sin(h), math.cos(h)])
        self.along = np.array([self.inward[1], -self.inward[0]])  # to the right of who looks at it
        self.middle = np.array(frame.to_local(f.at)[:2])
        self.width = f.width_m
        self.left = self.middle - self.along * f.width_m / 2
        self.right = self.middle + self.along * f.width_m / 2
        self.picture = self.left - self.along * f.width_m * MARGIN  # its left edge
        self.ground = ground
        self.foot = self.pavement(self.middle[None])[0]

    def pavement(self, xy: np.ndarray) -> np.ndarray:
        return self.ground.at(xy - self.inward)


class _Laser:
    def __init__(self, scene, ws):
        s = self.surface = scene.surface if scene.surface and scene.surface.native_step <= 1 else None
        self.grid = np.load(ws.path(s.path)) if s else None

    def behind(self, wall: _Wall) -> np.ndarray | None:
        """Median height above the pavement at each distance `BEHIND` the wall."""
        if self.grid is None:
            return None
        s, out = self.surface, []
        side = wall.along * np.linspace(-0.4, 0.4, 13)[:, None] * wall.width
        for d in BEHIND:
            # Two rows, so that it matters less how the grid happens to lie to the wall.
            q = np.vstack([wall.middle + wall.inward * (d + off) + side for off in (0, 0.25)])
            c, r = np.round((q - (s.x0, s.y0)) / s.step).astype(int).T
            ok = (c >= 0) & (r >= 0) & (c < self.grid.shape[1]) & (r < self.grid.shape[0])
            z = self.grid[r[ok], c[ok]]
            if not np.isfinite(z).any():
                return None
            out.append(float(np.nanmedian(z)) - wall.foot)
        for k in (1, 0):  # no roof rises like this: the nearer reading still fell on the street
            if out[k + 1] - out[k] > STEEPEST:
                out[k] = out[k + 1]
        return np.array(out)


def _eaves(views, seen: float, true: float, foot: float) -> float | None:
    """How far a roof edge at the height `true` stands out from the wall if it appears on it at `seen`.

    None where it does not appear too high, or where no eaves are that deep.
    """
    from agentmap.street.plan import EYE

    eye = EYE - (foot - BELOW)
    away = [
        v.extra["distance_m"] + (v.extra.get("camera_moved_m") or 0) for v in views if "distance_m" in v.extra
    ]
    if not away or seen <= true or true <= eye:
        return None
    out = max(away) * (1 - (true - eye) / (seen - eye))
    return round(out, 2) if out <= EAVES else None


def _feet(photos) -> dict[int, tuple[float, bool]]:
    """From (number, picture, metres per pixel): metres from the lower edge of each picture up to where its wall meets the pavement, and whether that is seen.

    The line is sought as an edge that runs across much of the picture. One drive has one camera height, so all
    pictures together say about where, which keeps parked cars and window sills from being taken for it.
    """
    import cv2

    rows = 150  # of 2 cm
    curves = {}
    for n, photo, scale in photos:
        low = cv2.cvtColor(photo[-round(3 / scale) :], cv2.COLOR_RGB2LAB).astype(np.float32)
        low = cv2.resize(
            low, (max(20, round(low.shape[1] * scale / 0.02)), rows), interpolation=cv2.INTER_AREA
        )
        low = cv2.GaussianBlur(low, (0, 0), 1.0)
        step = np.roll(low, -2, 0) - np.roll(low, 2, 0)
        step[:3] = step[-3:] = 0
        k = low.shape[1] // 20
        cells = step[:, : k * 20].reshape(rows, k, 20, 3)
        edge = np.linalg.norm(cells.mean(2), axis=2) / (np.abs(cells[..., 0]).mean(2) + 2)
        curve = cv2.dilate(edge, np.ones((3, 1))).mean(1)[::-1]
        curves[n] = curve / max(curve[25:140].mean(), 1e-6)
    if not curves:
        return {}
    h = np.arange(rows) * 0.02
    common = cv2.GaussianBlur(np.mean(list(curves.values()), axis=0)[None], (0, 0), 4)[0]
    common[(h < 0.6) | (h > 2.7)] = 0
    usual = h[common.argmax()]
    near = np.exp(-(((h - usual) / 0.2) ** 2) / 2)
    out = {}
    for n, c in curves.items():
        k = int((c * near).argmax())
        out[n] = (float(h[k]), True) if c[k] > 1.1 else (float(usual), False)
    return out


def _aside(hung: dict) -> dict[int, tuple[float, int | None]]:
    """How far to move each picture to the right, in metres, and what then remains at its seams, in centimetres.

    Every picture shows a little of the houses beside it. Where two pictures show the same strip of wall, that says how
    they lie to each other. All seams together, and that no picture may move without need, give the shifts.
    """
    from scipy.optimize import lsq_linear

    seams = []
    for a, (left, *x) in hung.items():
        for b, (right, *y) in hung.items():
            if a != b and np.linalg.norm(left.right - right.left) < 0.4 and left.along @ right.along > 0.97:
                doubled = _seam(*x, *y, MARGIN * (left.width + right.width))
                if doubled is not None:
                    seams.append((a, b, doubled))
    names = list(hung)
    rows, want = (
        [np.eye(len(names)) / 0.5],
        [np.zeros(len(names))],
    )  # recorded positions are good to half a metre
    for a, b, d in seams:
        row = np.zeros(len(names))
        row[names.index(a)], row[names.index(b)] = 1, -1
        rows.append(row[None] / 0.07)
        want.append([d / 0.07])
    if not names:
        return {}
    room = np.array([MARGIN * hung[n][0].width for n in names])  # so far a picture still covers its wall
    move = lsq_linear(np.vstack(rows), np.concatenate(want), (-room, room)).x
    move = dict(zip(names, map(float, move), strict=True))
    out = {}
    for n in names:
        left = [round(100 * (d - move[a] + move[b])) for a, b, d in seams if n in (a, b)]
        out[n] = move[n], max(left, key=abs, default=None)
    return out


def _seam(photo_a, scale_a, foot_a, photo_b, scale_b, foot_b, both: float) -> float | None:
    """Metres of wall that two neighbouring pictures, `a` on the left, show twice. None where that is not clear."""
    import cv2

    px, low, high = 0.03, 0.3, 9.0

    def flat(photo, scale, foot):
        rows = [max(0, round(len(photo) - (h + foot) / scale)) for h in (high, low)]
        grey = cv2.cvtColor(photo[rows[0] : rows[1]], cv2.COLOR_RGB2GRAY).astype(np.float32)
        size = round(photo.shape[1] * scale / px), round((rows[1] - rows[0]) * scale / px)
        grey = cv2.resize(grey, size, interpolation=cv2.INTER_AREA)
        return (grey - cv2.GaussianBlur(grey, (0, 0), 8))[::-1]  # from the ground up

    a, b = flat(photo_a(), scale_a, foot_a), flat(photo_b(), scale_b, foot_b)
    tall = min(len(a), len(b)) - 10
    if tall < 100:
        return None
    found = []
    for k in range(8, min(a.shape[1], b.shape[1], round((both + 1.5) / px))):
        right = b[10:tall, :k]
        right = right - right.mean()
        for up in range(-10, 11, 2):
            left = a[10 + up : tall + up, -k:]
            left = left - left.mean()
            size = math.sqrt(float((left**2).sum() * (right**2).sum())) + 1e-6
            found.append((float((left * right).sum()) / size, k * px - both))
    best, at = max(found)
    second = max((q for q, x in found if abs(x - at) > 0.15), default=0.0)
    return at if best > 0.4 and best - second > 0.08 else None


def _roofline(photo, scale: float, foot: float, expected: float | None):
    """Height of the roof edge above the pavement, and that of the topmost thing in each decimetre of width."""
    import cv2
    from PIL import Image

    from agentmap.street.facades import skyline

    row, _ = skyline(Image.fromarray(photo), 1 / scale)
    tall = len(photo) * scale - foot
    edge = tall - row * scale
    small = cv2.resize(photo, None, fx=scale / 0.1, fy=scale / 0.1, interpolation=cv2.INTER_AREA).astype(
        np.float32
    )
    grey = small.mean(2)
    blue = small[..., 2] - small[..., 0]
    change = np.maximum(np.abs(np.gradient(grey, axis=0)), np.abs(np.gradient(grey, axis=1)))
    sky = (change < 8) & (((grey > 95) & (blue > 12)) | ((grey > 185) & (blue > -12)))
    # Wires do not part the sky; what hangs together with it from the top of the picture is sky, down to DEEP metres
    # under the roof edge, where bright walls begin to look like it.
    sky = cv2.morphologyEx(sky.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    sky[min(len(sky) - 1, round((row * scale + DEEP) / 0.1)) :] = 0
    _, label = cv2.connectedComponents(np.vstack([np.ones_like(sky[:1]), sky]), connectivity=4)
    solid = cv2.morphologyEx((label[1:] != 1).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    solid[-1] = 1
    line = tall - solid.argmax(0) * 0.1 - 0.1  # the last decimetre is half sky
    line = cv2.medianBlur(line.astype(np.float32)[None], 5)[0]
    return edge, line


def _lean(house: Node, b, wall: _Wall, behind: np.ndarray) -> None:
    """Give a flat lid drawn at the height of the ridge a slope down to the street, as the laser saw it there."""
    import shapely
    from shapely.ops import split

    from agentmap.ground import blocks
    from agentmap.ground.roofs import Roof, _ring

    lid = b.height.value
    if "flat lid" not in house.extra.get("roof", "") or len(b.polygons) != 1:
        return
    slope, eaves = np.polyfit(BEHIND, behind, 1)
    slope, eaves = float(np.clip(slope, 0.05, 2.5)), min(float(eaves), float(behind[0]))
    base = (
        b.ground_z or 0.0
    ) - wall.foot  # heights are above the pavement here, above b.ground_z in the block
    if eaves < 2.5 or lid + base - eaves < 0.5:
        return
    shape = shapely.Polygon(
        np.asarray(b.polygons[0].outer, float)[:, :2],
        [np.asarray(h, float)[:, :2] for h in b.polygons[0].holes],
    )
    if not shape.is_valid:
        return
    run = (lid + base - eaves) / slope
    at = wall.middle + wall.inward * run
    faces = list(split(shape, shapely.LineString([at - 200 * wall.along, at + 200 * wall.along])).geoms)
    rising = np.array([*(slope * wall.inward), wall.foot + eaves - slope * (wall.middle @ wall.inward)])
    flat = np.array([0, 0, (b.ground_z or 0.0) + lid])
    near = [(np.array(f.representative_point().coords[0]) - wall.middle) @ wall.inward < run for f in faces]
    faces = [shapely.normalize(f) for f in faces]
    planes = np.array([rising if n else flat for n in near])
    roof = Roof([[_ring(r) for r in (f.exterior, *f.interiors)] for f in faces], planes, 0.0, 0.0)
    corner = house.matrix[:2, 3]
    low = b.base if b.base >= 1 else -blocks.SINK
    paint = next(iter(house.geo.parts))
    house.geo = blocks._under(roof, corner, b.ground_z or 0.0, low).material(paint)
    house.extra["roof"] = "flat lid at the height, sloped down to the laser surface behind the street front"


def _panel(house: Node, wall: _Wall, photo, scale: float, foot: float, line: np.ndarray, above: float | None):
    """The photograph before every wall of the house that lies in its plane, cut along `line`.

    `above` is how far it may rise over the wall; None: as far as it goes.
    """
    pieces, at = [], house.matrix[:3, 3]
    for part in house.geo.parts.values():
        tri = (part.v + at)[part.f]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area = np.linalg.norm(n, axis=1)
        faces = (n[:, :2] @ -wall.inward) / np.maximum(area, 1e-9) > 0.9
        depth = np.abs((tri[..., :2] - wall.middle) @ wall.inward).max(1)
        x = (tri[..., :2] - wall.left) @ wall.along
        inside = (x.max(1) > 0.05) & (x.min(1) < wall.width - 0.05)
        for t in tri[faces & (depth < OFF) & inside & (area > 0.01)]:
            pieces.append(t)
    if not pieces:
        return None
    # Triangles that share a foot are one wall: take each stretch of outline once, with the wall's top above it.
    stretches: dict[tuple, list] = {}
    for t in pieces:
        x = (t[:, :2] - wall.picture) @ wall.along
        a, b = t[x.argmin(), :2], t[x.argmax(), :2]
        stretches.setdefault((*a.round(2), *b.round(2)), []).append(t)
    out, wide = [], photo.shape[1] * scale
    for ends, tris in stretches.items():
        a, b = np.array(ends[:2]), np.array(ends[2:])
        xa, xb = (a - wall.picture) @ wall.along, (b - wall.picture) @ wall.along
        a, b = (a + (b - a) * np.clip((q - xa) / (xb - xa), 0, 1) for q in (0.0, wide))
        xa, xb = max(xa, 0.0), min(xb, wide)
        cuts = np.unique(np.r_[xa, np.arange(math.ceil(xa / 0.1), math.floor(xb / 0.1) + 1) * 0.1, xb])
        xy = a + (b - a) * ((cuts - xa) / (xb - xa))[:, None] - wall.inward * AHEAD
        low = wall.pavement(xy) - wall.foot
        top = line[np.clip((cuts / 0.1).astype(int), 0, len(line) - 1)]
        corners = np.vstack(tris)
        roof = np.interp(
            cuts, *_upper((corners[:, :2] - wall.picture) @ wall.along, corners[:, 2] - wall.foot)
        )
        if above is not None:
            top = np.minimum(top, roof + above)
        top = np.maximum(top, low + 0.1)
        keep = _simple(np.column_stack([cuts, low, top]))
        xy, cuts, low, top = xy[keep], cuts[keep], low[keep], top[keep]
        k = len(cuts)
        v = np.vstack([np.column_stack([xy, low + wall.foot]), np.column_stack([xy, top + wall.foot])])
        uv = np.vstack([np.column_stack([cuts, low + foot]), np.column_stack([cuts, top + foot])])
        i = np.arange(k - 1)
        f = np.vstack([np.column_stack([i, i + 1, i + k + 1]), np.column_stack([i, i + k + 1, i + k])])
        out.append(Geo.of("photo", v, f, uv))
    return Geo.join(out)


def _upper(x: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The highest corner at each place along a wall."""
    at = np.unique(x.round(2))
    return at, np.array([z[np.abs(x - a) < 0.02].max() for a in at])


def _simple(p: np.ndarray, off: float = 0.06) -> np.ndarray:
    """Which rows of `p` to keep so that straight lines between them stay within `off` of the others."""
    keep, todo = {0, len(p) - 1}, [(0, len(p) - 1)]
    while todo:
        i, j = todo.pop()
        if j - i < 2:
            continue
        t = ((p[i + 1 : j, 0] - p[i, 0]) / max(p[j, 0] - p[i, 0], 1e-9))[:, None]
        miss = np.abs(p[i + 1 : j, 1:] - (p[i, 1:] + t * (p[j, 1:] - p[i, 1:]))).max(1)
        if miss.max() > off:
            k = i + 1 + int(miss.argmax())
            keep.add(k)
            todo += [(i, k), (k, j)]
    return np.array(sorted(keep))


def _area(part) -> float:
    t = part.v[part.f]
    return float(np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2)


def save(
    model: Model, placed: list[Placed], ws: Workspace | None = None, name: str = "street"
) -> tuple[str, str]:
    """Writes `name`.glb and `name`.credits.txt. Returns their paths relative to the workspace."""
    from .glb import glb

    if not placed and not model.sources:
        raise AgentMapError("nothing to save")
    ws = ws or Workspace()
    return (
        ws.write("forge", f"{name}.glb", glb(model)),
        ws.write("forge", f"{name}.credits.txt", credits(model, placed).encode()),
    )


@dataclass
class Photographed:
    """A surveyed place with photographs on it, as one file."""

    model_glb: str
    credits: str  # text file: whose photograph is on which wall
    street: str | None
    length_m: float
    whole_m: float  # of that street inside the surveyed square
    fronts: int
    with_photo: int
    plain: dict[str, int]  # why the others are plain, and how many
    median_misfit_cm: int | None  # between roof edges in the photographs and the laser
    from_above: dict
    paving: dict  # the ground of the street from its panoramas
    share_alike: bool
    gaps: list
    placed: list[Placed]

    def said(self) -> str:
        """What is on the model and what is not, in a few lines for an agent."""
        part = (
            f" (of {self.whole_m:.0f} m in this square; the same call again adds more)"
            if self.length_m < 0.95 * self.whole_m
            else ""
        )
        out = [
            f"{self.with_photo} of {self.fronts} fronts along {self.length_m:.0f} m{part} of {self.street or 'the street'} "
            "have their photograph"
        ]
        if not self.fronts:
            out = ["No front has a photograph"]
            if any(g.what == "building fronts" for g in self.gaps):
                out[0] += (
                    f": no house stands within 30 m of the middle of {self.street or 'the street'}, "
                    "as on a wide square"
                )
        if self.plain:
            why, most = next(iter(self.plain.items()))
            others = sum(self.plain.values()) - most
            out[0] += f"; {most} are plain because {why}" + (
                f", {others} for other reasons" if others else ""
            )
            out[0] += f" (all in {self.credits})"
        if self.median_misfit_cm is not None:
            out.append(
                f"Roof edges in the photographs are {self.median_misfit_cm} cm off the laser (median): eaves seen from "
                "below read too high, and a picture's scale is good to 2 to 4 %"
            )
        if self.with_photo:
            covered = sum(p.covered for p in self.placed if not p.plain)
            out.append(
                f"Faces, heads and number plates found by a program are covered ({covered} places); it misses some, so look before you publish"
            )
        if why := self.from_above.get("why_not"):
            out.append(f"Roofs and ground plain: {why}")
        else:
            a = self.from_above
            out.append(
                f"Roofs and ground: {a['picture']}, {a.get('captured', 'date unknown')}, {a['metres_per_pixel']:g} m per pixel"
            )
        if why := self.paving.get("why_not"):
            if self.fronts:
                out.append(f"No close paving: {why}")
        else:
            p = self.paving
            out.append(
                f"{p['length_m']:.0f} m of the street's ground are {p['pictures']} panoramas laid flat, {p['off_cm']:g} cm off "
                "each other (median); left out where cars or tables stand, but rails and people leave flat traces"
            )
        out += [f"{g.what}: {g.why}" for g in self.gaps if not self.fronts and g.what != "building fronts"]
        return ". ".join(out) + "."


def photographed(
    scene, ws: Workspace | None = None, *, length_m: float | None = None, name: str | None = None
) -> Photographed:
    """One GLB of a surveyed place: the street nearest to its centre with its real fronts, roofs and ground from above.

    Without `length_m` it takes as much of that street inside the square as the time of a tool call allows. What is
    done stays in the workspace, and the next call for the same place goes on from there."""
    from agentmap.core import Gap, picture
    from agentmap.street import api

    from . import above, paving
    from .pieces import Piece, Pieces

    ws, whole, done, wrong = ws or Workspace(), 0.0, None, ""
    try:
        way, street_name = _whole_way(scene)
        whole, done = way.length, Pieces(scene, ws, way, street_name)
        rate = PER_METRE
        while True:
            to_lay = sum(p.metres for p in done.all if p.paved is None)
            metres = (time_left() - AFTERWARDS - (COVERING + PAVING) * to_lay) / (rate + COVERING + PAVING)
            if not done.all:
                metres = max(80.0, metres)
            metres = min(metres, (length_m or math.inf) - done.metres)
            worth = 1.0 if length_m or not done.all else SHORTEST
            stretch = done.next(metres) if metres >= worth else None
            if stretch is None:
                break
            began, ends = time.monotonic(), done.ends(*stretch)
            size = stretch[1] - stretch[0]
            got = api.fronts(ends[0], to=ends[1], street=street_name, length_m=size, ws=ws)
            done.add(Piece(*stretch, got))
            rate = max(PER_METRE / 2, (time.monotonic() - began) / size)
            picture.forget()  # the panoramas, before more pictures come
    except AgentMapError as e:  # roofs and ground are worth having without
        wrong = str(e)
    if done and done.all:
        fronts = done.fronts()
    else:
        fronts = api.Fronts(count=0, gaps=[Gap(what="photographs of fronts", why=wrong)])
    picture.forget()
    model, placed = street(scene, fronts, ws)
    picture.forget()
    laid = above.lay(model, scene, ws)
    for look in model.materials.values():
        look.pack()
    model.root.extra["from_above"] = above.facts(laid)
    picture.forget()
    paved = paving.Paved(why_not="no panoramas along this street")
    if done and done.all:
        for piece in done.all:
            if piece.paved is None and piece.fronts.fronts and time_left() > FITTING * piece.metres + 50:
                _pave(model, scene, ws, done, piece, street_name)
        paved = done.lay(model)
    model.root.extra["paving"] = {k: v for k, v in vars(paved).items() if k != "keys"}
    glb, text = save(model, placed, ws, name or scene.id)
    why: dict[str, int] = {}
    for p in placed:
        if p.plain:
            short = (
                "its roof edge does not fit the laser survey"
                if p.plain.startswith("the roof edge")
                else p.plain
            )
            why[short] = why.get(short, 0) + 1
    off = [abs(p.misfit_cm) for p in placed if not p.plain and p.misfit_cm is not None]
    return Photographed(
        model_glb=glb,
        credits=text,
        street=fronts.street,
        length_m=min(done.metres, whole) if done else 0.0,
        whole_m=whole,
        fronts=len(placed),
        with_photo=sum(not p.plain for p in placed),
        plain=dict(sorted(why.items(), key=lambda x: -x[1])),
        median_misfit_cm=round(float(np.median(off))) if off else None,
        from_above=above.facts(laid),
        paving=model.root.extra["paving"],
        share_alike=any(s.license.share_alike for s in model.sources.values()),
        gaps=list(fronts.gaps),
        placed=placed,
    )


def _pave(model: Model, scene, ws, done, piece, street_name: str) -> None:
    """Lays the ground of one piece flat and keeps it with the piece, unless time or a service ran out."""
    from . import paving

    had = set(model.sources)
    wider = max(piece.first - BEYOND, 0), min(piece.last + BEYOND, done.line.length)
    only = [done.line.interpolate(d).coords[0] for d in (piece.first, piece.last)]
    try:
        piece.paved = paving.along(
            model, scene, ws, done.ends(*wider), street_name, wider[1] - wider[0], only
        )
    except AgentMapError as e:
        piece.paved = paving.Paved(why_not=str(e))
        return  # not kept: the next call tries again
    piece.sources = {k: model.sources[k] for k in piece.paved.keys}
    for k in set(model.sources) - had:
        del model.sources[k]
    for group in [n for n in model.root.children if n.name == "paving"]:
        model.root.children.remove(group)
        piece.tiles = [(model.materials.pop(n.name), n) for n in group.children]
        for look, _ in piece.tiles:
            look.pack()
    if not piece.paved.cut:
        done.keep(piece)


def _whole_way(scene):
    """The named street nearest to the centre of the scene, inside the scene: its line in local metres, and its name.

    The same scene gives the same line in the same direction, so pieces of it can be counted from its start."""
    import shapely

    from agentmap.street.place import joined

    ways: dict[str, list] = {}
    for r in scene.roads:
        if r.name and r.level == 0 and len(r.line) > 1 and not r.kind.startswith("rail"):
            ways.setdefault(r.name, []).append(shapely.LineString([q[:2] for q in r.line]))
    if not ways:
        raise AgentMapError("no named street in the surveyed place")
    here = shapely.Point(0, 0)
    name = min(ways, key=lambda k: (min(w.distance(here) for w in ways[k]), k))
    # Not simply the nearest piece: a square is mapped as several, and the nearest may be a few metres to a corner.
    pieces = sorted(
        ways[name], key=lambda w: (-w.length, *w.coords)
    )  # long ones find each other before a stub does
    chains = [shapely.LineString(c) for c in joined([np.asarray(w.coords) for w in pieces])]
    line = min(chains, key=lambda w: w.distance(here) - 0.2 * w.length)
    half = 0.49 * scene.size_m[0]
    line = line.intersection(shapely.box(-half, -half, half, half))
    return min(getattr(line, "geoms", [line]), key=lambda w: w.distance(here)), name


def _stretch(scene, length_m: float):
    """Both ends, as places, of the stretch of that street nearest to the centre of the scene, its name, and how long
    the street is inside the scene."""
    import shapely

    line, name = _whole_way(scene)
    middle = line.project(shapely.Point(0, 0))
    first = max(0.0, min(middle - length_m / 2, line.length - length_m))
    ends = (line.interpolate(d) for d in (first, min(line.length, first + length_m)))
    return [scene.frame.to_world((p.x, p.y, 0.0)) for p in ends], name, line.length
