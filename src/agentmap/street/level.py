"""How a panorama really hung and which way it really faced, read from the picture and the map.

The edges of houses are upright, so the great circles they lie on all pass through the zenith: that gives the tilt.
Ledges and window rows run along the walls, whose directions the map knows: that gives the heading. The tags of
ordinary cameras are off by up to ten degrees in either, which is enough to make a straightened front a leaning one.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from agentmap.core import AgentMapError, Camera, Projection, View

from . import optics
from .net import Net
from .place import Place

VERSION = 1
WIDTH = 2048  # of the panorama it is read from
MOST_TILT = 25.0
# A large correction has to be clear: in a square in Turin the walls turned a right heading by 31 degrees at 0.36. Up to
# SMALL they are trusted, as a record that is only the line of travel is often 10 to 20 degrees off.
CLEAR, SMALL = 0.6, 20.0
BY_WALLS = "measured: the walls on the map; the record says which of the four ways along them"
MOST_TURN = 40.0  # beyond that, walls at right angles to each other could be mistaken for one another


def segments(pano: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Straight edges in a grey panorama: normals of their great circles, lengths in degrees, middle directions.

    In camera axes: right, up, forward.
    """
    import cv2

    image = Image.fromarray(pano).convert("RGB")
    level = Camera(heading=0.0, pitch=0.0, roll=0.0, projection=Projection.EQUIRECTANGULAR)
    size, fov = 560, 76.0
    f = size / 2 / math.tan(math.radians(fov / 2))
    detector = cv2.createLineSegmentDetector()
    normals, lengths, middles = [], [], []
    for yaw in range(0, 360, 60):
        rays = optics.view_rays(yaw, 18, fov, size, size)
        view = optics.reproject(image, level, rays, f * math.pi / 180)
        lines = detector.detect(cv2.cvtColor(np.asarray(view), cv2.COLOR_RGB2GRAY))[0]
        if lines is None:
            continue
        lines = lines.reshape(-1, 4)
        lines = lines[np.hypot(lines[:, 2] - lines[:, 0], lines[:, 3] - lines[:, 1]) > 22]
        m = optics.rotation(yaw, 18)

        def ray(x: np.ndarray, y: np.ndarray, m: np.ndarray = m) -> np.ndarray:
            d = (x[:, None] - size / 2) / f * m[0] + (size / 2 - y[:, None]) / f * m[1] + m[2]
            d /= np.linalg.norm(d, axis=1)[:, None]
            return d[:, [0, 2, 1]]  # east, north, up at heading 0 are right, forward, up

        a, b = ray(lines[:, 0], lines[:, 1]), ray(lines[:, 2], lines[:, 3])
        n = np.cross(a, b)
        long = np.linalg.norm(n, axis=1)
        normals.append(n / np.maximum(long, 1e-9)[:, None])
        lengths.append(np.degrees(np.arcsin(np.clip(long, 0, 1))))
        middles.append((a + b) / np.linalg.norm(a + b, axis=1)[:, None])
    if not normals:
        return np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3))
    return np.vstack(normals), np.concatenate(lengths), np.vstack(middles)


def zenith(normals: np.ndarray, lengths: np.ndarray, middles: np.ndarray) -> tuple[np.ndarray, float] | None:
    """The direction straight up in camera axes, and how much of the nearly upright edges agrees with it."""
    upright = np.abs(normals[:, 1]) < math.sin(math.radians(MOST_TILT))
    # Edges level with the camera's horizon that point up; others say little.
    n, w, at = normals[upright], np.minimum(lengths[upright], 25), middles[upright]
    if len(n) < 12:
        return None
    rng = np.random.default_rng(1)
    pick = rng.choice(len(n), (1500, 2), p=w / w.sum())
    ups = np.cross(n[pick[:, 0]], n[pick[:, 1]])
    size = np.linalg.norm(ups, axis=1)
    ups = ups[size > 0.3] / size[size > 0.3][:, None]
    ups *= np.sign(ups[:, 1:2])
    ups = ups[ups[:, 1] > math.cos(math.radians(MOST_TILT))]
    if not len(ups):
        return None
    votes = (np.exp(-((ups @ n.T) ** 2) / (2 * math.radians(0.8) ** 2)) * w).sum(1)
    up = ups[int(np.argmax(votes))]
    for reach in (2.0, 1.2, 1.2):
        near = np.abs(n @ up) < math.radians(reach)
        _, _, axes = np.linalg.svd(n[near] * np.sqrt(w[near])[:, None])
        up = axes[-1] * np.sign(axes[-1][1] or 1)
    near = np.abs(n @ up) < math.radians(1.2)
    # Edges on one side only fix the tilt towards them, but not across.
    round_ = np.degrees(np.arctan2(at[near, 0], at[near, 2])) % 180
    spread = np.abs((np.exp(2j * np.radians(round_)) * w[near]).sum()) / max(w[near].sum(), 1e-9)
    if near.sum() < 10 or spread > 0.93:
        return None
    return up, float(w[near].sum() / w.sum())


def _basis(up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    forward = np.array([0.0, 0.0, 1.0]) - up[2] * up
    forward /= np.linalg.norm(forward)
    return np.cross(up, forward), forward


def ledges(normals: np.ndarray, lengths: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Which way the level edges run, as a histogram over 0 to 180 degrees right of the camera's forward."""
    tilt = np.abs(normals @ up)
    use = (tilt > 0.17) & (tilt < 0.97)
    run = np.cross(normals[use], up)
    right, forward = _basis(up)
    angle = np.degrees(np.arctan2(run @ right, run @ forward)) % 180
    votes, _ = np.histogram(angle, bins=360, range=(0, 180), weights=np.minimum(lengths[use], 25))
    return votes


def walls(place: Place, eye: np.ndarray, reach: float = 45.0) -> np.ndarray:
    """Which way the walls around a point run on the map, by the width they take up, over 0 to 180 degrees."""
    s = place.b - place.a
    length = np.linalg.norm(s, axis=1)
    middle = (place.a + place.b) / 2
    offset = eye - middle
    away = np.linalg.norm(offset, axis=1)
    outward = np.column_stack([s[:, 1], -s[:, 0]]) / np.maximum(length, 1e-9)[:, None]
    facing = (offset * outward).sum(1) / np.maximum(away, 1e-9)
    use = np.flatnonzero((facing > 0.1) & (away < reach) & (length > 2))
    if len(use):
        use = use[place.clear(eye, np.column_stack([middle[use], np.full(len(use), 5.0)]), slack=1.5)]
    angle = np.degrees(np.arctan2(s[use, 0], s[use, 1])) % 180
    votes, _ = np.histogram(
        angle, bins=360, range=(0, 180), weights=length[use] * facing[use] / np.maximum(away[use], 4)
    )
    return votes


def _smooth(votes: np.ndarray, sigma: float) -> np.ndarray:
    d = np.minimum(np.arange(360), 360 - np.arange(360)) / 2
    kernel = np.exp(-(d**2) / (2 * sigma**2))
    return np.fft.irfft(np.fft.rfft(votes) * np.fft.rfft(kernel), 360)


def _smooth_round(votes: np.ndarray, sigma: float) -> np.ndarray:
    """The same for half degrees over the full circle."""
    d = np.minimum(np.arange(720), 720 - np.arange(720)) / 2
    return np.fft.irfft(np.fft.rfft(votes) * np.fft.rfft(np.exp(-(d**2) / (2 * sigma**2))), 720)


def turn(edges: np.ndarray, mapped: np.ndarray, heading: float) -> tuple[float, float] | None:
    """The heading at which the edges in the picture run along the walls of the map, and how clear that is, 0 to 1."""
    if edges.sum() < 60 or mapped.sum() <= 0:
        return None
    a, b = _smooth(edges, 0.8), _smooth(mapped, 1.5)
    a, b = a - a.mean(), b - b.mean()
    offsets = np.arange(-MOST_TURN, MOST_TURN + 0.25, 0.5)
    fit = np.array([(np.roll(a, round((heading + o) * 2)) * b).sum() for o in offsets])
    fit /= max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9)
    best = int(np.argmax(fit))
    others = fit[np.abs(offsets - offsets[best]) > 6]
    if fit[best] < 0.35 or abs(offsets[best]) == MOST_TURN:
        return None
    return float((heading + offsets[best]) % 360), float(fit[best] - max(others.max(), 0))


def lean(image: Image.Image) -> float | None:
    """How many degrees a flat picture is turned clockwise, by the edges that should be upright; None if unclear."""
    try:
        import cv2
    except ImportError:
        return None
    grey = np.asarray(image.convert("L").resize((800, max(1, 800 * image.height // image.width))))
    lines = cv2.createLineSegmentDetector().detect(grey)[0]
    if lines is None:
        return None
    x1, y1, x2, y2 = lines.reshape(-1, 4).T
    long = np.hypot(x2 - x1, y2 - y1)
    angle = (np.degrees(np.arctan2(x2 - x1, y1 - y2)) + 90) % 180 - 90  # clockwise from upright
    middle = np.abs((x1 + x2) / 2 - 400) < 280  # towards the edges upright lines converge
    use = (long > 30) & (np.abs(angle) < 35) & middle
    if use.sum() < 6:
        return None
    votes, _ = np.histogram(angle[use], bins=70, range=(-35, 35), weights=long[use])
    votes = np.convolve(votes, np.ones(5) / 5, "same")
    best = int(np.argmax(votes))
    if votes[best] <= 3 * votes.mean():
        return None
    return float(np.median(angle[use & (np.abs(angle - (best - 34.5)) < 3)]))


def solve(pano: np.ndarray, heading: float, mapped: np.ndarray) -> dict | None:
    """Heading, pitch and roll of a grey panorama, or None if its edges do not tell."""
    normals, lengths, middles = segments(pano)
    if len(normals) < 20 or not (found := zenith(normals, lengths, middles)):
        return None
    up, agree = found
    turned = turn(ledges(normals, lengths, up), mapped, heading)
    facing, clear = turned if turned and turned[1] > 0.05 else (heading, 0.0)
    right, forward = _basis(up)
    h = math.radians(facing)
    # Where east, north and up lie in the camera.
    axes = np.column_stack(
        [math.sin(h) * forward + math.cos(h) * right, math.cos(h) * forward - math.sin(h) * right, up]
    )
    _, pitch, roll = optics.angles(axes)
    true, *_ = optics.angles(axes)
    return {
        "heading": round(true, 2),
        "pitch": round(pitch, 2),
        "roll": round(roll, 2),
        "agree": round(agree, 2),
        "clear": round(clear, 2),
    }


def trusted(found: dict, recorded: float, small: float = SMALL) -> dict:
    """The same pose, with the recorded heading where the walls turn it far without telling clearly."""
    turned = abs((found["heading"] - recorded + 180) % 360 - 180)
    if found["clear"] >= CLEAR or turned <= small:
        return found
    return found | {"heading": round(recorded % 360, 2), "clear": 0.0}


def apply(net: Net, views: Sequence[View], place: Place, small: float = SMALL) -> dict[str, View]:
    """The panoramas among these with solved poses, by id. Those that cannot be solved are absent.

    Walls that are not clear turn the recorded heading by at most `small` degrees.
    """
    try:
        import cv2  # noqa: F401
    except ImportError:
        return {}

    def one(view: View) -> tuple[str, View | None]:
        name = view.id.replace(":", "-").replace("/", "-")
        kept = Path(net.root) / "levels" / f"{VERSION}-{name}-{view.camera.heading or 0:.0f}.json"
        if kept.exists():
            found = json.loads(kept.read_text())
        else:
            choices = view.extra.get("renditions") or [{"width": view.width, "url": view.remote_url}]
            r = min(choices, key=lambda r: abs((r["width"] or 1e9) - WIDTH))
            if not r["url"]:  # only listed so far, its full record was not asked for
                return view.id, None
            try:
                with Image.open(net.file(r["url"], suffix=".jpg")) as im:
                    im.draft("L", (WIDTH, WIDTH // 2))
                    pano = np.asarray(im.convert("L").resize((WIDTH, WIDTH // 2)))
            except (AgentMapError, OSError):
                return view.id, None
            found = solve(pano, view.camera.heading, walls(place, place.xy(view.camera.position)))
            kept.parent.mkdir(parents=True, exist_ok=True)
            kept.write_text(json.dumps(found))
        if not found:
            return view.id, None
        found = trusted(found, view.camera.heading or 0.0, small)
        camera = view.camera.model_copy(update={k: found[k] for k in ("heading", "pitch", "roll")})
        extra = view.extra | {"levelled": found, "recorded_heading": view.camera.heading}
        if found["clear"] and not view.extra.get("heading_doubt"):
            extra["heading_from"] = BY_WALLS
        return view.id, view.model_copy(update={"camera": camera, "extra": extra})

    panos = {v.id: v for v in views if v.camera.projection == Projection.EQUIRECTANGULAR}
    with ThreadPoolExecutor(4) as pool:
        return {id: v for id, v in pool.map(one, panos.values()) if v}
