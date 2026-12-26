"""Which way a camera looked, for drives that recorded only positions.

Between two consecutive photos the camera moved along the road. How the picture changed tells the direction of that
movement as seen by the camera (epipolar geometry), and the positions tell it on the map. The difference is the
camera's heading. The mounting does not change within a drive, so one angle from many pairs serves all its photos.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from agentmap.core import AgentMapError, Projection, View

from . import budget
from .net import Net

BY_TRAVEL = "only the line of travel: the record gives the way to the next picture, not what a compass said"
TURNED = "the way turned sharply where it was taken and the record follows the way, so it may look elsewhere than stated"
SHARP = 50  # degrees from one picture to the next
USUAL_HFOV = 65  # of a phone, where the source does not say; the angle found depends on it only weakly
PAIRS = 10
WIDTH = 1280


def sideways(first: np.ndarray, second: np.ndarray, hfov: float) -> float | None:
    """Degrees by which the camera looks right of the way it moves, from two grey pictures; None if unclear."""
    import cv2

    h, w = first.shape
    f = w / 2 / math.tan(math.radians(hfov) / 2)
    k = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    mask = np.zeros_like(first)
    mask[: int(h * 0.85)] = 255  # below is mostly the car's own bonnet, which does not move
    sift = cv2.SIFT_create(3000)
    (ka, da), (kb, db) = (sift.detectAndCompute(im, mask) for im in (first, second))
    if da is None or db is None or min(len(ka), len(kb)) < 50:
        return None
    pairs = [m for m in cv2.BFMatcher().knnMatch(da, db, k=2) if len(m) == 2]
    good = [m for m, other in pairs if m.distance < 0.75 * other.distance]
    a = np.array([ka[m.queryIdx].pt for m in good]).reshape(-1, 2)
    b = np.array([kb[m.trainIdx].pt for m in good]).reshape(-1, 2)
    moved = np.linalg.norm(a - b, axis=1) > 2  # dirt on the windscreen, and pictures taken while standing
    a, b = a[moved], b[moved]
    if len(a) < 60:
        return None
    try:
        e, mask = cv2.findEssentialMat(a, b, k, cv2.RANSAC, 0.999, 1.5)
        if e is None or e.shape != (3, 3) or mask.mean() < 0.4:
            return None
        agreeing, r, t, _ = cv2.recoverPose(e, a, b, k, mask=mask)
    except cv2.error:  # raised for some degenerate samples
        return None
    if agreeing < 50:
        return None
    x, y, z = -(r.T @ t).ravel()
    return None if abs(y) > 0.35 else -math.degrees(math.atan2(x, z))


def _bearing(a: View, b: View) -> tuple[float, float]:
    p, q = a.camera.position, b.camera.position
    north = (q.lat - p.lat) * 111_320
    east = (q.lon - p.lon) * 111_320 * math.cos(math.radians(p.lat))
    return math.degrees(math.atan2(east, north)) % 360, math.hypot(east, north)


def _travel(run: dict[int, View], i: int) -> float | None:
    """The direction of movement at a photo, from its neighbours in the drive."""
    before, after = run.get(i - 1, run[i]), run.get(i + 1, run[i])
    heading, metres = _bearing(before, after)
    return heading if 4 < metres < 120 else None


def mounting(
    run: dict[int, View], hfov: float, read: Callable[[View], np.ndarray | None], rough: bool = False
) -> tuple[float, float, int] | None:
    """(angle right of travel, spread, pairs) of the camera in one drive, or None if the pairs disagree.

    `rough` tries more pairs and is content with fewer that agree, for blurred drives and coarse questions.
    """
    ready = [i for i in sorted(run) if i + 1 in run and 5 < _bearing(run[i], run[i + 1])[1] < 40]
    # Not where it turns: there the way from photo to photo is not the way the car points.
    ready = [
        i
        for i in ready
        if (a := _travel(run, i)) is not None
        and (b := _travel(run, i + 1)) is not None
        and abs((a - b + 180) % 360 - 180) < 12
    ]
    if len(ready) < 4:
        return None
    count = PAIRS * (3 if rough else 1)
    chosen = [ready[i] for i in np.unique(np.linspace(0, len(ready) - 1, count).astype(int))]

    def angle(i: int) -> float | None:
        a, b = read(run[i]), read(run[i + 1])
        return None if a is None or b is None or a.shape != b.shape else sideways(a, b, hfov)

    found: list[float] = []
    with ThreadPoolExecutor(4) as pool:
        for part in (chosen[0::3], chosen[1::3], chosen[2::3]) if rough else (chosen,):
            found += [x for x in pool.map(angle, part) if x is not None]
            if rough and len(found) >= 5 and _agreed(np.array(found)):
                break
    angles = np.array(found)
    if len(angles) < 4:
        return _agreed(angles) if rough else None
    middle = float(np.degrees(np.angle(np.median(np.exp(1j * np.radians(angles))))))
    off = np.abs((angles - middle + 180) % 360 - 180)
    spread = float(np.median(off)) * 1.48
    if spread < 6:
        return middle, spread, len(angles)
    return _agreed(angles) if rough else None


def _agreed(angles: np.ndarray) -> tuple[float, float, int] | None:
    """What at least three pairs and three in four of all say within 25 degrees: enough to tell ahead from back."""
    best = None
    for a in angles:
        near = np.abs((angles - a + 180) % 360 - 180) < 25
        if best is None or near.sum() > best.sum():
            best = near
    if best is None or best.sum() < 3 or best.mean() < 0.75:
        return None
    return float(np.degrees(np.angle(np.exp(1j * np.radians(angles[best])).mean()))), 15.0, int(best.sum())


def _reader(net: Net) -> Callable[[View], np.ndarray | None]:
    def read(view: View) -> np.ndarray | None:
        r = min(view.extra["renditions"], key=lambda r: abs((r["width"] or 1e9) - WIDTH))
        try:
            with Image.open(net.file(r["url"], suffix=".jpg", keep=budget.PROBE)) as im:
                return np.asarray(im.convert("L").resize((WIDTH, round(WIDTH * im.height / im.width))))
        except (AgentMapError, OSError):  # lost files are common; other pairs remain
            return None

    return read


def _measured(
    net: Net, key: str, run: dict[int, View], hfov: float, rough: bool = False
) -> tuple[float, float, int] | None:
    source = next(iter(run.values())).provenance.source
    kept = Path(net.root) / "mountings" / f"{source}-{key}{'-rough' * rough}.json"
    if kept.exists():
        return json.loads(kept.read_text())
    withheld = net.withheld
    found = mounting(run, hfov, _reader(net), rough)
    if net.withheld > withheld:  # not all pictures could be asked for now, so it is no lasting answer
        return found
    kept.parent.mkdir(parents=True, exist_ok=True)
    kept.write_text(json.dumps(found))
    return found


def _turned(v: View, heading: float, hfov: float | None, how: str, error: float) -> View:
    update = {"heading": round(heading % 360, 1), "hfov": v.camera.hfov or hfov}
    extra = {**v.extra, "heading_from": how, "heading_error_deg": round(error)}
    return v.model_copy(update={"camera": v.camera.model_copy(update=update), "extra": extra})


def aim(net: Net, views: Sequence[View], hfov_of: Callable[[str], float | None]) -> list[View]:
    """The same views; those of drives without any recorded direction get a measured one where that works.

    `extra["heading_from"]` says how it was found and `extra["heading_error_deg"]` how sure it is.
    """
    try:
        import cv2  # noqa: F401
    except ImportError:
        return list(views)
    drives: dict[str, dict[int, View]] = {}
    for v in views:
        if v.extra.get("sequence") and v.extra.get("index") is not None:
            drives.setdefault(v.extra["sequence"], {})[v.extra["index"]] = v
    silent = {
        k: r for k, r in drives.items() if len(r) >= 5 and all(v.camera.heading is None for v in r.values())
    }
    aimed: dict[str, View] = {}
    longest = sorted(silent, key=lambda k: -len(silent[k]))[:4]  # each takes some seconds the first time
    for key in longest:
        run, hfov = silent[key], hfov_of(key)
        if not (found := _measured(net, key, run, hfov or USUAL_HFOV)):
            continue
        right, spread, pairs = found
        for i, v in run.items():
            if (travel := _travel(run, i)) is not None:
                how = f"measured: direction of travel {right:+.0f} degrees, from {pairs} pairs of photos"
                # Half of it from the positions: a few metres off over the 30 m or so between neighbours.
                aimed[v.id] = _turned(v, travel + right, hfov, how, math.hypot(spread, 6))
    return [aimed.get(v.id, v) for v in views]


def _along(run: dict[int, View], i: int) -> float | None:
    """The direction of travel at a photo, from the nearest neighbours that are far enough away to tell."""
    for step in (1, 2, 3, 5, 8):
        heading, metres = _bearing(run.get(i - step, run[i]), run.get(i + step, run[i]))
        if 8 < metres < 120:
            return heading
    return None


def check(net: Net, views: Sequence[View], most: int = 12) -> list[View]:
    """The same views; those of cars whose recorded headings do not fit the way they drove get better ones.

    A phone behind a windscreen can record a compass that is off by half a turn, all along the drive. It can also
    look out of a side window. Pairs of its photos tell which. Walkers turn as they like and are left alone.
    """
    drives: dict[str, list[View]] = {}
    for v in views:
        flat = v.camera.projection == Projection.PERSPECTIVE and v.camera.heading is not None
        if flat and v.extra.get("sequence") and v.provenance.captured_at and v.extra.get("renditions"):
            drives.setdefault(v.extra["sequence"], []).append(v)
    doubtful: dict[str, tuple[dict[int, View], dict[int, float], bool]] = {}
    for key, drive in drives.items():
        if len(drive) < 6:
            continue
        drive.sort(key=lambda v: v.provenance.captured_at)
        run = dict(enumerate(drive))
        times = np.array([v.provenance.captured_at.timestamp() for v in drive])
        steps = np.array([_bearing(run[i], run[i + 1])[1] for i in range(len(run) - 1)])
        if np.median(steps / np.maximum(np.diff(times), 0.3)) < 3:  # metres per second
            continue
        ways = {i: way for i in run if (way := _along(run, i)) is not None}
        if len(ways) < 5:
            continue
        off = np.exp(1j * np.radians([run[i].camera.heading - way for i, way in ways.items()])).mean()
        steady = abs(off) > 0.8
        if not steady or abs(np.degrees(np.angle(off))) > 30:
            doubtful[key] = run, ways, steady
    try:
        import cv2  # noqa: F401

        measure = _measured
    except ImportError:

        def measure(*_):
            return None

    better: dict[str, View] = {}
    chosen = sorted(doubtful, key=lambda k: -len(doubtful[k][0]))
    hfovs = {k: next((v.camera.hfov for v in drives[k] if v.camera.hfov), USUAL_HFOV) for k in chosen}
    with ThreadPoolExecutor(4) as pool:
        found = dict(
            zip(
                chosen,
                pool.map(lambda k: measure(net, k, doubtful[k][0], hfovs[k], True), chosen[:most]),
                strict=False,
            )
        )
    for key in chosen:
        run, ways, steady = doubtful[key]
        if found.get(key):
            right, spread, pairs = found[key]
            how = f"measured: direction of travel {right:+.0f} degrees, from {pairs} pairs of photos; recorded {{}}"
            error = math.hypot(spread, 6)
        elif not steady:
            right, error = 0.0, 90.0
            how = "assumed: direction of travel, since the recorded headings jump about; recorded {}"
        else:
            continue
        for i, way in ways.items():
            v = run[i]
            better[v.id] = _turned(v, way + right, None, how.format(round(v.camera.heading)), error)
    return [better.get(v.id, v) for v in views]


def astray(drive: Sequence[View]) -> set[str]:
    """The panoramas of one drive whose recorded heading is askew to the track, by id.

    Told only where the camera moves straight on. Nothing is turned by this: cars back up, stand and are carried,
    and in six city centres a correction by the track turned more right headings than wrong ones.
    """
    run = sorted(
        (v for v in drive if v.provenance.captured_at and v.camera.heading is not None),
        key=lambda v: v.provenance.captured_at,
    )
    out = set()
    for i, v in enumerate(run):
        # The nearest pictures before and after that are far enough away to give a direction.
        ways = []
        for others, sign in ((run[max(0, i - 8) : i][::-1], 0), (run[i + 1 : i + 9], 180)):
            for o in others:
                way, metres = _bearing(o, v)
                if metres > 4:
                    ways.append((way + sign) % 360 if metres < 40 else None)
                    break
        if len(ways) < 2 or None in ways:
            continue
        before, after = ways
        if abs((after - before + 180) % 360 - 180) > 15:
            continue
        off = (v.camera.heading - before) % 90  # cameras are mounted forwards, backwards or to a side
        if 27 < off < 63:
            out.add(v.id)
    return out


def turning(drive: Sequence[View]) -> set[str]:
    """Panoramas taken where somebody on foot turned sharply, by id: no record taken from the way fits there.

    In a walk across a square in Turin the record was 96 degrees off at such a spot and right 5 m on.
    """
    run = sorted((v for v in drive if v.provenance.captured_at), key=lambda v: v.provenance.captured_at)
    out = set()
    for a, v, b in zip(run, run[1:], run[2:], strict=False):
        (come, before), (go, after) = _bearing(a, v), _bearing(v, b)
        if v.camera.heading is None or not (1 < before < 4 and 1 < after < 4):
            continue
        turn = (go - come + 180) % 360 - 180
        since = (v.camera.heading - come + 180) % 360 - 180
        # Between the way in and the way out: a compass would seldom say just that.
        if abs(turn) > SHARP and -10 < since * np.sign(turn) < abs(turn) + 10:
            out.add(v.id)
    return out


def by_travel(drive: Sequence[View]) -> bool:
    """Whether the recorded headings of a drive are only the way to the next picture, not what a compass said."""
    run = sorted((v for v in drive if v.provenance.captured_at), key=lambda v: v.provenance.captured_at)
    off = []
    for v, after in itertools.pairwise(run):
        way, metres = _bearing(v, after)
        if v.camera.heading is not None and 0.8 < metres < 40:
            off.append((v.camera.heading - way + 180) % 360 - 180)
    if len(off) < 8:
        return False
    # Of the drives looked at it is 99 % within 1.5 degrees where this is so, else at most 29 %.
    return float(np.mean([min(abs(o), 180 - abs(o)) < 1.5 for o in off])) > 0.9


def doubted(views: Sequence[View], listed: Sequence[View]) -> list[View]:
    """The same views, with a doubt noted on panoramas whose heading does not fit the track of their drive.

    Where the heading is nothing but the line of travel, `extra["heading_from"]` says so.

    `listed` are all pictures known near, for the track. A single one can be a jump of the position, so a doubt
    needs three in the drive.
    """
    full = {v.id: v for v in views}
    drives: dict[str, list[View]] = {
        v.extra["sequence"]: []
        for v in views
        if v.camera.projection == Projection.EQUIRECTANGULAR and v.extra.get("sequence")
    }
    for v in listed:
        if (key := v.extra.get("sequence")) in drives:
            drives[key].append(full.get(v.id, v))  # the full record is newer than the list
    bad = {id for run in drives.values() if len(found := astray(run)) >= 3 for id in found}
    along = {key for key, run in drives.items() if by_travel(run)}
    views = [
        v.model_copy(update={"extra": {"heading_from": BY_TRAVEL} | v.extra})
        if v.extra.get("sequence") in along and v.id in full
        else v
        for v in views
    ]
    why = (
        "the recorded heading does not fit the track of its drive, so the view may look elsewhere than stated"
    )
    whys = {id: TURNED for run in drives.values() for id in turning(run)} | dict.fromkeys(bad, why)
    return [
        v.model_copy(
            update={"extra": v.extra | {"heading_doubt": v.extra.get("heading_doubt") or whys[v.id]}}
        )
        if v.id in whys
        else v
        for v in views
    ]
