"""The car a camera rides on: where it is in the picture, so that views can leave it out.

The world moves from picture to picture, bonnet and roof do not. Their outline is an edge that lies in the same
place in every picture of a drive. Nothing is recognised and nothing is assumed about the camera.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from pydantic import BaseModel

from agentmap.core import AgentMapError, Projection, View

from . import budget
from .net import Net

SAMPLES = 12
WIDTH = 384


class Outline(BaseModel):
    """Per column of the picture, from left to right in equal steps, as shares of its height from the top."""

    bottom: list[float]  # the car begins here; 1 where there is none
    top: list[float]  # a mirror or windscreen band ends here; 0 where there is none

    def usable(self) -> tuple[float, float, float, float]:
        """Left, top, right, bottom of the largest rectangle without the car, as shares of the picture."""
        low, high = np.array(self.bottom), np.array(self.top)
        n, best = len(low), (0.0, (0.0, 0.0, 1.0, 1.0))
        for a in range(n):
            for b in range(a + 1, n + 1):
                t, u = float(high[a:b].max()), float(low[a:b].min())
                if (size := (b - a) / n * (u - t)) > best[0]:
                    best = size, (round(a / n, 3), round(t, 3), round(b / n, 3), round(u, 3))
        return best[1]

    def highest(self, left: float, right: float) -> float:
        """Where the car begins between two columns of a panorama, given as shares that may run over its edge."""
        n = len(self.bottom)
        columns = np.arange(int(np.floor(left * n)), int(np.ceil(right * n)) + 1) % n
        return min(self.bottom[c] for c in columns)


def outline(pictures: np.ndarray, pano: bool, columns: int = 48) -> Outline | None:
    """From (n, h, w) grey pictures of one drive; None if no outline stands still.

    At the top only patterned bands that reach the edge are found; a plain sun visor or a thumb is not.
    """
    import cv2

    _, h, w = pictures.shape
    smooth = np.stack([cv2.GaussianBlur(p.astype(np.float32), (3, 3), 0) for p in pictures])
    slope = smooth[:, 2:] - smooth[:, :-2]
    mean = slope.mean(0)
    still = (np.abs(mean) / (np.abs(slope).mean(0) + 1.5) > (0.75 if pano else 0.85)) & (np.abs(mean) > 5)
    joined = cv2.dilate(still.astype(np.uint8), np.ones((3, 5), np.uint8))
    count, label, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    low, high = np.full(w, h), np.zeros(w, int)
    for i in range(1, count):
        _, y, wide, tall, _ = stats[i]
        rows, cols = np.nonzero((label == i) & still)
        if wide < 0.12 * w:
            continue
        # On a straight road kerbs and lane marks keep their place too. In a flat picture, which looks ahead,
        # only the lowest part is safely the car's own.
        if y > h * (0.52 if pano else 0.8):
            np.minimum.at(low, cols, rows + 1)
        elif not pano and y + tall < h * 0.4 and rows.min() < h * 0.02:
            np.maximum.at(high, cols, rows + 1)
    if (low < h).mean() < 0.12 and not high.any():
        return None
    parts = np.array_split(np.arange(w), columns)
    return Outline(
        bottom=[round(float(low[p].min() / h), 3) for p in parts],
        top=[round(float(high[p].max() / h), 3) for p in parts],
    )


def of_drive(net: Net, drive: Sequence[View], detail: Callable[[list[View]], list[View]]) -> Outline | None:
    """The outline for a drive, found once and then remembered. `drive` are its listed pictures."""
    first = drive[0]
    kept = Path(net.root) / "cars" / f"{first.provenance.source}-{first.extra['sequence']}.json"
    if kept.exists():
        text = kept.read_text()
        return Outline.model_validate_json(text) if text != "null" else None
    if len(drive) < 8:
        return None
    ordered = sorted(drive, key=lambda v: (v.extra.get("index") or 0, str(v.provenance.captured_at)))
    chosen = [ordered[i] for i in np.linspace(0, len(ordered) - 1, SAMPLES).astype(int)]
    pano = first.camera.projection == Projection.EQUIRECTANGULAR
    size = (WIDTH, WIDTH // 2 if pano else WIDTH * 9 // 16)

    def read(view: View) -> np.ndarray | None:
        # The smallest files of a panorama are flat cuts out of it.
        files = [r for r in view.extra["renditions"] if (r["width"] or 1e5) >= (2000 if pano else 400)]
        if not files:
            return None
        smallest = min(files, key=lambda r: r["width"] or 1e5)
        try:
            with Image.open(net.file(smallest["url"], suffix=".jpg", keep=budget.PROBE)) as im:
                im.draft("L", (WIDTH * 2, WIDTH))
                return np.asarray(im.convert("L").resize(size, Image.Resampling.BOX), np.float32)
        except (AgentMapError, OSError):
            return None

    withheld = net.withheld
    try:
        full = detail(list({v.id: v for v in chosen}.values()))
    except AgentMapError:
        return None
    with ThreadPoolExecutor(6) as pool:
        pictures = [p for p in pool.map(read, full) if p is not None]
    if len(pictures) < 6 or net.withheld > withheld:
        return None
    found = outline(np.stack(pictures), pano)
    kept.parent.mkdir(parents=True, exist_ok=True)
    kept.write_text(found.model_dump_json() if found else json.dumps(None))
    return found
