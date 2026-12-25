"""What fills a picture: wall, vehicle, tree or something else, tile by tile.

Geometry cannot know about the lorry parked in front of a church. The small image model that `finds` uses (SigLIP 2,
Apache-2.0) can: every tile gets the kind whose description fits it best. Optional: it needs the `finds` extra and
fetches 95 MB once. `kinds.npz` holds the descriptions below as vectors, made by `python -m agentmap.street.seen`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

KINDS = {
    "wall": (
        "a photo of the wall of a building with windows",
        "a photo of a stone facade",
        "a photo of a church wall and door",
        "a photo of a shop front",
        "a photo of arches and columns",
        "a photo of a roof and a tower",
    ),
    "vehicle": (
        "a photo of the side of a white truck",
        "a photo of a parked van",
        "a photo of a car",
        "a photo of a bus",
        "a close-up photo of a truck door",
        "a photo of a plain metal panel of a lorry",
    ),
    "tree": ("a photo of tree leaves", "a photo of a tree", "a photo of a hedge"),
    "other": (
        "a photo of the sky",
        "a photo of clouds",
        "a photo of a road",
        "a photo of pavement and paving stones",
        "a photo of people walking",
        "a photo of a metal fence",
    ),
}
COLUMNS, ROWS = 4, 2  # over the upper five sixths; below is mostly road
_VECTORS = Path(__file__).with_name("kinds.npz")


def available() -> bool:
    from agentmap.finds import look

    return look.available()


def shares(paths: list[Path], sure: float = 0.0) -> list[dict[str, float]]:
    """For each picture, the share of its tiles that show each kind."""
    tiles = []
    for path in paths:
        with Image.open(path) as opened:
            opened.draft("RGB", (900, 900))
            image = opened.convert("RGB")
        w, h = image.width / COLUMNS, image.height * 5 / 6 / ROWS
        tiles += [
            image.crop((round(x * w), round(y * h), round((x + 1) * w), round((y + 1) * h)))
            for y in range(ROWS)
            for x in range(COLUMNS)
        ]
    if not tiles:
        return []
    found = np.array(kinds(tiles, sure)).reshape(len(paths), -1)
    return [{name: round(float((row == name).mean()), 2) for name in KINDS} for row in found]


def kinds(images: list[Image.Image], sure: float = 0.0) -> list[str]:
    """Which of KINDS each picture shows. With `sure`, anything has to fit better than "wall" by that much."""
    from agentmap.finds import look

    fits = look.embed(images) @ np.load(_VECTORS)["vectors"].astype(np.float32).T
    kind = np.repeat(np.arange(len(KINDS)), [len(v) for v in KINDS.values()])
    best = np.stack([fits[:, kind == k].max(1) for k in range(len(KINDS))], 1)
    best[:, 0] += sure
    best = best.argmax(1)
    return [list(KINDS)[k] for k in best]


if __name__ == "__main__":
    from agentmap.finds.look import encode

    made = encode([text for texts in KINDS.values() for text in texts])
    np.savez_compressed(_VECTORS, vectors=made.astype(np.float16))
