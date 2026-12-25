"""The world map of coverage: where people live, and which of them have streets an agent can walk.

python -m agentmap.atlas.worldmap <atlas folder> <people folder> <report.json> <out.png>

Every pixel is lit by the people who live there, in grey. The part of their streets that can be walked turns blue,
the part with only photos orange, in proportion: a place that is 5 % covered is 5 % blue. No place is enlarged.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .report import World
from .streets import GRID, OFFSET

GROUND, LAND = (13, 14, 16), (24, 26, 29)
PEOPLE, WALK, PHOTO = (150, 150, 146), (72, 160, 255), (240, 112, 42)
INK, QUIET = (239, 239, 239), (156, 156, 156)
WIDTH = 3840
SOUTH, NORTH = -56.0, 78.0
SOURCES = (
    "Pictures: Panoramax contributors (Licence Ouverte 2.0, CC BY-SA 4.0).  Streets: © OpenStreetMap contributors, "
    "Overture Maps Foundation (ODbL).  People: GHS-POP R2023A, European Commission JRC.  Land: Natural Earth."
)


def equal_earth(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Equal Earth projection (Savric, Patterson, Jenny 2018): areas are true."""
    t = np.arcsin(np.sqrt(3) / 2 * np.sin(np.radians(lat)))
    a = (1.340264, -0.081106, 0.000893, 0.003796)
    x = 2 * np.sqrt(3) * np.radians(lon) * np.cos(t)
    x /= 3 * (9 * a[3] * t**8 + 7 * a[2] * t**6 + 3 * a[1] * t**2 + a[0])
    return x, a[3] * t**9 + a[2] * t**7 + a[1] * t**3 + a[0] * t


def draw(world: World, land: Path, report: dict, out: Path, title: str, note: str) -> None:
    scale = WIDTH / (2 * equal_earth(np.array(180.0), np.array(0.0))[0])
    top = equal_earth(np.array(0.0), np.array(NORTH))[1]
    head = 300
    height = int((top - equal_earth(np.array(0.0), np.array(SOUTH))[1]) * scale) + head + 110

    def pixel(lon, lat):
        x, y = equal_earth(np.asarray(lon, float), np.asarray(lat, float))
        return x * scale + WIDTH / 2, (top - y) * scale + head

    image = Image.new("RGB", (WIDTH, height), GROUND)
    pen = ImageDraw.Draw(image)
    for feature in json.loads(land.read_text())["features"]:
        g = feature["geometry"]
        for polygon in g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]:
            ring = np.array(polygon[0])
            if ring[:, 1].max() > SOUTH:
                pen.polygon(list(zip(*pixel(ring[:, 0], ring[:, 1]), strict=True)), fill=LAND)
    lon = (world.square % (360 * GRID) + 0.5 + OFFSET) / GRID - 180
    lat = 90 - (world.square // (360 * GRID) + 0.5 + OFFSET) / GRID
    x, y = pixel(lon, lat)
    ok = (y >= head) & (y < height) & (x >= 0) & (x < WIDTH)
    at = y[ok].astype(int) * WIDTH + x[ok].astype(int)

    def pile(values: np.ndarray) -> np.ndarray:
        return np.bincount(at, values[ok], WIDTH * height).reshape(height, WIDTH)

    people = pile(world.people)
    walk, photo = (
        np.divide(pile(world.people * world.share[n]), people, out=np.zeros_like(people), where=people > 0)
        for n in ("walk", "photo")
    )
    # Light grows with the logarithm of the people in a pixel (about 100 square km): 100 are seen, a million is full.
    light = np.clip((np.log10(np.maximum(people, 1)) - 2) / 4, 0, 1)[..., None]
    # Colour is lit more than grey, or the little there is could not be found; its share of a pixel stays true.
    light = light ** (1.3 - 0.8 * np.clip(walk + photo, 0, 1)[..., None])
    colour = (
        np.array(PEOPLE) * (1 - walk - photo)[..., None]
        + np.array(WALK) * walk[..., None]
        + np.array(PHOTO) * photo[..., None]
    )
    base = np.asarray(image, float)
    image = Image.fromarray(np.clip(base * (1 - light) + colour * light, 0, 255).astype(np.uint8))
    write(image, report, title, note)
    image.save(out, optimize=True)


def write(image: Image.Image, report: dict, title: str, note: str) -> None:
    pen = ImageDraw.Draw(image)
    file = Path(__file__).parents[3] / "web" / "fonts" / "overpass.woff2"

    def text(xy, words, size, fill, weight=400, anchor="ls"):
        font = ImageFont.truetype(str(file), size)
        font.set_variation_by_axes([weight])
        pen.text(xy, words, font=font, fill=fill, anchor=anchor)
        return pen.textlength(words, font=font)

    end = text((80, 200), title, 150, INK, 700)
    text((110 + end, 144), "of the streets around the average person's home", 48, INK, 500)
    text((110 + end, 200), note, 38, QUIET)
    x, y = 80, image.height - 610
    for colour, words in (
        (WALK, "walkable: 360° panoramas along the street"),
        (PHOTO, "ordinary photos only"),
        (PEOPLE, "people live here, no picture we may use"),
    ):
        pen.ellipse((x, y - 24, x + 24, y), fill=colour)
        text((x + 42, y - 1), words, 34, INK)
        y += 54
    x, y = 80, image.height - 400
    rows = [c for c in report["countries"] if c["people"] > 1e6][:7]
    text((x, y), "Best covered countries", 34, INK, 600)
    for c in rows:
        y += 42
        text((x, y), c["name"], 32, QUIET)
        text((x + 420, y), f"{100 * c['walk']:.1f} %", 32, INK, anchor="rs")
    text((WIDTH / 2, image.height - 28), SOURCES, 24, QUIET, anchor="ms")


def main() -> None:
    atlas, people, report, out = map(Path, sys.argv[1:5])
    r = json.loads(report.read_text())
    w = World(atlas, people)
    note = (
        f"can be walked by an agent, and a further {100 * r['world']['photo']:.1f} % seen in ordinary photos. "
        "Brightness is where people live."
    )
    draw(w, people / "raw" / "ne.geojson", r, out, f"{100 * r['world']['walk']:.1f} %", note)


if __name__ == "__main__":
    main()
