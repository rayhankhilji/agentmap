"""The world map of coverage: where people live, and which of them have streets an agent can walk.

python -m agentmap.atlas.worldmap <atlas folder> <people folder> <report.json> <folder for the maps>

Every pixel is lit by the people who live there, in grey. The part of their streets that can be walked turns blue,
the part with only photos orange, in proportion: a place that is 5 % covered is 5 % blue. No place is enlarged.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import maximum_filter

from .left_out import LEFT_OUT, country_of
from .report import World
from .streets import GRID, OFFSET

GROUND, LAND = (13, 14, 16), (24, 26, 29)
PEOPLE, WALK, PHOTO = (150, 150, 146), (56, 189, 255), (196, 104, 44)
INK, QUIET = (239, 239, 239), (156, 156, 156)
HATCH = (74, 74, 76)
LEFT_OUT_LINE = "left out, " + "; ".join(
    f"{why}: " + ", ".join(e[0] for e in LEFT_OUT.values() if e[2] == why)
    for why in dict.fromkeys(e[2] for e in LEFT_OUT.values())
)
WIDTH = 3840
SOUTH, NORTH = -56.0, 78.0
CREDIT = {
    "panoramax": "Panoramax (Licence Ouverte 2.0, CC BY-SA 4.0)",
    "osv5m": "OpenStreetView-5M (CC BY-SA 4.0)",
    "vegbilder": "Statens vegvesen (NLOD 2.0)",
    "chania": "Municipality of Chania (CC BY 4.0)",
}


def sources(report: dict) -> str:
    return (
        f"Pictures: {', '.join(CREDIT[n] for n in report['layers'])}.  Streets: © OpenStreetMap contributors, Overture "
        f"Maps (ODbL).  People: GHS-POP R2023A, European Commission JRC.  Land: Natural Earth."
    )


def equal_earth(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Equal Earth projection (Savric, Patterson, Jenny 2018): areas are true."""
    t = np.arcsin(np.sqrt(3) / 2 * np.sin(np.radians(lat)))
    a = (1.340264, -0.081106, 0.000893, 0.003796)
    x = 2 * np.sqrt(3) * np.radians(lon) * np.cos(t)
    x /= 3 * (9 * a[3] * t**8 + 7 * a[2] * t**6 + 3 * a[1] * t**2 + a[0])
    return x, a[3] * t**9 + a[2] * t**7 + a[1] * t**3 + a[0] * t


class Canvas:
    """Land on a dark ground, in an equal-area projection."""

    head = 300

    def __init__(self, land: Path, left_out: bool):
        self.scale = WIDTH / (2 * equal_earth(np.array(180.0), np.array(0.0))[0])
        self.top = equal_earth(np.array(0.0), np.array(NORTH))[1]
        self.height = (
            int((self.top - equal_earth(np.array(0.0), np.array(SOUTH))[1]) * self.scale) + self.head + 110
        )
        self.image = Image.new("RGB", (WIDTH, self.height), GROUND)
        pen = ImageDraw.Draw(self.image)
        for feature in json.loads(land.read_text())["features"]:
            g = feature["geometry"]
            for polygon in g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]:
                ring = np.array(polygon[0])
                if ring[:, 1].max() > SOUTH:
                    pen.polygon(list(zip(*self.pixel(ring[:, 0], ring[:, 1]), strict=True)), fill=LAND)

        if left_out:
            pixels = np.asarray(self.image).copy()
            pixels[self.of_left_out() & hatch(*pixels.shape[:2])] = HATCH
            self.image = Image.fromarray(pixels)

    def of_left_out(self) -> np.ndarray:
        """Pixels that lie in a country of `left_out`."""
        lat = np.linspace(-90, 90, 20_001)
        wide, high = equal_earth(np.ones(len(lat)), lat)  # x grows in step with the longitude
        y = self.top - (np.arange(self.height) + 0.5 - self.head) / self.scale
        at = np.interp(y, high, lat)
        lon = ((np.arange(WIDTH) + 0.5 - WIDTH / 2) / self.scale)[None] / np.interp(y, high, wide)[:, None]
        on = (np.abs(lon) < 180) & (np.abs(y) < high[-1])[:, None]
        out = np.zeros(on.shape, bool)
        out[on] = country_of(lon[on], np.broadcast_to(at[:, None], on.shape)[on]) >= 0
        return out

    def pixel(self, lon, lat) -> tuple[np.ndarray, np.ndarray]:
        x, y = equal_earth(np.asarray(lon, float), np.asarray(lat, float))
        return x * self.scale + WIDTH / 2, (self.top - y) * self.scale + self.head


def hatch(height: int, width: int) -> np.ndarray:
    return (np.arange(width)[None] + np.arange(height)[:, None]) % 12 < 3


def explain(image: Image.Image, text, x: int, y: int) -> None:
    """The line of the key for countries that are left out."""
    swatch = np.where(hatch(24, 24)[..., None], np.uint8(HATCH), np.uint8(LAND))
    image.paste(Image.fromarray(swatch), (x, y - 24))
    text((x + 42, y - 1), LEFT_OUT_LINE, 24, QUIET)


def writer(image: Image.Image):
    pen = ImageDraw.Draw(image)
    file = Path(__file__).parents[3] / "web" / "fonts" / "overpass.woff2"

    def text(xy, words, size, fill, weight=400, anchor="ls") -> float:
        font = ImageFont.truetype(str(file), size)
        font.set_variation_by_axes([weight])
        pen.text(xy, words, font=font, fill=fill, anchor=anchor)
        return pen.textlength(words, font=font)

    return pen, text


def places(world: World) -> tuple[np.ndarray, np.ndarray]:
    lon = (world.square % (360 * GRID) + 0.5 + OFFSET) / GRID - 180
    return lon, 90 - (world.square // (360 * GRID) + 0.5 + OFFSET) / GRID


def coverage(world: World, land: Path, report: dict, out: Path) -> None:
    canvas = Canvas(land, bool(report["left_out"]))
    image, height, head = canvas.image, canvas.height, canvas.head
    x, y = canvas.pixel(*places(world))
    ok = (y >= head) & (y < height) & (x >= 0) & (x < WIDTH)
    at = y[ok].astype(int) * WIDTH + x[ok].astype(int)

    def pile(values: np.ndarray) -> np.ndarray:
        return np.bincount(at, values[ok], WIDTH * height).reshape(height, WIDTH)

    people = pile(world.people)
    walk, photo = (
        np.divide(pile(world.people * world.share[n]), people, out=np.zeros_like(people), where=people > 0)
        for n in ("walk", "photo")
    )
    # People are a dim grey that grows with the logarithm of their number in a pixel (about 100 square km). Coverage
    # is laid over it in colour and does not depend on how many live there: the root lifts small shares, for in
    # true proportion nothing at all would be seen outside France.
    light = np.clip((np.log10(np.maximum(people, 1)) - 2) / 4, 0, 1) * 0.6
    photo = np.where(people > 100, photo, 0) ** 0.5 * 0.55
    walk = np.where(people > 100, walk, 0) ** 0.33
    glow = (
        np.asarray(Image.fromarray((walk * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(4))) / 255
    )
    walk = np.maximum(maximum_filter(walk, 3), glow * 0.8)
    pixels = np.asarray(image, float)
    for colour, share in ((PEOPLE, light), (PHOTO, photo), (WALK, walk)):
        share = np.clip(share, 0, 1)[..., None]
        pixels = pixels * (1 - share) + np.array(colour) * share
    image = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    write(image, report)
    image.save(out, optimize=True)


def write(image: Image.Image, report: dict) -> None:
    pen, text = writer(image)
    shown, everywhere = (f"{100 * report[k]['walk']:.2f} %" for k in ("world", "everywhere"))
    end = 110 + text((80, 200), everywhere, 150, INK, 700)
    text(
        (end, 144), "of the streets around the average person's home can be walked by an agent", 48, INK, 500
    )
    more = f"{shown} if only the countries shown are counted. " if report["left_out"] else ""
    text(
        (end, 200),
        more + "Blue is drawn wider and stronger than true, or it would hardly be seen.",
        38,
        QUIET,
    )
    x, y = 80, image.height - 640
    for colour, words in (
        (WALK, "walkable: 360° panoramas along the street"),
        (PHOTO, "ordinary photos only"),
        (PEOPLE, "people live here, no picture we may use"),
    ):
        pen.ellipse((x, y - 24, x + 24, y), fill=colour)
        text((x + 42, y - 1), words, 34, INK)
        y += 54
    if report["left_out"]:
        explain(image, text, 80, image.height - 78)
    x, y = 80, image.height - 420
    rows = [c for c in report["countries"] if c["people"] > 1e6][:7]
    text((x, y), "Best covered countries", 34, INK, 600)
    for c in rows:
        y += 42
        text((x, y), c["name"], 32, QUIET)
        text((x + 420, y), f"{100 * c['walk']:.1f} %", 32, INK, anchor="rs")
    text((WIDTH / 2, image.height - 28), sources(report), 22, QUIET, anchor="ms")


def missing(world: World, land: Path, report: dict, out: Path) -> None:
    """Cities as circles: the area is the number of people who live in a square without a single picture."""
    canvas = Canvas(land, bool(report["left_out"]))
    lon, lat = places(world)
    size = int(world.city.max()) + 1
    here = world.city >= 0
    weight = np.maximum(np.bincount(world.city[here], world.people[here], size), 1e-9)
    centre = [np.bincount(world.city[here], (world.people * v)[here], size) / weight for v in (lon, lat)]
    cities = sorted(report["cities"], key=lambda c: -c["people_without_picture"])
    total = sum(c["people_without_picture"] for c in cities)
    # Circles are drawn at twice the size and scaled down, for smooth edges.
    layer = Image.new("RGBA", (WIDTH * 2, canvas.height * 2), (0, 0, 0, 0))
    pen = ImageDraw.Draw(layer)
    spots = []
    for c in cities:
        if c["people_without_picture"] < 20_000:
            break
        x, y = canvas.pixel(centre[0][c["id"]], centre[1][c["id"]])
        r = 34 * (c["people_without_picture"] / 10e6) ** 0.5
        spots.append((float(x), float(y), r))
        box = [2 * (x - r), 2 * (y - r), 2 * (x + r), 2 * (y + r)]
        pen.ellipse(box, fill=(*PHOTO, 120), outline=(*GROUND, 255), width=2)
    image = canvas.image.convert("RGBA")
    image.alpha_composite(layer.resize(image.size, Image.LANCZOS))
    image = image.convert("RGB")
    pen, text = writer(image)
    for i, (x, y, _) in enumerate(spots[:12], 1):
        text((x + 1, y + 1), str(i), 26, GROUND, 800, "mm")
        text((x, y), str(i), 26, INK, 800, "mm")
    share = 100 * total / sum(c["people"] for c in cities)
    end = text((80, 200), f"{total / 1e9:.1f} billion", 150, INK, 700)
    text((110 + end, 144), "people in cities live without a single picture we may use", 48, INK, 500)
    text(
        (110 + end, 200),
        f"in their square kilometre: {share:.0f} % of the people in the {len(cities):,} urban centres shown.",
        38,
        QUIET,
    )
    if report["left_out"]:
        explain(image, text, 80, image.height - 78)
    x, y = 80, image.height - 680
    text((x, y), "Most people without any picture, in millions", 34, INK, 600)
    for i, c in enumerate(cities[:12], 1):
        y += 42
        text((x, y), f"{i}", 32, QUIET)
        text((x + 50, y), c["name"], 32, INK)
        text((x + 620, y), f"{c['people_without_picture'] / 1e6:.1f}", 32, INK, anchor="rs")
    text((WIDTH / 2, image.height - 28), sources(report), 22, QUIET, anchor="ms")
    image.save(out, optimize=True)


FINE, FAIR = WALK, (34, 104, 176)


def today(homes, land: Path, report: dict, out: Path) -> None:
    """What is best at home: a sharp picture from above, a fair one, something else, or only 10 m (atlas/today.py)."""
    canvas = Canvas(land, True)
    image, height, head = canvas.image, canvas.height, canvas.head
    lon, lat = places(homes)
    x, y = canvas.pixel(lon, lat)
    ok = (y >= head) & (y < height) & (x >= 0) & (x < WIDTH) & homes.shown
    at = y[ok].astype(int) * WIDTH + x[ok].astype(int)

    def pile(values: np.ndarray) -> np.ndarray:
        return np.bincount(at, values[ok], WIDTH * height).reshape(height, WIDTH)

    people = pile(homes.people)
    sharp, some = homes.sure["aerial_30cm"], homes.sure["aerial_1m"]
    other = 1 - some - homes.sure["only_10m"] - homes.claim["only_10m"]
    light = np.clip((np.log10(np.maximum(people, 1)) - 2) / 4, 0, 1)
    pixels = np.asarray(image, float)
    grey = (light * 0.6)[..., None]
    pixels = pixels * (1 - grey) + np.array(PEOPLE) * grey
    for colour, share in ((PHOTO, np.maximum(other, 0)), (FAIR, some - sharp), (FINE, sharp)):
        part = np.divide(pile(homes.people * share), people, out=np.zeros_like(people), where=people > 0)
        part = (np.where(people > 1, part, 0) * (0.35 + 0.65 * light))[..., None]
        pixels = pixels * (1 - part) + np.array(colour) * part
    image = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    pen, text = writer(image)
    w, n = report["world"], report["shown"]
    end = 110 + text(
        (80, 200), f"{100 * (w['only_10m.covered'] + w['only_10m.claimed']):.0f} %", 150, INK, 700
    )
    text(
        (end, 144),
        "of all people live where an agent gets nothing for sure but a 10 m satellite picture and a map",
        48,
        INK,
        500,
    )
    text(
        (end, 200),
        f"{100 * w['only_10m.covered']:.0f} % if all that is only claimed holds; "
        f"{100 * (n['only_10m.covered'] + n['only_10m.claimed']):.0f} % for sure among the countries shown. "
        f"Of all people {100 * w['aerial_1m.covered']:.0f} % have a picture from above at 1 m or better, "
        f"{100 * w['aerial_30cm.covered']:.0f} % at 30 cm; {100 * w['street_100m.covered']:.0f} % a street picture within 100 m.",
        38,
        QUIET,
    )
    twenty = [c for c in report["cities"] if c["shown"]][:20]
    size = int(homes.city.max()) + 1
    here = homes.city >= 0
    weight = np.maximum(np.bincount(homes.city[here], homes.people[here], size), 1e-9)
    centre = [np.bincount(homes.city[here], (homes.people * v)[here], size) / weight for v in (lon, lat)]
    for i, c in reversed(list(enumerate(twenty, 1))):
        cx, cy = (float(v) for v in canvas.pixel(centre[0][c["id"]], centre[1][c["id"]]))
        pen.ellipse((cx - 17, cy - 17, cx + 17, cy + 17), fill=GROUND, outline=INK, width=2)
        text((cx, cy), str(i), 20, INK, 700, "mm")
    x, y = 80, height - 1010
    for colour, words in (
        (FINE, "from above at 30 cm or better"),
        (FAIR, "from above at 1 m or better"),
        (PHOTO, "only a street picture or measured heights"),
        (PEOPLE, "nothing but 10 m"),
    ):
        pen.ellipse((x, y - 24, x + 24, y), fill=colour)
        text((x + 42, y - 1), words, 34, INK)
        y += 50
    explain(image, text, 80, height - 78)
    y = height - 770
    text((x, y), "Most people with nothing but 10 m, in millions", 34, INK, 600)
    for i, c in enumerate(twenty, 1):
        y += 32
        text((x, y), f"{i}", 26, QUIET)
        text((x + 44, y), c["name"], 26, INK)
        text((x + 520, y), f"{c['nothing'] / 1e6:.1f}", 26, INK, anchor="rs")
    text(
        (WIDTH / 2, height - 28),
        f"Areas: Agent Map's catalogue of {report['sources']} sources from above; claims also from OpenAerialMap, Maxar, Vantor, Planet.  Street pictures: "
        + ", ".join(CREDIT.values())
        + ".  People: GHS-POP R2023A, European Commission JRC.  Land: Natural Earth.",
        22,
        QUIET,
        anchor="ms",
    )
    image.save(out, optimize=True)


def main() -> None:
    atlas, people, report, out = map(Path, sys.argv[1:5])
    r = json.loads(report.read_text())
    w = World(atlas, people, Path(sys.argv[5]) if len(sys.argv) > 5 else None, public=bool(r["left_out"]))
    land = people / "raw" / "ne.geojson"
    coverage(w, land, r, out / "coverage.png")
    missing(w, land, r, out / "missing.png")


if __name__ == "__main__":
    main()
