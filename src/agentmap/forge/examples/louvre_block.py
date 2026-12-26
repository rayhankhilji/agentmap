"""The block facing the Louvre colonnade, between rue de Rivoli and place du Louvre, Paris (48.8606, 2.3408).

Dimensions were read from rectified survey panoramas (about 2 cm), the plan from the cadastre, roof heights from
the national laser survey. Numbers are metres; z = 0 is 34.3 m above the national height datum.
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from agentmap.core import Evidence, Frame, LatLon, License, Projection, Provenance
from agentmap.forge.camera import Pose, Shot
from agentmap.forge.elements import (
    CORNICE,
    awning,
    console,
    drape,
    fit,
    glazing,
    guard,
    ledge,
    panel_door,
    panes,
    pediment,
    photo_face,
    railing,
    surround,
    voussoirs,
    window,
)  # fmt: skip
from agentmap.forge.facade import Element, Facade
from agentmap.forge.geo import Geo
from agentmap.forge.glb import linear
from agentmap.forge.ops import bar, box, extrude, face, sweep
from agentmap.forge.plane import Plane, rectify
from agentmap.forge.render import srgb
from agentmap.forge.scene import Fact, Material, Model, Node, at
from agentmap.forge.shape import mitres, moulding, opening

NW, NE, SE, S, SW = (-2.109, 83.581), (26.15, 69.69), (26.38, 35.52), (16.16, 32.32), (-15.871, 43.294)
STORE = "https://panoramax-storage-public-fast.s3.gra.perf.cloud.ovh.net/main-pictures"
LUMINANCE = np.array([0.2126, 0.7152, 0.0722])
STONE_SIZE = (6.4, 3.545)
COURT = [(1.25, 50.44), (18.18, 44.56), (20.8, 52.09), (22.89, 58.07), (6.52, 66.06), (4.27, 59.35)]
STONE = (0.82, 0.74, 0.68)
BASE, GROUND, TOP = 0.3, 0.7, 19.5
PANEL = 0.36
ROOMS = ({}, {"curtains": 0.16}, {"curtains": 0.1, "net": 0.5})  # made up; used only when asked for

ETALAB = License(id="etalab-2.0", url="https://www.etalab.gouv.fr/licence-ouverte-open-licence/",
                 attribution="Ville de Paris / Immergis; IGN", commercial=True, derivatives=True)  # fmt: skip
PANORAMAS = (
    "14b6c42e-0bb8-4eda-9b65-abeb5bb9395d",
    "ca74b4d7-5689-4182-98f4-b3e4a53fc024",
    "b756d677-4386-464f-8130-f17ca3cf53ac",
    "7e3da65a-6bbe-4064-a9a6-a8e1c12f59c2",
)
PHOTOS = tuple(id[:4] for id in PANORAMAS)
VIEWS = (
    "19a5d5bc-1c43-4cd8-ab81-af634a8f4bdd",
    "f2235847-3067-488f-b811-f3970a90e101",
    "d9d42083-6687-4fb1-9f08-dbf89dd5d337",
    "eeaee8e8-6ef3-4295-a6b5-09d68243ca3d",
)
# Red and blue over green (linear) of the wall in those views, with the granite road in the same picture taken as
# (1.03, 0.95). The panoramas show the wall in blue shade and read 1.04 to 1.12 and 0.78 to 0.86 without a reference.
TINTS = ((1.22, 0.84), (1.28, 0.81), (1.18, 0.87), (1.31, 0.80))
TINT = tuple(float(x) for x in np.median(TINTS, 0))
SOURCES = {
    **{
        id[:4]: Provenance(
            source="panoramax",
            source_id=id,
            license=ETALAB,
            url=f"https://api.panoramax.xyz/#focus=pic&pic={id}",
        )
        for id in PANORAMAS + VIEWS
    },
    "cadastre": Provenance(source="ign-parcellaire-express", url="https://data.geopf.fr", license=ETALAB),
    "laser": Provenance(source="ign-lidar-hd", url="https://data.geopf.fr", license=ETALAB),
}
MEASURED = Fact(Evidence.MEASURED, (*PHOTOS, "cadastre"), "read from rectified panoramas", 0.03)
ASSUMED = Fact(Evidence.ASSUMED, (), "not visible from the street")

ASSUMED_ROOM = Fact(Evidence.ASSUMED, (), "curtains as usual; which window has them is made up")
SLAB = moulding(
    ("line", 0.06, 0), ("line", 0, 0.1), ("line", 0.03, 0), ("cyma", 0.05, 0.1), ("line", 0, 0.05)
)
CORONA = moulding(("line", 0.05, 0), ("ovolo", 0.08, 0.1), ("line", 0.02, 0), ("line", 0, 0.12), ("cyma", 0.1, 0.12),
                  ("line", 0, 0.03))  # fmt: skip
COVE = moulding(("line", 0.01, 0), ("cavetto", 0.12, 0.25), ("line", 0, 0.02))
STRING = moulding(("cavetto", 0.06, 0.06), ("line", 0.02, 0), ("line", 0, 0.05), ("line", -0.02, 0.02))
IMPOST = moulding(
    ("cavetto", 0.03, 0.05), ("line", 0.02, 0), ("line", 0, 0.05), ("line", 0.02, 0), ("line", 0, 0.03)
)


def noble_window(shutters: str | None = "folded", **room) -> Element:
    """First floor: tall casements with a transom, eared surround, frieze and a deep hood."""
    o = opening(1.56, 3.42)
    return window(1.56, 3.42, rows=(2.42,), reveal=0.3, frame=0.07, bars=0.07, shutters=shutters, name="window_noble", **room).plus(
        surround(o, 0.24, 0.05, ears=(0.05, 0.42), bead=0.035, material="stone_trim"),
        ledge(2.04, fit(COVE, 0.13, 0.27), "stone_trim", 0.05, 3.62),
        ledge(2.3, fit(CORNICE, 0.24, 0.36), "stone_dark", 0.18, 3.89),
        bar(-1.4, 1.4, 4.25, 4.265, 0, 0.44, "zinc", "-z"),
    )  # fmt: skip


def second_window(shutters: str | None = "folded", **room) -> Element:
    o = opening(1.32, 2.62)
    return window(
        1.32, 2.62, reveal=0.28, shutters=shutters, meeting=0.13, name="window_second", **room
    ).plus(
        surround(o, 0.2, 0.05, ears=(0.03, 0.3), bead=0.03, material="stone_trim"),
        guard(1.48, 0.44, 0.09),
        bar(-0.6, 0.6, 2.42, 2.58, -0.24, -0.2, "frame"),
    )


def attic_window(shutters: str | None = "folded", **room) -> Element:
    o = opening(1.27, 2.1)
    return window(1.27, 2.1, reveal=0.25, meeting=0.13, shutters=shutters, name="window_attic", **room).plus(
        surround(o, 0.2, 0.04, bead=0.03, material="stone_trim"),
        bar(-0.58, 0.58, 1.76, 2.05, -0.2, -0.16, "stone"),
    )


def arcade(width: float = 2.9, spring: float = 4.42) -> Geo:
    """The archivolt of a ground floor bay, from the pavement up."""
    return voussoirs(width, spring, 0.36, 0.07, material="stone_dark")


def carriage_door() -> Element:
    return panel_door(2.9, 5.87, "round", reveal=0.4, leaf_height=3.7, fanlight="panes", name="carriage_door",
                      panels=((0.07, 0.36), (0.42, 0.95))).plus(arcade())  # fmt: skip


def cafe_bay() -> Element:
    """An arch with a white half-round window over a dark shop front."""
    o = opening(2.9, 5.87, "round")
    top = opening(2.9, 1.45, "round")
    white = glazing(
        top, panes(top, (-0.72, 0, 0.72), (), 0.06, 0.09, 0.13, 0.06), -0.28, "frame", "glass", 0.07
    )
    rails = [bar(-0.72, 0.72, y, y + 0.03, -0.16, -0.13, "iron") for y in (0.24, 0.49, 0.74)]
    low = [bar(-1.45, 1.45, 3.62, 4.42, -0.35, -0.2, "shopfront"), face(opening(2.9, 3.62), "glass", z=-0.33)]
    low += [bar(x - 0.05, x + 0.05, 0, 3.62, -0.33, -0.25, "shopfront") for x in (-1.4, -0.55, 0.55, 1.4)]
    low += [bar(-1.45, 1.45, y, y + h, -0.33, -0.25, "shopfront") for y, h in ((0, 0.45), (2.4, 0.1))]
    return Element("cafe_bay", Geo.join([white.move(0, 4.42), *(r.move(0, 4.42) for r in rails), *low, arcade()]),
                   "shopfront", o, 0.36)  # fmt: skip


def shop_bay() -> Element:
    """An arch glazed over its full height, with a sign band and grey joinery."""
    o = opening(2.9, 5.87, "round")
    top = opening(2.9, 1.45, "round")
    parts = [
        glazing(
            top, panes(top, (-0.72, 0, 0.72), (), 0.05, 0.05, None, 0.05), -0.3, "shopfront", "glass", 0.07
        ).move(0, 4.42)
    ]
    low = opening(2.9, 3.1)
    parts.append(
        glazing(
            low, panes(low, (-0.45, 0.45), (2.0,), 0.08, 0.09, None, 0.5), -0.34, "shopfront", "glass", 0.08
        )
    )
    parts += [bar(-1.45, 1.45, 3.1, 4.42, -0.35, -0.22, "shopfront")]
    return Element("shop_bay", Geo.join(parts), "shopfront", o, 0.36)


def rivoli_window(rich: bool, **room) -> Element:
    """Rue de Rivoli: consoles and triangular pediments on the first floor, carved heads above the second."""
    if rich:
        o = opening(1.4, 3.1)
        side = [console(0.25, 0.75, 0.16, material="stone_dark").move(x, 3.95, 0.02) for x in (-1.08, 1.08)]
        return window(1.4, 3.1, rows=(2.2,), reveal=0.3, shutters="folded", frame=0.07, name="window_rivoli_noble", **room).plus(
            surround(o, 0.28, 0.06, ears=(0.05, 0.35), bead=0.04, material="stone_trim"), *side,
            bar(-0.95, 0.95, 3.4, 3.95, 0, 0.05, "stone", "-z"),
            ledge(2.4, fit(CORNICE, 0.3, 0.2), "stone_dark", 0.05, 3.95),
            pediment(2.75, 0.52, fit(CORNICE, 0.33, 0.14), "stone_dark", 0.06).move(0, 4.17),
        )  # fmt: skip
    o = opening(1.35, 2.5)
    mask = Geo.join(
        [
            box((0.42, 0.45, 0.16), "stone", (0, 3.0, 0.02), "-z"),
            box((1.3, 0.22, 0.09), "stone", (0, 2.95, 0), "-z"),
        ]
    )
    return window(1.35, 2.5, reveal=0.3, shutters="folded", name="window_rivoli_second", **room).plus(
        surround(o, 0.26, 0.05, bead=0.04, material="stone_trim"), guard(1.5, 0.36, 0.09), mask
    )


def rails(street: np.ndarray, side: int, bays: int, w: float, v: float, height: float) -> list[Node]:
    """One side's balcony rail, from corner to corner of the balcony: equal modules and a closing panel."""
    corners = street + mitres(street, False) * w
    plane = Plane.between(corners[side], corners[side + 1], v)
    step = (plane.length - PANEL) / bays
    module = railing(step, height, 0.145, panel="rings", panel_width=PANEL)
    end = railing(PANEL, height, 1.0, panel="rings", panel_width=PANEL)
    out = [Node("railing", module, plane.matrix @ at(k * step), kind="railing", up="y") for k in range(bays)]
    return [*out, Node("railing_end", end, plane.matrix @ at(bays * step), kind="railing", up="y")]


def street_front(
    plane: Plane, name: str, centres: np.ndarray, rivoli: bool = False, curtains: bool = False
) -> Facade:
    """Everything between the corners of one street side, except its ground floor and the mouldings all around."""
    f = Facade.box(plane.length, TOP, "stone", name, BASE, MEASURED)
    if rivoli:
        floors = (
            (partial(rivoli_window, True), 8.2),
            (partial(rivoli_window, False), 13.2),
            (attic_window, 16.7),
        )
    else:
        floors = ((noble_window, 7.95), (second_window, 13.17), (attic_window, 16.7))
    for level, (make, v) in enumerate(floors):
        rooms = ROOMS if curtains else ROOMS[:1]
        for k, room in enumerate(rooms):
            f.place(make(**room), centres[(2 * np.arange(len(centres)) + level) % len(rooms) == k], v)
    step = float(np.diff(centres).mean())
    small, big = (
        console(0.24, 0.24, 0.13, material="stone_dark"),
        console(0.52, 0.52, 0.2, material="stone_dark"),
    )
    for geo, gap, v, w, label in (
        (big, step / 7, 7.63, 0.0, "console"),
        (small, step / 12, 16.6, 0.0, "modillion"),
    ):
        count = int((plane.length - 0.3) / gap)
        first = (plane.length - (count - 1) * gap) / 2
        for k in range(count):
            f.nodes.append(
                Node(label, geo, at(first + k * gap, v, w), kind="ornament", up="y", collide=False)
            )
    return f


def dormer() -> Geo:
    """Zinc-roofed dormer with a small pediment; front face at w = 0, its body runs back into the roof."""
    w, h, back = 1.52, 1.95, -2.2
    o = opening(0.96, 1.78)
    front = Geo.join([
        extrude([(-w / 2, 0), (w / 2, 0), (w / 2, h), (-w / 2, h)], -0.14, 0, "frame",
                [np.array([[-0.48, 0.001], [0.48, 0.001], [0.48, 1.78], [-0.48, 1.78]])]),
        glazing(o, panes(o, 2, (), 0.06, 0.05, 0.12, 0.12), -0.12),
    ])  # fmt: skip
    cheeks = [bar(s * w / 2 - 0.03, s * w / 2 + 0.03, 0, h, back, -0.14, "zinc") for s in (-1, 1)]
    roof = [
        (-w / 2 - 0.12, h + 0.02),
        (w / 2 + 0.12, h + 0.02),
        (w / 2 + 0.12, h + 0.24),
        (0, h + 0.54),
        (-w / 2 - 0.12, h + 0.24),
    ]
    lid = extrude(roof, back, 0.1, "zinc_dark")
    inner = [(-w / 2 + 0.05, h + 0.2), (w / 2 - 0.05, h + 0.2), (0, h + 0.42)]
    return Geo.join(
        [
            front,
            *cheeks,
            lid,
            sweep(inner, [(0, 0.1), (0, 0.14), (0.04, 0.14), (0.04, 0.1)], "zinc_dark", True),
        ]
    )


def chimney(length: float, height: float, thick: float = 0.55, pots: int = 7) -> Geo:
    """A Parisian wall stack: x along the stack, standing on z = 0, with clay pots."""
    from agentmap.forge.ops import lathe

    pot = lathe([(0.11, 0), (0.13, 0.05), (0.1, 0.1), (0.09, 0.42), (0.11, 0.45), (0.0, 0.45)], "clay", 10)
    xs = np.linspace(-length / 2 + 0.3, length / 2 - 0.3, pots)
    return Geo.join([box((length, thick, height), "render", skip="-z"),
                     box((length + 0.12, thick + 0.12, 0.14), "render", (0, 0, height)),
                     *(pot.move(x, 0, height + 0.14) for x in xs)])  # fmt: skip


# Where the survey car stood: position, heading, pitch, roll, solved jointly from the four pictures (about 2 cm).
CAMERAS = {
    "14b6": ((-23.819, 62.190, 2.364), 15.495, 1.410, -1.346),
    "ca74": ((-27.131, 64.770, 2.221), 194.985, 0.104, 2.810),
    "b756": ((-19.925, 76.292, 2.481), 13.975, 0.952, -1.880),
    "7e3d": ((-28.349, 47.869, 2.202), 16.857, 1.356, -2.171),
}


def shots(folder) -> dict[str, Shot]:
    """The survey panoramas used here, from `<folder>/<id>*.jpg` (Panoramax, 12288 x 6144)."""
    out = {}
    for key, (position, *angles) in CAMERAS.items():
        for path in Path(folder).glob(f"{key}*.jpg"):
            pose = Pose(position, *angles, 12288, 6144, Projection.EQUIRECTANGULAR)
            if path.stat().st_size > 2e6:
                out[key] = Shot(pose, path, key)
    return out


def stone() -> Material:
    """The limestone of the west front, made from the four panoramas by `measure_stone`."""
    fact = Fact(
        Evidence.DERIVED,
        PHOTOS,
        "photos evened out; tint from four street views against the grey of the road, red over green 1.18 to 1.31; "
        "brightness assumed from what is usual for limestone",
    )
    file = Path(__file__).with_name("louvre_stone.jpg")
    return Material(
        "stone",
        STONE,
        0.88,
        texture=file,
        size=STONE_SIZE,
        fact=fact,
        pictures=PHOTOS + tuple(id[:4] for id in VIEWS),
    )


def ashlar_stone(ppm: float = 114) -> Material:
    """That limestone laid in courses. Joints were read at 14.68, 13.87, 11.88, 11.26, 10.51 and 9.78 m between the
    windows of the west front, about 0.76 m apart; the drawn ones are evenly spaced and miss them by up to 0.2 m."""
    from PIL import Image

    from agentmap.forge.material import ashlar

    skin = stone()
    skin.texture = np.asarray(Image.open(skin.texture).convert("RGB"))
    out = ashlar(skin=skin, course=0.76, block=1.5, joint=0.006, size=(9.0, 6.08), ppm=ppm, name="stone")
    return replace(out, normal=None, orm=None, roughness=0.88)


# Linear colour of the stone against the wall between the windows, median of five bays in four panoramas, after
# dividing by the shade the model itself gives there. Part of it may still be light rather than dirt.
WEATHERED = {"stone_trim": (0.84, 0.82, 0.80), "stone_dark": (0.70, 0.61, 0.54)}


def weathered() -> list[Material]:
    """The same stone where rain and soot stain it: window surrounds; and hoods, consoles, cornices, arches."""
    table, wall, out = np.array(linear(np.arange(256) / 255)), ashlar_stone(ppm=57), []
    for name, share in WEATHERED.items():
        image = (srgb(table[wall.texture] * share) * 255 + 0.5).astype(np.uint8)
        color = tuple(float(x) for x in srgb(np.array(linear(wall.color)) * share))
        out.append(replace(wall, name=name, texture=image, color=color))
    return out


def measure_stone(photos: dict[str, Shot]) -> Material:
    """Read the stone between the second floor windows: what all views agree on, light removed, made to repeat."""
    from agentmap.forge.material import clean_patch, from_patch

    west = Plane.between(NW, SW)
    order = [photos[k] for k in ("ca74", "14b6", "b756", "7e3d") if k in photos]
    seen = [rectify(s, west, (12.6, 27.8), (11.95, 16.35), 110) for s in order]
    patch = clean_patch(seen, 110, like=(6.1, 1.7, 7.6, 3.6), sources=tuple(s.id for s in order))
    made = from_patch(patch, name="stone", kind="limestone", size=(6.4, 3.5), texel=160)
    light = np.array(linear(np.arange(256) / 255))[made.texture]
    mean = light.mean((0, 1))
    want = np.array([TINT[0], 1, TINT[1]])
    want *= (mean @ LUMINANCE) / (want @ LUMINANCE)
    image = (srgb(light * want / mean) * 255 + 0.5).astype(np.uint8)
    return replace(made, texture=image, color=tuple(float(x) for x in srgb(want)))


def fetch(folder) -> Path:
    """Download the four panoramas (about 6 MB each, once) for the shop windows and signs."""
    from agentmap.core.http import download

    folder = Path(folder)
    for id in PANORAMAS:
        path = folder / f"{id}.jpg"
        if not path.exists():
            folder.mkdir(parents=True, exist_ok=True)
            download(f"{STORE}/{id[:2]}/{id[2:4]}/{id[4:6]}/{id[6:8]}/{id[9:]}.jpg", path)
    return folder


def exposure(shot: Shot, plane: Plane) -> np.ndarray:
    """Gain that brings this wall's limestone in the photo to the reflectance assumed for it (`STONE`)."""
    wall = rectify(shot, plane, (18.7, 20.3), (13.6, 15.6), 30)
    table = np.array(linear(np.arange(256) / 255))
    return np.array(linear(STONE)) / np.median(table[wall].reshape(-1, 3), 0)


def brighten(image: np.ndarray, gain) -> np.ndarray:
    table = np.array(linear(np.arange(256) / 255))
    return (srgb(table[image] * np.asarray(gain)) * 255 + 0.5).astype(np.uint8)


def build(photos: dict[str, Shot] | None = None, curtains: bool = False) -> Model:
    """`curtains` dresses the windows. Which window has them is made up, so it is off unless asked for."""
    west, south = Plane.between(NW, SW), Plane.between(SW, S)
    east, north = Plane.between(S, SE), Plane.between(NE, NW)
    wc = 21.35 + 3.737 * np.arange(-5, 6)
    sc = 2.4 + 3.67 * np.arange(9)
    ec = np.array([1.95, 5.4, 8.85])
    nc = np.array([2.0, 5.0, 7.95, 10.9, 13.85, 16.8, 19.7, 22.6, 25.75, 29.1])

    root = Node("louvre_block", fact=MEASURED)
    walls = {}
    for plane, name, centres, rivoli in ((west, "west_front", wc, False), (south, "south_front", sc, False),
                                         (east, "south_east_front", ec, False), (north, "rivoli_front", nc, True)):  # fmt: skip
        walls[name] = street_front(plane, name, centres, rivoli, curtains)
    w = walls["west_front"]
    skins = []
    for k, view in ((0, "b756"), (1, "14b6"), (2, "14b6"), (4, "b756"), (5, "b756"), (6, "14b6")):
        bay = shop_bay()
        if photos and view in photos:
            shot = photos[view]
            gain = exposure(shot, west)
            name = f"shop_{k}"
            skin, look = drape(
                bay.geo, [shot], west, name, u=wc[k], v=GROUND, w=-0.12, gain=gain, roughness=0.35
            )
            skins.append(look)
            bay = replace(bay, geo=skin)
        w.place(bay.plus(arcade()), wc[k], GROUND)
    w.place(carriage_door(), wc[[3, 7]], GROUND)
    w.place(cafe_bay(), wc[8:], GROUND)
    w.add(awning(11.0, 1.38, 0.8, 0.41).move(36.4, 4.42, 0.02), "awning", "awning")
    s = walls["south_front"]
    s.place(cafe_bay(), sc, GROUND)
    for a, b in ((0.9, 11.3), (11.4, 21.8), (21.9, 29.4)):
        s.add(awning(b - a, 1.38, 0.8, 0.41).move((a + b) / 2, 4.42, 0.02), "awning", "awning")
    # Impost bands between the arches, broken by each opening.
    for f, centres, length in ((w, wc, west.length), (s, sc, south.length)):
        edges = np.concatenate([[0], np.ravel([(c - 1.45, c + 1.45) for c in centres]), [length]]).reshape(
            -1, 2
        )
        for a, b in edges:
            f.add(
                ledge(b - a - 0.02, IMPOST, "stone_dark", 0.0, 4.97).move((a + b) / 2),
                "impost",
                "ornament",
                collide=False,
            )
    e = walls["south_east_front"]
    e.cut([(0.35, GROUND), (10.4, GROUND), (10.4, 7.0), (0.35, 7.0)], 0.1)
    e.add(Geo.join([
        bar(0.35, 10.4, 4.9, 5.2, -0.1, 0.06, "shopfront_red"),
        glazing([(0.35, 5.2), (10.4, 5.2), (10.4, 7.0), (0.35, 7.0)],
                [np.array([[x, 5.5], [x + 0.62, 5.5], [x + 0.62, 6.8], [x, 6.8]]) for x in np.arange(0.7, 9.9, 0.8)],
                -0.1, "shopfront_red", "glass", 0.12),
        glazing([(0.35, GROUND), (10.4, GROUND), (10.4, 4.9), (0.35, 4.9)],
                [np.array([[x, 1.2], [x + 1.2, 1.2], [x + 1.2, 3.8], [x, 3.8]]) for x in np.arange(0.6, 9.2, 1.4)],
                -0.1, "shopfront", "glass", 0.1),
    ]), "shopfront", "shopfront")  # fmt: skip
    e.add(awning(9.9, 1.8, 0.9, 0.35, "awning_red").move(5.4, 4.85, 0.08), "awning", "awning")
    r = walls["rivoli_front"]
    for a, b, lo, hi, mat in ((0.1, 6.0, 0.95, 7.05, "shopfront"), (6.1, 12.4, 0.95, 7.05, "shopfront"),
                              (12.6, 24.1, 0.95, 5.0, "shopfront_white"), (24.6, 30.3, 0.9, 6.6, "shopfront"),
                              (12.9, 17.7, 5.25, 7.05, "shopfront"), (18.6, 23.5, 5.25, 7.05, "shopfront")):  # fmt: skip
        o = np.array([[a, lo], [b, lo], [b, hi], [a, hi]])
        n = max(2, round((b - a) / 1.5))
        tall = hi - lo > 4
        glass = panes(o, n, (3.6, 5.1) if tall else (), 0.12, 0.12, None, 0.2)
        r.place(
            Element("shopfront", glazing(o, glass, -0.25, mat, "glass", 0.12), "shopfront", o, 0.25), 0.0, 0.0
        )
    for f, plane in zip(walls.values(), (west, south, east, north), strict=True):
        root.add(f.node(plane))

    # Mouldings that run around the street sides in one piece, mitred at the corners.
    street = np.array([NE, NW, SW, S, SE])
    for side, bays in ((0, 10), (1, 11), (2, 9), (3, 3)):
        for v, reach, h in ((7.93, 0.6, 0.95), (16.9, 0.36, 0.93), (19.87, 0.02, 1.02)):
            root.add(*rails(street, side, bays, reach, v, h))
    for name, prof, z, d in (("balcony", SLAB, 7.63, 0.56), ("main_cornice", CORONA, 16.56, 0.2),
                             ("string_course", STRING, 13.04, 0.0), ("bed_mould", IMPOST, 16.14, 0.0),
                             ("top_cornice", fit(CORNICE, 0.2, 0.36), 19.5, 0.0)):  # fmt: skip
        p = np.asarray(prof) + (d, z)
        closed = np.vstack([[0, p[0, 1]], p, [0, p[-1, 1]]]) if d else p
        root.add(
            Node(
                name,
                sweep(street, closed, "stone" if name == "string_course" else "stone_dark"),
                kind="cornice",
                collide=name == "balcony",
            )
        )
    root.add(
        Node(
            "roof_edge",
            sweep(street, [(-0.5, 19.86), (0.21, 19.86), (0.21, 19.885), (-0.5, 19.9)], "zinc"),
            kind="roof",
        )
    )

    laser = Fact(Evidence.MEASURED, ("laser", *PHOTOS), "heights from the laser surface model", 0.25)
    t = np.linspace(0, 1, 9)
    curve = np.column_stack(
        [-0.2 - 1.5 * (1 - np.cos(t * np.pi / 2)) ** 0.9, 19.9 + 3.35 * np.sin(t * np.pi / 2)]
    )
    curve = np.vstack([[0, 19.9], curve, [-3.1, 24.5], [-4.2, 25.5], [-5.3, 26.2]])
    root.add(
        Node("mansard", sweep(street, curve[::-1], "zinc", caps=False).flipped(), kind="roof", fact=laser)
    )
    inner = street - mitres(street, False) * 5.3
    root.add(Node("roof_top", face(np.vstack([inner, [SE], [NE]]), "zinc", z=26.2), kind="roof", fact=laser))
    party = Plane.between(SE, NE)
    root.add(Node("party_wall", face([(0, BASE), (party.length, BASE), (party.length, 26), (0, 26)], "render"),
                  party.matrix, kind="wall", fact=ASSUMED, up="y"))  # fmt: skip
    seam = [(float(a), float(b)) for a, b in curve[1:10]]
    d = dormer()
    for plane, centres in ((west, wc), (south, sc), (east, ec), (north, nc)):
        m = plane.matrix
        for c in centres:
            root.add(Node("dormer", d, m @ at(c, 19.95, -0.25), kind="dormer", up="y"))
        rib = Geo.of("zinc", *_strip(seam))
        for u in np.arange(0.9, plane.length - 0.8, 0.62):
            if np.abs(centres - u).min() > 0.86:
                root.add(Node("seam", rib, m @ at(u), kind="roof", up="y", collide=False))
    guess = Fact(Evidence.DERIVED, (*PHOTOS, "laser"), "position from sight lines, length estimated", 0.5)
    for plane, us in ((west, (9.95, 19.15, 23.3, 34.15)), (south, (8.6, 18.9, 23.2, 32.0)),
                      (north, (2.4, 9.3, 14.3, 19.0, 23.2))):  # fmt: skip
        for u in us:
            x, y, _ = plane.to_world([u, 0, -4.2])
            angle = np.degrees(np.arctan2(plane.direction[1], plane.direction[0])) + 90
            root.add(Node("chimney", chimney(4.2, 5.6), at(x, y, 23.0, angle), kind="chimney", fact=guess))

    model = Model("louvre_block", root, sources=SOURCES, frame=Frame(origin=LatLon(lat=48.860, lon=2.341)))
    if photos and "14b6" in photos:
        text, look = photo_face(photos["14b6"], west.to_world([30.92, 3.215, 1.41]), west.matrix[:3, 0] * 10.96,
                                np.array([0, 0, 0.4]), 130, "awning_text", roughness=0.9)  # fmt: skip
        look.texture = brighten(look.texture, exposure(photos["14b6"], west))
        root.add(Node("awning_text", text, kind="sign", fact=MEASURED, collide=False))
        skins.append(look)
    model.paint(*skins)
    return model.paint(
        ashlar_stone(), *weathered(), Material("render", (0.78, 0.71, 0.64), 0.9),
        Material("frame", (0.88, 0.87, 0.84), 0.5), Material("shutter", (0.80, 0.78, 0.72), 0.6),
        Material("glass", (0.17, 0.18, 0.18), 0.05, reflect=0.15),
        Material("curtain", (0.6, 0.59, 0.56), 0.05, reflect=0.15, fact=ASSUMED_ROOM), Material("iron", (0.10, 0.13, 0.12), 0.5),
        Material("wood", (0.38, 0.25, 0.2), 0.45), Material("shopfront", (0.25, 0.25, 0.25), 0.5),
        Material("shopfront_red", (0.36, 0.22, 0.2), 0.5), Material("shopfront_white", (0.7, 0.7, 0.68), 0.5),
        Material("awning", (0.80, 0.50, 0.32), 0.85), Material("awning_red", (0.68, 0.16, 0.2), 0.85),
        Material("zinc", (0.68, 0.69, 0.69), 0.45, 0.2), Material("zinc_dark", (0.54, 0.55, 0.55), 0.5, 0.2),
        Material("clay", (0.66, 0.4, 0.3), 0.8),
    )  # fmt: skip


def _strip(points, half: float = 0.02, lift: float = 0.045):
    """A standing seam: a thin raised rib following the roof curve in the (w, v) plane."""
    p = np.asarray(points, float)
    d = np.gradient(p, axis=0)
    n = np.column_stack([d[:, 1], -d[:, 0]]) / np.linalg.norm(d, axis=1)[:, None]
    q = p + n * lift
    v, f = [], []
    for i in range(len(p)):
        v += [
            (-half, p[i, 1], p[i, 0]),
            (-half, q[i, 1], q[i, 0]),
            (half, q[i, 1], q[i, 0]),
            (half, p[i, 1], p[i, 0]),
        ]
    for i in range(len(p) - 1):
        for k in range(3):
            a, b = i * 4 + k, i * 4 + k + 1
            f += [(a, b, b + 4), (a, b + 4, a + 4)]
    v, f = np.array(v), np.array(f)
    return v, f[:, ::-1]


def main() -> None:
    import argparse

    from agentmap.forge.glb import save_glb

    a = argparse.ArgumentParser(description="Write this block as a .glb file.")
    a.add_argument("out", nargs="?", default="louvre_block.glb")
    a.add_argument(
        "--photos", metavar="FOLDER", help="put real photos in the shop windows; downloads them to here"
    )
    a.add_argument("--curtains", action="store_true", help="dress the windows; which ones is made up")
    args = a.parse_args()
    model = build(shots(fetch(args.photos)) if args.photos else None, args.curtains)
    path = save_glb(model, args.out)
    print(f"{path}  {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
