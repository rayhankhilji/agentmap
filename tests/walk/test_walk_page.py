"""A made-up street, and places that have less than a street, as one page."""

import base64
import gzip
import json
import re
import subprocess
import sys

import numpy as np
import pytest

from agentmap import walk
from agentmap.core import AgentMapError, Evidence, License, Provenance, Workspace
from agentmap.forge.geo import Geo
from agentmap.forge.glb import glb
from agentmap.forge.scene import Fact, Material, Model, Node
from agentmap.ground.model import Road
from agentmap.walk.bake import File, bake

CREDITS = """Rue: photographs on the walls
front 0, left, 12.0 m wide, building a: © someone
front 1, right, 9.5 m wide, building b: plain; the nearest panorama is more than 30 m away
"""


def made(name, licence="CC-BY-SA-4.0", share=True):
    terms = License(id=licence, url="https://example.org/terms", attribution=f"© {name}", share_alike=share)
    return Provenance(source=name, url=f"https://example.org/{name}", license=terms)


def grid(half, material, n=5):
    axis = np.linspace(-half, half, n)
    x, y = (a.ravel() for a in np.meshgrid(axis, axis))
    i = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
    f = np.vstack([np.column_stack([i, i + 1, i + n + 1]), np.column_stack([i, i + n + 1, i + n])])
    v = np.column_stack([x, y, 0.01 * x])
    return Geo.of(material, v, f, v[:, :2] + half + 10)


def house(x0, x1, y0, y1, tall):
    v = np.array([[x, y, z] for z in (0, tall) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))], float)
    f = [[k, (k + 1) % 4, (k + 1) % 4 + 4] for k in range(4)]
    f += [[k, (k + 1) % 4 + 4, k + 4] for k in range(4)] + [[4, 5, 6], [4, 6, 7]]
    return Geo.of("height_measured", v, np.array(f))


def place(half=30.0, above=True, buildings=True, front=True, paving=False):
    noise = np.random.default_rng(1).integers(0, 255, (400, 400, 3), np.uint8)
    model = Model(name="Rue", root=Node(name="place"))
    model.sources["laser"] = made("laser", "etalab-2.0", False)
    ground = "ground_from_above" if above else "terrain"
    if above:
        model.sources["above:x"] = made("plane")
        fact = Fact(Evidence.OBSERVED, ("above:x",), "a picture")
        wide = 2 * half + 20
        model.paint(Material(ground, (1, 1, 1), 1.0, texture=noise, size=(wide, wide), unlit=True, fact=fact))
        model.root.extra["from_above"] = {"picture": "a flight", "captured": "2024", "metres_per_pixel": 0.2}
    else:
        model.paint(Material(ground, (0.6, 0.6, 0.6), 1.0))
    model.root.add(Node(name="terrain", kind="terrain", geo=grid(half, ground)))
    if buildings:
        model.paint(Material("height_measured", (0.8, 0.8, 0.8), 1.0))
        group = Node(name="buildings")
        model.root.add(group)
        for name, y0, y1 in (("a", 6, 16), ("b", -16, -6)):
            group.add(Node(name=name, kind="building", geo=house(-6, 6, y0, y1, 9), extra={"id": name, "height_m": 9.0}))  # fmt: skip
    if front:
        model.sources["street:0"] = made("someone")
        fact = Fact(Evidence.OBSERVED, ("street:0",), "")
        model.paint(Material("front_000", (1, 1, 1), 1.0, texture=noise, size=(12, 9), unlit=True, fact=fact))
        v = np.array([[-6, 5.98, 0], [6, 5.98, 0], [6, 5.98, 9], [-6, 5.98, 9]], float)
        wall = Geo.of("front_000", v, np.array([[0, 1, 2], [0, 2, 3]]), v[:, [0, 2]])
        extra = {"number": 0, "side": "left", "building": "a", "width_m": 12.0, "misfit_cm": 12}
        fact = Fact(Evidence.OBSERVED, ("street:0",), "")
        fronts = Node(name="fronts")
        model.root.add(fronts)
        fronts.add(Node(name="front_000 [a]", kind="front", geo=wall, extra=extra, fact=fact))  # fmt: skip
    if paving:
        model.sources["panoramax:1"] = made("driver")
        fact = Fact(Evidence.OBSERVED, ("panoramax:1",), "")
        model.paint(Material("paving_0", (1, 1, 1), 1.0, texture=noise, size=(8, 8), unlit=True, fact=fact))
        v = np.array([[-4, -4, 0.2], [4, -4, 0.2], [4, 4, 0.2], [-4, 4, 0.2]], float)
        ground = Geo.of("paving_0", v, np.array([[0, 1, 2], [0, 2, 3]]), v[:, :2] + 4)
        group = Node(name="paving", kind="paving", fact=fact)
        group.add(Node(name="paving_0", kind="street", geo=ground))
        model.root.add(group)
        model.root.extra["paving"] = {"length_m": 8.0, "pictures": 1, "off_cm": 3.1, "covered": 0.0}
    return glb(model)


def numbers(data, files, at, columns, sign=True):
    """What page.js does with a block of numbers."""
    raw = np.frombuffer(gzip.decompress(files["numbers.gz"]), "<u2", at[1], at[0]).reshape(columns, -1).T
    whole = np.cumsum(raw, axis=0, dtype=np.uint16)
    return whole.astype(np.int16) if sign else whole


@pytest.mark.parametrize("above", [True, False])
@pytest.mark.parametrize("front", [True, False])
@pytest.mark.parametrize("buildings", [True, False])
def test_every_kind_of_place_gives_a_page(above, buildings, front):
    text = walk.page(place(above=above, buildings=buildings, front=front), credits=CREDITS, title="A & B")
    assert "<title>A &amp; B</title>" in text and "{{" not in re.sub(
        r"<script>.*?</script>", "", text, flags=re.S
    )
    files = json.loads(re.search(r"STREET_FILES=(.*?)</script>", text, re.S)[1])
    assert ("ground-far" in files, "front_000-near" in files) == (above, front)


def test_the_page_asks_nobody_for_anything():
    text = walk.page(place(), credits=CREDITS)
    assert not re.search(r"<(?:script|link|img|iframe)[^>]*(?:src|href)=", text)
    assert not re.search(
        r"url\((?!data:)|@import|\bimport\s*\(|\bimport\s+[\w{*]", text.split("STREET_FILES=")[0]
    )
    page = text[text.rindex('<script type="module">') :]
    assert "fetch(" not in page and "import " not in page and "XMLHttpRequest" not in page


def test_every_source_of_the_file_is_credited_with_its_licence():
    raw = place()
    data, _ = bake(raw, credits=CREDITS)
    inside = {s["license"]["attribution"] for s in File(raw).sources.values()}
    assert inside == {"© laser", "© plane", "© someone"} == {s["credit"] for s in data["sources"]}
    assert {s["credit"]: s["share_alike"] for s in data["sources"]}["© laser"] is False
    assert data["fronts"][0]["photographs"][0]["credit"] == "© someone"
    assert data["above"]["photographs"][0]["url"] == "https://example.org/plane"
    assert data["plain"] == [dict(number=1, side="right", width_m=9.5, building="b", why="the nearest panorama is more than 30 m away")]  # fmt: skip


@pytest.mark.parametrize("half", [30.0, 400.0])
def test_shapes_stay_where_they_were(half):
    raw = place(half=half)
    data, files = bake(raw)
    assert data["step"] >= half / 32767  # wider than whole numbers of 5 mm can reach: coarser, not broken
    wall = data["layout"]["front_000"]
    xyz = numbers(data, files, wall["at"], 3) * data["step"]
    assert np.abs(xyz).max(0) == pytest.approx([6, 9, 5.98], abs=data["step"])
    ground = [v for k, v in data["layout"].items() if k.startswith("ground")]
    assert max(np.abs(numbers(data, files, x["at"], 3) * data["step"]).max() for x in ground) == pytest.approx(half, abs=0.02)  # fmt: skip
    assert data["wide"] == pytest.approx(2 * half + 20, rel=1e-3)
    assert "ground-far" in files and all(f"{k}-near" in files for k in data["tiles"])


def test_the_ground_from_panoramas_is_there_with_its_credit():
    data, files = bake(place(paving=True))
    assert data["layout"]["paving_0"]["uv"] and {"paving_0-far", "paving_0-near"} <= set(files)
    piece = data["paving"].pop("pieces")
    assert len(piece) == 1 and piece[0]["at"] == [0, 0] and piece[0]["detail"] > 0
    assert data["paving"] == {"length_m": 8.0, "pictures": 1, "off_cm": 3.1}
    assert "© driver" in {s["credit"] for s in data["sources"]}
    assert bake(place())[0]["paving"] is None


def test_a_building_is_in_the_way_and_the_street_is_not():
    data, files = bake(place())
    f = data["floor"]
    raw = np.frombuffer(gzip.decompress(files["numbers.gz"]), np.uint8, f["solid"][1], f["solid"][0])
    solid = np.unpackbits(raw)[: f["cells"] ** 2].reshape(f["cells"], -1)
    at = lambda x, y: solid[int((f["half"] - y) / 0.5), int((x + f["half"]) / 0.5)]  # noqa: E731
    assert at(0, 10) and at(0, -10) and not at(0, 0) and not at(20, 10)


def test_saved_beside_the_model_with_the_call_and_the_line_of_the_street(tmp_path):
    ws = Workspace(tmp_path)
    path = ws.write("forge", "s.glb", place())
    ws.write("forge", "s.credits.txt", CREDITS.encode())
    way = dict(line=[[-30, 0], [30, 4]], kind="residential", provenance=made("map"))
    scene = type(
        "Survey", (), {"roads": [Road(id="r", name="Rue", **way), Road(id="q", name="Other", **way)]}
    )
    call = {
        "tool": "survey_place",
        "arguments": {"place": "Rue", "size_m": 60.0, "photos": True},
        "seconds": 80.4,
    }
    out = walk.save(scene, path, ws, call=call)
    assert out == path.replace(".glb", ".html")
    text = ws.path(out).read_text()
    files = json.loads(re.search(r"STREET_FILES=(.*?)</script>", text, re.S)[1])
    data = json.loads(base64.b64decode(files["place.json"].split(",")[1]))
    assert data["call"] == 'survey_place(place="Rue", size_m=60, photos=True)' and data["seconds"] == 80.4
    assert data["line"] == [[[-30, 0], [30, -4]]] and data["title"] == "Rue"


def test_what_is_no_surveyed_place_is_refused():
    with pytest.raises(AgentMapError, match="none"):
        walk.page(b"PK..")
    model = Model(name="chair", root=Node(name="chair"))
    model.paint(Material("height_measured", (1, 1, 1), 1.0))
    model.root.add(Node(name="seat", geo=house(0, 1, 0, 1, 1)))
    with pytest.raises(AgentMapError, match="survey_place"):
        walk.page(glb(model))


@pytest.mark.skipif(sys.platform != "linux", reason="peak memory is read the way Linux gives it")
def test_a_long_street_fits_into_the_memory_of_a_call(tmp_path):
    """Forty fronts and a ground picture of 4096 x 4096, in a process of its own."""
    code = f"""
import sys
sys.path.insert(0, {str(__file__.rsplit("/", 1)[0])!r})
import numpy as np
from test_walk_page import *
noise = np.random.default_rng(1).integers(0, 255, (4096, 4096, 3), np.uint8)
model = Model(name="Rue", root=Node(name="place"))
model.paint(Material("ground_from_above", (1, 1, 1), 1.0, texture=noise, size=(260, 260), unlit=True))
model.root.add(Node(name="terrain", kind="terrain", geo=grid(120, "ground_from_above", 121)))
fronts = Node(name="fronts")
model.root.add(fronts)
for k in range(40):
    name = f"front_{{k:03d}}"
    model.paint(Material(name, (1, 1, 1), 1.0, texture=noise[: 1500, : 1000], size=(6, 9), unlit=True))
    v = np.array([[k, 0, 0], [k + 1, 0, 0], [k + 1, 0, 9]], float)
    fronts.add(Node(name=name, kind="front", geo=Geo.of(name, v, np.array([[0, 1, 2]]), v[:, [0, 2]]), extra={{"number": k}}))
open({str(tmp_path / "x.glb")!r}, "wb").write(glb(model))
"""
    subprocess.run([sys.executable, "-c", code], check=True)
    code = f"""
from agentmap import walk
walk.page(open({str(tmp_path / "x.glb")!r}, "rb").read())
# not ru_maxrss: that starts at the size of the process which started this one
print(next(int(x.split()[1]) for x in open("/proc/self/status") if x.startswith("VmHWM")) / 2**20)
"""
    done = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert 0.1 < float(done.stdout) < 1.0
