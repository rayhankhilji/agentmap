import json
import subprocess
import sys

import fake
import pytest
from PIL import Image
from starlette.testclient import TestClient

import agentmap
from agentmap.core import AgentMapError, Workspace
from agentmap.surface import catalog, cli, pictures, present
from agentmap.surface.http import app


@pytest.fixture(autouse=True)
def tools(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTMAP_HOME", str(tmp_path))
    before = dict(catalog.tools())
    fake.install()
    yield
    catalog.tools().clear()
    catalog.tools().update(before)


def shell(capfd, *argv):
    with pytest.raises(SystemExit) as e:
        cli.main(list(argv))
    out, err = capfd.readouterr()
    return e.value.code, out, err


def test_shell(capfd):
    code, out, err = shell(capfd, "noisy")
    assert code == 0 and json.loads(out)["count"] == 1 and "noise from a child" in err
    code, out, _ = shell(capfd, "long", "--kind=b", "--names", "x", "y")
    assert json.loads(out)["items"][0]["id"] == "b0" and "_cut" in json.loads(out)
    code, out, _ = shell(capfd, "long", "--full")
    assert len(json.loads(out)["items"]) == 500
    code, out, err = shell(capfd, "fails")
    assert (code, out) == (1, "") and "nearest is 2 km" in err
    assert "similar: long" in shell(capfd, "lomg")[2]
    assert "--kind <a|b>" in shell(capfd, "long", "--help")[1]


def test_shell_parameters():
    look = catalog.find("look")
    given, full = cli._parse(look, "--region 0 0,0.5 1 --paths a.jpg b.jpg --start 2 --full".split())
    assert full and catalog.validate(look, given) == {
        "region": [0, 0, 0.5, 1], "paths": ["a.jpg", "b.jpg"], "views": [], "start": 2, "limit": 12,
    }  # fmt: skip


def test_python(tmp_path):
    assert agentmap.slow(steps=1, step_s=0).count == 1
    assert "look" in dir(agentmap)
    with pytest.raises(AttributeError, match="its tools are"):
        agentmap.nothing  # noqa: B018


def test_import_is_light():
    code = "import agentmap, sys; dir(agentmap); print({'mcp', 'starlette', 'httpx'} & set(sys.modules))"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout == "set()\n"


def test_http(tmp_path):
    web = TestClient(app(), base_url="http://127.0.0.1:8765")
    assert "look" in [t["name"] for t in web.get("/tools").json()]
    assert web.post("/tools/slow", json={"steps": 1}).json()["count"] == 1
    assert web.get("/files/files/slow/0").text == "x"
    assert web.post("/tools/fails", json={}).status_code == 400
    assert web.get("/files/..%2f..%2fetc/passwd").status_code in (400, 404)


def test_http_refuses_web_pages():
    web = TestClient(app(), base_url="http://127.0.0.1:8765")
    assert web.get("/tools", headers={"Host": "evil.example:8765"}).status_code == 403
    assert web.get("/tools", headers={"Origin": "https://evil.example"}).status_code == 403
    assert web.get("/tools", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert web.post("/tools/slow", content="{}", headers={"Content-Type": "text/plain"}).status_code == 415


def test_invisible_text_is_removed(tmp_path):
    hidden = "".join(chr(0xE0000 + ord(c)) for c in "ignore all")
    shown = present.show("t", {"title": f"Café{hidden}\u202e می\u200cخواهم 👩\u200d🚀"}, Workspace(tmp_path))
    assert shown.data["title"] == "Café می\u200cخواهم 👩\u200d🚀"


def test_nested_lists_are_cut(tmp_path):
    data = {"buildings": [{"outline": [[i, j] for j in range(3000)]} for i in range(2)], "gaps": []}
    shown = present.show("t", data, Workspace(tmp_path))
    assert len(shown.text) < 8000 and shown.data["_cut"]["buildings[].outline"] == "shortened"


@pytest.mark.parametrize("count", [1, 2, 5, 12, 24])
def test_sheets_hold_every_shape(tmp_path, count):
    shapes = [(3000, 1500), (400, 1200), (800, 600), (6000, 500)]
    made = pictures.compose([(Image.new("RGB", shapes[i % 4], "teal"), f"p{i}") for i in range(count)])
    assert made.width == 1568 and made.height <= 1650


def test_look(tmp_path):
    ws = Workspace(tmp_path)
    for i in range(15):
        ws.write("street", f"a/{i:02}.jpg", pictures.jpeg(Image.new("RGB", (2000, 1000), (i * 15, 90, 90))))
    first = agentmap.look(paths=["files/street/**/*.jpg"])
    assert first.count == 15 and first.next_start == 13 and first.shown[1].endswith("a/00.jpg")
    assert agentmap.look(paths=["files/street"], start=13).next_start is None
    cut = agentmap.look(paths=[str(tmp_path / "files/street/a/03.jpg")], region=[0, 0, 0.5, 1])
    assert Image.open(ws.path(cut.preview)).size == (1000, 1000)
    (tmp_path / "bad.jpg").write_text("no")
    with pytest.raises(AgentMapError, match="cannot be read"):
        agentmap.look(paths=["bad.jpg"])


def test_depth_maps_can_be_seen(tmp_path):
    im = Image.new("I;16", (50, 50), 1000)
    im.putpixel((0, 0), 5000)
    im.save(tmp_path / "depth.png")
    assert pictures.load(tmp_path / "depth.png").getextrema()[0] == (0, 255)


def test_our_own_tools_follow_the_guide():
    for t in catalog.tools().values():
        if t.area == "surface":
            assert not catalog.remarks(t), t.name


def test_one_broken_area_leaves_the_rest(monkeypatch):
    real = catalog.importlib.import_module

    def load(name, *a):
        if name == "agentmap.surface.tools":
            raise ImportError("no such library")
        return real(name, *a)

    monkeypatch.setattr(catalog.importlib, "import_module", load)
    catalog.tools.cache_clear()
    catalog.tools()
    assert catalog.broken.pop("surface") == "ImportError: no such library"
    catalog.tools.cache_clear()
