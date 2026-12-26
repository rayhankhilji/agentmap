import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import fake
import httpx
import pytest
from PIL import Image
from pydantic import BaseModel
from starlette.testclient import TestClient

import agentmap
from agentmap.core import AgentMapError, Camera, Gap, LatLon, License, Provenance, Tool, View, Workspace
from agentmap.core.deadline import check_time
from agentmap.surface import catalog, cli, explore, pictures, present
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
    tool = catalog.find("show")
    given, full = cli._parse(tool, "--region 0 0,0.5 1 --paths a.jpg b.jpg --start 2 --full".split())
    assert full and catalog.validate(tool, given) == {
        "region": [0, 0, 0.5, 1], "paths": ["a.jpg", "b.jpg"], "views": [], "start": 2, "limit": 12,
    }  # fmt: skip


def test_required_parameters_may_come_first_without_names():
    tool = catalog.find("look")
    assert cli._parse(tool, ["Al Hisn Fort, Sharjah", "--heading", "90"])[0]["place"] == "Al Hisn Fort, Sharjah"
    assert cli._parse(tool, ["-33.857,151.215"])[0] == {"place": "-33.857,151.215"}
    with pytest.raises(AgentMapError, match="unexpected 'Paris'"):
        cli._parse(tool, ["Louvre", "Paris"])


def test_a_silent_call_shows_that_it_is_running(capfd, monkeypatch):
    monkeypatch.setattr(cli, "QUIET_S", 1)
    code, out, err = shell(capfd, "slow", "--steps", "1", "--step_s", "2.5")
    assert code == 0 and json.loads(out)["count"] == 1 and re.search(r"still running, \d+ s", err)


def test_python(tmp_path):
    assert agentmap.slow(steps=1, step_s=0).count == 1
    assert "show" in dir(agentmap)
    assert "agentmap.forge" in agentmap.__doc__ and "A kit for modelling" in agentmap.forge.__doc__
    with pytest.raises(AttributeError, match="its tools are"):
        agentmap.nothing  # noqa: B018


def test_import_is_light():
    code = "import agentmap, sys; dir(agentmap); print({'mcp', 'starlette', 'httpx'} & set(sys.modules))"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout == "set()\n"


def test_http(tmp_path):
    web = TestClient(app(), base_url="http://127.0.0.1:8765")
    assert "show" in [t["name"] for t in web.get("/tools").json()]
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


def test_show(tmp_path):
    ws = Workspace(tmp_path)
    for i in range(15):
        ws.write("street", f"a/{i:02}.jpg", pictures.jpeg(Image.new("RGB", (2000, 1000), (i * 15, 90, 90))))
    first = agentmap.show(paths=["files/street/**/*.jpg"])
    assert first.count == 15 and first.next_start == 13 and first.shown[1].endswith("a/00.jpg")
    assert agentmap.show(paths=["files/street"], start=13).next_start is None
    cut = agentmap.show(paths=[str(tmp_path / "files/street/a/03.jpg")], region=[0, 0, 0.5, 1])
    assert Image.open(ws.path(cut.preview)).size == (1000, 1000)
    assert agentmap.show(paths=[str(tmp_path / "files/street/**/*.jpg")]).count == 15
    for outside in ("../*.jpg", str(tmp_path.parent / "*.jpg"), str(tmp_path.parent / "x.jpg")):
        with pytest.raises(AgentMapError, match="outside the workspace"):
            agentmap.show(paths=[outside])
    (tmp_path / "bad.jpg").write_text("no")
    with pytest.raises(AgentMapError, match="cannot be read"):
        agentmap.show(paths=["bad.jpg"])


def test_depth_maps_can_be_seen(tmp_path):
    im = Image.new("I;16", (50, 50), 1000)
    im.putpixel((0, 0), 5000)
    im.save(tmp_path / "depth.png")
    assert pictures.load(tmp_path / "depth.png").getextrema()[0] == (0, 255)


def test_our_own_tools_follow_the_guide():
    for t in catalog.tools().values():
        if t.area == "surface":
            assert not catalog.remarks(t), t.name


def test_picture_records_are_brief_and_kept_whole(tmp_path):
    views = [
        View(
            id=f"v{i}",
            camera=Camera(position=LatLon(lat=48.86, lon=2.34), heading=90),
            provenance=Provenance(
                source="s", license=License(id="CC-BY-4.0", attribution="Someone"), url="x" * 900
            ),
            extra={"distance_m": 12.5, "camera_model": "Z"},
        )
        for i in range(12)
    ]
    shown = present.show("t", {"views": views}, Workspace(tmp_path)).data
    assert len(shown["views"]) == 12 and shown["_cut"] == {"views": "short form"}
    assert shown["views"][0] == {
        "id": "v0", "lat": 48.86, "lon": 2.34, "heading": 90, "distance_m": 12.5, "license": "CC-BY-4.0",
    }  # fmt: skip
    whole = json.loads(Path(shown["_full"]).read_text())["views"][0]
    assert whole["provenance"]["license"]["attribution"] == "Someone"


def test_the_journal_says_no_more_than_the_results(tmp_path, capfd):
    ws = Workspace(tmp_path)
    ws.write("street", "home.jpg", pictures.jpeg(Image.new("RGB", (40, 30))))
    shell(capfd, "show", "--paths", "files/street/home.jpg", "--limit", "3")
    shell(capfd, "long", "--kind", "b", "--names", "12 Secret Street", "b0")
    shell(capfd, "show", "--paths", "12 Secret Street")
    shell(capfd, "workspace")
    text = (tmp_path / "records/calls.jsonl").read_text()
    calls = [json.loads(line) for line in text.splitlines()]
    assert [c["tool"] for c in calls] == ["show", "long", "show"] and "Secret" not in text
    assert calls[0]["arguments"]["limit"] == 3 and (tmp_path / calls[0]["preview"][0]).is_file()
    assert calls[1]["arguments"] == {"kind": "b", "names": ["b0"]}
    assert calls[2]["failed"] and calls[2]["arguments"] == {}


def test_explore_serves_the_workspace_and_only_locally(tmp_path):
    ws = Workspace(tmp_path)
    ws.write("street", "a.txt", b"x")
    running = explore.server(ws, 0)
    threading.Thread(target=running.serve_forever, daemon=True).start()
    web = httpx.Client(base_url=f"http://127.0.0.1:{running.server_port}", trust_env=False)
    assert "Explorer" in web.get("/explore/").text
    assert web.get("/workspace/index.json").json()["files"][0]["path"].endswith("a.txt")
    assert web.get("/explore/", headers={"Host": "evil.example"}).status_code == 403
    running.shutdown()


def test_any_script_can_be_printed_whatever_the_system_prefers(tmp_path):
    code = "from agentmap.surface.cli import main; main(['show', '--views', 'قلعة.jpg'])"
    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "AGENTMAP_WORKSPACE": str(tmp_path)}
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, env=env)
    assert done.returncode == 1 and "قلعة.jpg" in done.stderr.decode()


def test_tools_fails_when_an_area_is_missing(monkeypatch, capsys):
    from agentmap.core import broken
    from agentmap.surface.cli import _tools

    monkeypatch.setitem(broken, "finds", "ModuleNotFoundError: No module named 'fcntl'")
    monkeypatch.setattr("agentmap.surface.catalog.tools", dict)
    assert _tools([]) == 1 and "the finds tools could not be loaded" in capsys.readouterr().err


def test_a_call_out_of_time_returns_what_it_has_and_says_how_to_go_on():
    class Part(BaseModel):
        count: int
        gaps: list[Gap] = []

    def ask(fail: bool = False) -> Part:
        """Asks two sources; the second is out of reach."""
        try:
            check_time()
        except AgentMapError as e:
            if fail:
                raise AgentMapError("x" * 5000 + f" {e}") from e
        return Part(count=1)

    tool = Tool("ask", "Asks.", ask, "surface", True, within_s=0)
    part = catalog.run(tool, {})
    assert part.count == 1 and "same call again continues" in part.gaps[0].why
    with pytest.raises(AgentMapError, match="same call again continues") as e:
        catalog.run(tool, {"fail": True})
    assert len(str(e.value)) < 900 and str(e.value).endswith("in the time for one call")


def test_all_tools_together_fit_into_the_context_an_agent_can_spare():
    """Every conversation pays for the list, whether or not it is about a place. Who adds a tool makes room."""
    costs = {t.name: catalog.cost(t) for t in catalog.tools().values() if t.fn.__module__ != "fake"}
    assert sum(costs.values()) <= 3000, f"over the cap of 3,000 tokens for all tools: {costs}"


def test_what_agents_naturally_write_is_understood():
    def found(place: str, radius_m: float = 300, limit: int = 5) -> None:
        """Test."""

    tool = Tool("found", "Test.", found, "street", True)
    args = catalog.validate(tool, {"lat": 48.86, "lon": 2.34, "size_m": 400})
    assert args == {"place": "48.86,2.34", "radius_m": 200, "limit": 5}
    assert catalog.validate(tool, {"address": "Louvre", "half_m": "50"})["radius_m"] == 50
    with pytest.raises(AgentMapError, match="no parameter 'size_m'"):  # two that disagree are not guessed at
        catalog.validate(tool, {"place": "Louvre", "size_m": 400, "radius_m": 100})


def test_what_was_made_on_the_way_is_not_among_the_results(tmp_path):
    from agentmap.surface import tools

    ws = Workspace(tmp_path)
    for name in ("walk/0.jpg", "walk/made/1.jpg"):
        ws.write("street", name, b"x")
    assert tools._expand(ws, "files/street") == ["files/street/walk/0.jpg"]
    assert tools._expand(ws, "files/street/walk/made") == ["files/street/walk/made/1.jpg"]
    assert tools.workspace().files == {"street": 1}


def test_a_result_begins_with_what_a_name_was_taken_for(monkeypatch):
    from agentmap.finds import places

    asked = []

    def resolve(place):
        asked.append(place)
        if place == "Nowhere":
            raise AgentMapError("not found")
        doubt = "took Springfield (town); also named so: Springfield (city) at 39.8,-89.6"
        found = {"Springfield": doubt, "Paris": "Paris (Texas) fits as well"}.get(place)
        return SimpleNamespace(name=place, kind="town", position=LatLon(lat=1, lon=2), doubt=found)

    monkeypatch.setattr(places, "resolve", resolve)
    tool = catalog.find("look")
    said = catalog.taken_for(tool, {"place": "Springfield", "toward": "Lyon", "heading": None})
    assert said["place_taken_for"].startswith("took Springfield")
    assert said["toward_taken_for"] == "Lyon (town) at 1.0000,2.0000"
    said |= catalog.taken_for(tool, {"place": "Springfield", "toward": "Paris"})
    assert said["toward_taken_for"] == "Paris (town) at 1.0000,2.0000; Paris (Texas) fits as well"
    asked.clear()
    for given in ("48.86, 2.34", "panoramax:12-ab", "", "Nowhere"):
        assert catalog.taken_for(tool, {"place": given}) == {}
    assert asked == ["Nowhere"]
    gaps = [Gap(what="certainty", why=said["place_taken_for"]), Gap(what="north", why="no pictures")]
    gaps.append(Gap(what="certainty", why="Paris (Texas) fits as well"))
    data = present.show("look", {"count": 1, "gaps": gaps}, first=said).data
    assert list(data)[0] == "place_taken_for" and [g["what"] for g in data["gaps"]] == ["north"]
