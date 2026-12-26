import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import pytest

from agentmap.core import (
    AgentMapError,
    Camera,
    Frame,
    LatLon,
    License,
    Provenance,
    View,
    Workspace,
    broken,
    discover,
    registry,
    tool,
)
from agentmap.core.geo import bearing, distance


@pytest.mark.parametrize("lat,lon", [(25.3575, 55.388), (-54.8, -68.3), (0, 180), (89.999, 10), (-90, 0)])
def test_local_frame_round_trip(lat, lon):
    frame = Frame(origin=LatLon(lat=lat, lon=lon, alt=12))
    for xyz in ([0, 0, 0], [350, -120, 45], [-2000, 1500, -3]):
        assert frame.to_local(frame.to_world(xyz)) == pytest.approx(xyz, abs=1e-5)


def test_axes_and_known_length():
    here = LatLon(lat=0, lon=0)
    assert bearing(here, LatLon(lat=0, lon=0.001)) == pytest.approx(90)
    assert bearing(here, LatLon(lat=-0.001, lon=0)) == pytest.approx(180)
    # One degree of longitude on the equator is the WGS84 radius times pi/180.
    assert distance(here, LatLon(lat=0, lon=0.001)) == pytest.approx(6378137 * math.radians(0.001), rel=1e-6)


def view(id, heading=None):
    p = Provenance(source="test", license=License(id="CC0-1.0"))
    return View(id=id, camera=Camera(heading=heading), provenance=p)


def test_last_record_wins(tmp_path):
    ws = Workspace(tmp_path)
    ws.put("views", view("a"), view("b"))
    ws.put("views", view("a", heading=90))
    assert len(ws.all("views", View)) == 2
    assert ws.get("views", View, "a").camera.heading == 90
    with pytest.raises(AgentMapError):
        ws.get("views", View, "missing")


def test_files_stay_inside_the_workspace(tmp_path):
    ws = Workspace(tmp_path / "ws")
    relative = ws.write("street", "a/b.bin", b"x")
    assert ws.path(relative).read_bytes() == b"x"
    for bad in ("../../../out.bin", "/etc/out.bin"):
        with pytest.raises(AgentMapError):
            ws.path(bad)
    with pytest.raises(AgentMapError):
        ws.write("street", "../../../out.bin", b"x")


def test_tool_names_are_unique():
    @tool("unique_name_for_test")
    def one():
        """One."""

    with pytest.raises(ValueError):

        @tool("unique_name_for_test")
        def two():
            """Two."""


def test_every_area_loads():
    discover()
    assert broken == {}


def test_one_broken_area_does_not_hide_the_rest(monkeypatch):
    real = registry.importlib.import_module

    def load(name):
        if name == "agentmap.surface.tools":
            raise ImportError("missing extra")
        return real(name)

    monkeypatch.setattr(registry.importlib, "import_module", load)
    monkeypatch.setattr(registry, "broken", {})
    assert isinstance(registry.discover(), list)
    assert registry.broken == {"surface": "ImportError: missing extra"}


def _put_many(args):
    root, start = args
    for i in range(start, start + 50):
        Workspace(root).put("views", *[view(f"{i}-{n}") for n in range(20)])


def test_parallel_writers_do_not_mix_lines(tmp_path):
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        list(pool.map(_put_many, [(str(tmp_path), s) for s in range(0, 200, 50)]))
    assert len(Workspace(tmp_path).all("views", View)) == 4000


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
def test_written_files_get_ordinary_permissions(tmp_path):
    ws = Workspace(tmp_path)
    (tmp_path / "plain").write_bytes(b"x")
    relative = ws.write("street", "a.bin", b"x")
    assert os.stat(ws.path(relative)).st_mode == os.stat(tmp_path / "plain").st_mode


def test_no_name_is_defined_twice():
    """The second silently replaces the first, and whoever called the first fails. The linter does not see it."""
    import ast
    from pathlib import Path

    twice = []
    for file in (Path(__file__).parents[2] / "src").rglob("*.py"):
        for scope in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if not isinstance(scope, ast.Module | ast.ClassDef):
                continue
            seen: set[str] = set()
            for node in scope.body:
                if (
                    isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
                    and not node.decorator_list
                ):
                    twice += [f"{file.name}:{node.lineno} {node.name}"] if node.name in seen else []
                    seen.add(node.name)
    assert not twice
