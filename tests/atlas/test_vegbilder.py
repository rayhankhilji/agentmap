"""Vegbilder without the network: a made-up map server that filters by time like the real one."""

import re
from datetime import UTC, datetime
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

pytest.importorskip("pyarrow")

from agentmap.atlas import layout
from agentmap.atlas.index import Atlas, Layer
from agentmap.atlas.sources import vegbilder, wfs
from agentmap.core import AgentMapError

HEAD = (
    "FID,BILDETYPE,AAR,TIDSPUNKT,FYLKENUMMER,VEGKATEGORI,VEGSTATUS,VEGNUMMER,METER,FELTKODE,RETNING,POSISJON"
)
# Three rows as the server sent them on 25 December 2026 (NLOD, Statens vegvesen).
REAL = f"""{HEAD}
Vegbilder_360_2025.2025-06-03T10.41.04_FV00061_S10D1_m00002_360_2,360,2025,2025-06-03T10:41:04,15,F,V,61,1.89,2,14.57899276,POINT (5.671496044094065 62.11415877699915)
Vegbilder_360_2025.2025-11-03T10.16.30_FV00078_S1D120_m00582_360_1,360,2025,2025-11-03T10:16:30,18,F,V,78,581.6,1,,POINT (13.1 66.0)
Vegbilder_360_2025.2025-05-13T09.52.28_FV2718_S2D1__m02252_360_1,360,2025,2025-05-13T09:52:28,30,F,V,2718,2252,1,-179.4946179,POINT (10.240755733333332 59.6686045)
"""


def read(text: str, layer="Vegbilder_360_2025"):
    return vegbilder.normalize(vegbilder.read_csv(text.encode()), layer)


def test_rows_as_the_server_sends_them():
    rows, kinds = read(REAL)
    assert [layout.unpack(x, "text") for x in rows["id"].to_pylist()] == [
        line.split(",")[0] for line in REAL.splitlines()[1:]
    ]
    assert [layout.unpack(x, "text") for x in rows["seq"].to_pylist()] == [
        "15-FV61-2-2025-06-03",
        "18-FV78-1-2025-11-03",
        "30-FV2718-1-2025-05-13",
    ]
    assert rows["lon"].to_pylist() == [56714960, 131000000, 102407557]
    assert rows["lat"].to_pylist() == [621141588, 660000000, 596686045]
    assert rows["heading"].to_pylist() == [146, layout.NO_HEADING, 1805]
    summer, winter = datetime(2025, 6, 3, 8, 41, 4, tzinfo=UTC), datetime(2025, 11, 3, 9, 16, 30, tzinfo=UTC)
    assert rows["t"].to_pylist()[:2] == [int(d.timestamp() * 1000) for d in (summer, winter)]
    kind = kinds.to_pylist()[0]
    assert (kind["license"], kind["hfov"], kind["full"], kind["width"]) == ("NLOD-2.0", 360, None, None)


def test_the_hour_that_comes_twice_has_no_time():
    rows, _ = read(
        REAL.replace("2025-06-03T10.41.04", "2025-10-26T02.30.00").replace(
            "2025-06-03T10:41:04", "2025-10-26T02:30:00"
        )
    )
    assert rows["t"].to_pylist()[0] == layout.NO_TIME


def test_midnight_beside_another_hour_in_the_id_is_no_time():
    rows, _ = read(REAL.replace("2025-06-03T10:41:04", "2025-06-03T00:00:00"))
    assert rows["t"].to_pylist()[0] == layout.NO_TIME and rows["t"].to_pylist()[1] != layout.NO_TIME


def test_a_picture_without_a_position_is_left_out():
    rows, _ = read(REAL.replace("POINT (13.1 66.0)", "POINT (0 0)"))
    assert len(rows) == 2


def test_planar_pictures_have_no_stated_field_of_view():
    old = (
        "FID,AAR,TIDSPUNKT,FYLKENUMMER,VEGKATEGORI,VEGSTATUS,VEGNUMMER,METER,FELTKODE,RETNING,POSISJON\n"
        "Vegbilder_2020.2020-06-05T08.28.20.666077_FV00208_S1D1_m01689,2020,2020-06-05T08:28:20,34,F,V,208,1689.2,1,"
        "123.01794851,POINT (12.087953555891403 61.1101670733504)\n"
    )
    rows, kinds = read(old, "Vegbilder_2020")
    assert kinds["hfov"].to_pylist() == [None] and rows["heading"].to_pylist() == [1230]


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("RETNING", "KURS", "no column RETNING"),
        (",360,2025,2025-06", ",Planar,2025,2025-06", "expected"),
        (
            "Vegbilder_360_2025.2025-06-03T10.41.04",
            "Vegbilder_360_2025.2025-06-03T10.41.05",
            "layer and time",
        ),
        ("2,14.57", "3,14.57", "road and lane"),
        ("POINT (13.1 66.0)", "POINT (66.0 13.1)", "outside its area"),
        ("POINT (13.1 66.0)", "", "no position"),
        ("14.57899276", "1457.9", "not in degrees"),
        ("2025-05-13T09:52:28,30", "13.05.2025,30", "layer and time"),
    ],
)
def test_a_changed_source_is_refused(old, new, message):
    assert old in REAL
    with pytest.raises(AgentMapError, match=message):
        read(REAL.replace(old, new))


class Server:
    """Pictures of 2024, most of them on one day, and one whose clock said 2030."""

    def __init__(self, n=400):
        r = np.random.default_rng(1)
        self.rows, self.asked, self.fail_after = {}, 0, None
        for i in range(n):
            s = int(r.integers(0, 86400)) if i % 4 else int(r.integers(0, 366 * 86400))
            t = np.datetime64("2024-06-10T00:00:00" if i % 4 else "2024-01-01T00:00:00") + np.timedelta64(
                s, "s"
            )
            t = "2030-01-01T10:00:00" if i == 7 else str(t)
            if t.startswith("2024-03-31T02"):
                continue
            lane, name = (
                i % 2 + 1,
                f"Vegbilder_360_2024.{t.replace(':', '.')}_EV00006_S1D1_m{i:05d}_360_{i % 2 + 1}",
            )
            place = f"{r.uniform(10, 11):.8f} {r.uniform(59, 60):.8f}"
            self.rows[name] = (
                t,
                f"{name},360,2024,{t},3,E,V,6,{i},{lane},{r.uniform(0, 360):.4f},POINT ({place})",
            )

    def get(self, url, params):
        self.asked += 1
        if self.fail_after is not None and self.asked > self.fail_after:
            raise KeyboardInterrupt
        limits = re.findall(r"TIDSPUNKT (>=|<) '([^']+)'", params.get("cql_filter", ""))
        found = [
            line
            for t, line in self.rows.values()
            if all(t >= at if sign == ">=" else t < at for sign, at in limits)
        ]
        if params.get("resultType") == "hits":
            text = f'<wfs:FeatureCollection numberMatched="{len(found)}" numberReturned="0"/>'
        else:
            text = "\n".join([HEAD, *found[: int(params["count"])]]) + "\n"
        return httpx.Response(200, content=text.encode(), request=httpx.Request("GET", url))


def test_every_picture_once_even_after_an_interruption(tmp_path, monkeypatch):
    server = Server()
    monkeypatch.setattr(wfs.web, "client", lambda **k: server)
    monkeypatch.setattr(vegbilder.fetch, "__defaults__", (40,))
    server.fail_after = 35  # 25 counts, then 20 pages
    with pytest.raises(KeyboardInterrupt):
        vegbilder.build(tmp_path, [2024])
    done = len(list((tmp_path / "vegbilder" / "pieces").glob("*.kinds")))
    assert done > 1
    before, server.fail_after = server.asked, None
    manifest = vegbilder.build(tmp_path, [2024])
    assert manifest["pictures"] == len(server.rows) and manifest["upstream"]["layers"] == {
        "Vegbilder_360_2024": len(server.rows)
    }
    assert server.asked - before < 30  # neither the plan nor finished pieces are asked for again
    found = Atlas([Layer(tmp_path / "vegbilder")]).box(9, 58, 12, 61)
    assert {layout.unpack(bytes(x), "text") for x in found.id} == set(server.rows)
    view = found.views(1)[0]
    assert view.remote_url is None and view.id.startswith("vegbilder:Vegbilder_360_2024.")


def test_a_count_that_does_not_fit_is_an_error(tmp_path):
    server = Server(50)
    service = wfs.Service("https://maps.example", "x", server)
    real = service.hits
    service.hits = lambda layer, where=None: real(layer, where) + (0 if where else 3)
    with pytest.raises(AgentMapError, match="have a time"):
        vegbilder.windows(service, "Vegbilder_360_2024")


def test_an_error_page_is_not_data():
    page = b"<?xml version='1.0'?><ows:ExceptionReport>no</ows:ExceptionReport>"
    request = httpx.Request("GET", "https://maps.example")
    client = SimpleNamespace(get=lambda url, params: httpx.Response(200, content=page, request=request))
    with pytest.raises(AgentMapError, match="answered 200"):
        wfs.Service("https://maps.example", "x", client).ask("y")
