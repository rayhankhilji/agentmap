"""Chania without the network. Values marked real were read from the server on 25 December 2026 (CC BY 4.0,
municipality of Chania)."""

import json
import re

import httpx
import numpy as np
import pytest

pytest.importorskip("pyarrow")

from agentmap.atlas import layout
from agentmap.atlas.index import Atlas, Layer
from agentmap.atlas.sources import chania, wfs
from agentmap.core import AgentMapError

MAVERICK = {  # real
    "id": 76583,
    "GPS_Time": 46675.584,
    "East": 501013.2105,
    "North": 3930175.8731,
    "Kappa": 189.931,
    "mission": "M08",
    "file_name": "https://dtwin.chania.gr/panorama-data/2024/maverick/M08/F_05644.jpg",
    "comment": None,
}
MX7 = {  # real
    "id": 15546,
    "gps_seconds_s": 1391332039,
    "latitude_deg": 35.4798605,
    "longitude_deg": 23.97181206,
    "heading_deg": 114.4250727,
    "name_mission": "20240207_03",
    "file_name": "https://dtwin.chania.gr/panorama-data/2024/mx7/pano_20240207_03_0007_000065.jpg",
}
HERON = {  # real
    "id": 5,
    "timestamp": 1707298879,
    "x": 501252.484674958,
    "y": 3930284.357347979,
    "kappa": 218.7821860554,
    "folder_name": "go1-13",
    "file_name": "https://dtwin.chania.gr/panorama-data/2024/heron/240207_0005.jpg",
}


def test_the_greek_grid_agrees_with_the_server():
    """The server gives the same points in both systems."""
    lon, lat = chania.from_greek_grid(
        np.array([501013.2105, 497293.3435452987]), np.array([3930175.8731, 3925971.211415201])
    )
    assert np.abs(lon - [24.012823708872443, 23.971812055055835]).max() < 1e-7
    assert np.abs(lat - [35.517775182533484, 35.47986052746201]).max() < 1e-7


@pytest.mark.parametrize(
    ("instrument", "feature", "place", "heading", "t", "sequence"),
    [
        ("maverick", MAVERICK, (240128237, 355177752), 2601, layout.NO_TIME, "maverick/M08"),
        ("mx7", MX7, (239718121, 354798605), 1144, 1707296821000, "mx7/20240207_03_0007"),
        ("heron", HERON, (240154628, 355187530), 2188, 1707298879000, "heron/go1-13"),
    ],
)
def test_each_instrument_by_its_own_convention(instrument, feature, place, heading, t, sequence):
    rows, kinds = chania.normalize([feature], instrument)
    row, kind = rows.to_pylist()[0], kinds.to_pylist()[0]
    assert abs(row["lon"] - place[0]) <= 1 and abs(row["lat"] - place[1]) <= 1
    assert (row["heading"], row["t"]) == (heading, t)
    assert layout.unpack(row["seq"], "text") == sequence
    assert kind["full"].replace("{id}", layout.unpack(row["id"], "text")) == feature["file_name"]
    assert (kind["license"], kind["hfov"], kind["width"]) == ("CC-BY-4.0", 360, None)


@pytest.mark.parametrize(
    ("instrument", "feature", "message"),
    [
        ("maverick", {k: v for k, v in MAVERICK.items() if k != "Kappa"}, "no field Kappa"),
        ("maverick", MAVERICK | {"Kappa": None}, "Kappa is missing"),
        ("maverick", MAVERICK | {"comment": "?"}, "a comment"),
        ("maverick", MAVERICK | {"mission": "M09"}, "not of mission"),
        ("maverick", MAVERICK | {"East": 24.01, "North": 35.5}, "outside its area"),
        ("mx7", MX7 | {"file_name": "https://elsewhere.example/a.jpg"}, "changed its form"),
        ("mx7", MX7 | {"gps_seconds_s": 1391332039 + 86400}, "the clock has changed"),
        ("mx7", MX7 | {"heading_deg": 1144.0}, "not in degrees"),
        ("heron", HERON | {"timestamp": 1391332039}, "the clock has changed"),
    ],
)
def test_a_changed_source_is_refused(instrument, feature, message):
    with pytest.raises(AgentMapError, match=message):
        chania.normalize([feature], instrument)


def drive(n: int, kappa: float) -> list[dict]:
    """A car going north-east, 4 m between pictures."""
    return [
        MAVERICK
        | {"id": i + 1, "GPS_Time": 1000.0 + i, "East": 501000 + 2.83 * i, "North": 3930000 + 2.83 * i}
        | {"Kappa": kappa, "file_name": MAVERICK["file_name"].replace("05644", f"{i:05d}")}
        for i in range(n)
    ]


def test_headings_are_held_against_the_track():
    rows, _ = chania.normalize(drive(200, 45.0), "maverick")
    assert set(rows["heading"].to_pylist()) == {450}
    with pytest.raises(AgentMapError, match="off the track"):
        chania.normalize(drive(200, 225.0), "maverick")


class Server:
    def __init__(self):
        no_picture = {"comment": "χωρίς εικόνα jpg", "file_name": chania.PICTURES + "2024/maverick/M08/"}
        self.layers = {
            chania.LAYERS["maverick"][0]: [*drive(250, 45.0), MAVERICK | {"id": 251} | no_picture],
            chania.LAYERS["mx7"][0]: [MX7],
            chania.LAYERS["heron"][0]: [HERON],
        }
        self.extra = 0

    def get(self, url, params):
        found = self.layers[params["typeNames"].split(":")[1]]
        if params.get("resultType") == "hits":
            text = f'<x numberMatched="{len(found) + self.extra}"/>'
        else:
            first, end = map(int, re.findall(r"\d+", params["cql_filter"]))
            text = json.dumps({"features": [{"properties": f} for f in found if first <= f["id"] < end]})
        return httpx.Response(200, content=text.encode(), request=httpx.Request("GET", url))


def test_a_layer_from_begin_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(wfs.web, "client", lambda **k: Server())
    manifest = chania.build(tmp_path)
    assert manifest["pictures"] == 252 and manifest["upstream"]["without_picture"] == 1
    found = Atlas([Layer(tmp_path / "chania")]).near(35.4798605, 23.97181206, 5)
    assert found.views()[0].remote_url == MX7["file_name"] and found.pano.all()


def test_missing_pictures_are_noticed(tmp_path):
    server = Server()
    server.extra = 1
    with pytest.raises(AgentMapError, match="only 251 found"):
        chania.fetch(tmp_path, wfs.Service("https://maps.example", "chaniavec", server))
