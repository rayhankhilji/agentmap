"""The harvester's manners and its memory, with sources made of functions. No network."""

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from agentmap.atlas import harvest
from agentmap.atlas.left_out import LEFT_OUT
from agentmap.atlas.remote import Refused
from agentmap.core import AgentMapError
from agentmap.core import http as web

DAY = datetime(2026, 12, 25, 6, tzinfo=UTC)


def disk_with(monkeypatch, gigabytes):
    monkeypatch.setattr(harvest.shutil, "disk_usage", lambda path: SimpleNamespace(free=gigabytes * 1e9))


@pytest.fixture(autouse=True)
def room(monkeypatch):
    """How full this machine is must not decide a test."""
    disk_with(monkeypatch, harvest.FREE_GB + 1)


class Fake:
    def __init__(self, name="fake", every=1):
        self.now, self.built, self.asked, self.error = 100, 0, 0, None
        self.first = 0
        self.source = harvest.Source(name, "CC0", every, (), self.version, self.build)
        self.name = name

    def version(self):
        self.asked += 1
        if self.error:
            raise self.error
        return {"count": self.now}

    def build(self, atlas):
        self.built += 1
        (atlas / self.name).mkdir(exist_ok=True)
        ids = pa.array([i.to_bytes(8, "big") for i in range(self.first, self.first + self.now)], pa.binary(8))
        (atlas / self.name / "data").mkdir(exist_ok=True)
        pq.write_table(pa.table({"id": ids}), atlas / self.name / "data" / f"{self.built}.parquet")
        self.files = [{"name": f"{self.built}.parquet", "rows": self.now}]
        (atlas / self.name / "manifest.json").write_text(
            json.dumps(
                {
                    "pictures": self.now,
                    "copies": 10,
                    "left_out": dict.fromkeys(LEFT_OUT, 0),
                    "files": self.files,
                }
            )
        )
        return {}


def km(atlas):
    n = sum(harvest.pictures_in(atlas).values())
    return {"any": n / 10, "walk": n / 20}


def test_the_line_of_a_day(tmp_path):
    a = Fake()
    first = harvest.go(tmp_path, [a.source], DAY, km)
    assert first == "First count: 90 pictures on 9 km of street, 4 km of them walkable."
    a.now = 1300
    line = harvest.go(tmp_path, [a.source], DAY + timedelta(days=1), km)
    assert line.startswith("Since yesterday: +1,200 pictures, +120 km of street. In all: 1,290 pictures")
    a.now = 1100  # the source deleted some: they are gone here too
    line = harvest.go(tmp_path, [a.source], DAY + timedelta(days=2), km)
    assert line.startswith("Since yesterday: -200 pictures, -20 km of street.")
    assert harvest.go(tmp_path, [a.source], DAY + timedelta(days=9), km).startswith(
        "Since 27 December 2026: +0"
    )


def test_what_a_source_added_and_removed(tmp_path):
    a = Fake()
    harvest.go(tmp_path, [a.source], DAY, km)
    a.first, a.now = 30, 90  # 30 deleted, 20 new
    harvest.go(tmp_path, [a.source], DAY + timedelta(days=1), km)
    assert harvest.State(tmp_path).of["fake"]["last_change"] == {"added": 20, "removed": 30}


def test_nothing_new_is_not_read_again_nor_measured(tmp_path):
    a = Fake()
    harvest.go(tmp_path, [a.source], DAY, km)
    harvest.go(tmp_path, [a.source], DAY + timedelta(days=1), lambda atlas: pytest.fail("measured again"))
    assert (a.asked, a.built) == (2, 1)


def test_a_source_is_left_alone_between_its_days(tmp_path):
    a = Fake(every=7)
    for d in range(8):
        harvest.go(tmp_path, [a.source], DAY + timedelta(days=d), km)
    assert a.asked == 2


def test_a_refusal_stops_the_source_until_a_person_lifts_it(tmp_path, monkeypatch, capsys):
    a, b = Fake(), Fake("other")
    a.error = Refused("status 403")
    line = harvest.go(tmp_path, [a.source, b.source], DAY, km)
    assert "fake refused us on 2026-12-25 and waits for a person." in line and b.built == 1
    a.error = None
    harvest.go(tmp_path, [a.source], DAY + timedelta(days=90), km)
    assert a.asked == 1 and a.built == 0
    monkeypatch.setattr("sys.argv", ["harvest", str(tmp_path), "--allow", "fake"])
    harvest.main()
    harvest.go(tmp_path, [a.source], DAY + timedelta(days=91), km)
    assert a.built == 1


def test_a_server_that_is_down_is_asked_again(tmp_path):
    a = Fake()
    a.error = AgentMapError("timeout")
    assert "fake could not be read this time (timeout)." in harvest.go(tmp_path, [a.source], DAY, km)
    a.error = None
    line = harvest.go(tmp_path, [a.source], DAY + timedelta(hours=2), km)
    assert a.built == 1 and "could not" not in line


@pytest.mark.parametrize(
    ("status", "text", "error"),
    [
        (200, "User-agent: *\nDisallow: /private", None),
        (200, "User-agent: *\nDisallow: /data", Refused),
        (200, "User-agent: somebot\nDisallow: /", None),
        (404, "", None),
        (403, "", Refused),
        (503, "", AgentMapError),
    ],
)
def test_robots(monkeypatch, status, text, error):
    answer = httpx.MockTransport(lambda request: httpx.Response(status, text=text))
    monkeypatch.setattr(web, "client", lambda **k: httpx.Client(transport=answer))
    if error is None:
        harvest.ask_robots("https://example.org/data/file")
    else:
        with pytest.raises(error) as e:
            harvest.ask_robots("https://example.org/data/file")
        assert isinstance(e.value, Refused) == (error is Refused)


def test_a_country_let_back_in_is_read_again(tmp_path, monkeypatch):
    a = Fake(every=30)
    harvest.go(tmp_path, [a.source], DAY, km)
    fewer = {c: v for c, v in LEFT_OUT.items() if c != "IND"}
    monkeypatch.setattr(harvest, "LEFT_OUT", fewer)
    monkeypatch.setattr(harvest, "apply_left_out", lambda layer: None)
    harvest.go(tmp_path, [a.source], DAY + timedelta(days=1), km)
    assert a.built == 2


def test_too_little_space_reads_nothing_and_is_tried_again(tmp_path, monkeypatch):
    a = Fake()
    disk_with(monkeypatch, harvest.FREE_GB - 1)
    harvest.go(tmp_path, [a.source], DAY, km)
    assert a.built == 0 and not (tmp_path / a.name / "manifest.json").exists()
    assert f"less than {harvest.FREE_GB} GB free" in (tmp_path / "harvest.json").read_text()
    disk_with(monkeypatch, harvest.FREE_GB + 1)
    harvest.go(tmp_path, [a.source], DAY + timedelta(hours=1), km)
    assert a.built == 1 and "GB free" not in (tmp_path / "harvest.json").read_text()
