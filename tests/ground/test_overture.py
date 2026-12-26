"""Which release is read when the catalogue asks for a pause."""

import json

import pytest

from agentmap.core import AgentMapError
from agentmap.ground.grid import Bounds
from agentmap.ground.sources import overture


@pytest.fixture
def paused(monkeypatch, tmp_path):
    asked = []

    def refuse(url, **how):
        asked.append(how["patience"])
        raise AgentMapError("asked for a pause, 60 s left")

    monkeypatch.setattr(overture, "fetch", refuse)
    monkeypatch.setattr(overture, "cache_dir", lambda: tmp_path)
    return asked


def test_a_pause_is_not_sat_out_and_the_shipped_list_serves(paused):
    release = overture.latest_release()
    assert release == overture.FALLBACK_RELEASE and paused == [overture.PATIENCE_S]
    paris = Bounds(48.85, 2.34, 48.86, 2.35)
    for kind in overture.THEMES:
        files = overture._files(release, kind, paris)
        assert files and all(f.startswith(f"release/{release}/") for f in files)
    assert len(paused) == 1


def test_a_newer_list_on_disk_goes_before_the_shipped_one(paused, tmp_path):
    index = tmp_path / "overture" / "2099-01-01.0" / "index.json"
    index.parent.mkdir(parents=True)
    index.write_text(json.dumps({}))
    assert overture.latest_release() == "2099-01-01.0"


def test_a_new_release_without_its_list_is_not_chosen(paused, monkeypatch):
    catalog = json.dumps({"links": [{"rel": "child", "href": "./2099-01-01.0/catalog.json"}]})
    refuse = overture.fetch
    monkeypatch.setattr(
        overture, "fetch", lambda u, **k: catalog if u.endswith("catalog.json") else refuse(u, **k)
    )
    assert overture.latest_release() == overture.FALLBACK_RELEASE
