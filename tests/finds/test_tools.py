import numpy as np
import pytest
from PIL import Image

from agentmap.core import AgentMapError
from agentmap.finds import pictures, videos
from agentmap.finds.tools import footage_views, place_pictures


def test_photos_become_ordered_views_with_a_sheet(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTMAP_HOME", str(tmp_path / "ws"))
    folder = tmp_path / "in"
    folder.mkdir()
    for i in range(3):
        noise = np.random.default_rng(i).integers(0, 255, (24, 32, 3), np.uint8)
        Image.fromarray(noise).resize((640, 480), Image.Resampling.NEAREST).save(folder / f"{i}.jpg")
    got = footage_views([str(folder)])
    assert (got.count, got.placed, got.aimed) == (3, 0, 0)
    assert [v.extra["file"] for v in got.views] == ["0.jpg", "1.jpg", "2.jpg"]
    assert (tmp_path / "ws" / got.preview).exists() and got.gaps


@pytest.mark.parametrize(
    ("years", "span"), [("1970", (1970, 1970)), ("1960-1980", (1960, 1980)), (None, None)]
)
def test_years_are_one_or_a_span(tmp_path, monkeypatch, years, span):
    asked = {}
    monkeypatch.setenv("AGENTMAP_HOME", str(tmp_path / "ws"))
    monkeypatch.setattr(
        pictures,
        "find_pictures",
        lambda *a, **kw: asked.update(kw) or pictures.PictureSearch(found=0, kept=0),
    )
    place_pictures("48.86,2.34", years=years)
    assert asked["years"] == span
    with pytest.raises(AgentMapError, match="years"):
        place_pictures("48.86,2.34", years="seventies")


def test_videos_are_a_kind_and_refuse_what_only_photos_have(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTMAP_HOME", str(tmp_path / "ws"))
    link = videos.Link(what="YouTube", url="https://www.youtube.com/results?search_query=x")
    found = videos.VideoSearch(videos=[], links=[link], left_out={"a": 2}, gaps=[], again_in_s=7)
    monkeypatch.setattr(videos, "find_videos", lambda *a, **kw: found)
    got = place_pictures("48.86,2.34", kind="videos")
    assert (got.count, got.found, got.again_in_s, got.links[0]["what"]) == (0, 2, 7, "YouTube")
    with pytest.raises(AgentMapError, match="photos only"):
        place_pictures("48.86,2.34", kind="videos", years="1970")
